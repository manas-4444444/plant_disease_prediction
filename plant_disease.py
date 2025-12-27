import pandas as pd
import numpy as np
import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm 
from PIL import Image
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# --- CONFIGURATION ---
CSV_FILE = "mini_multimodal_dataset.csv" # Using the small file
ZIP_FILE = "color.zip"
IMAGE_FOLDER = "color_images"
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001

print("--- PROGRAM STARTED ---")

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("✅ Success: Using Apple MPS (Metal) acceleration!")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ Success: Using NVIDIA CUDA acceleration!")
else:
    device = torch.device("cpu")
    print("Warning: Using CPU.")


# DATA PREPARATION

print("\n--- Step 1: Loading Data ---")

# Unzip if needed
if not os.path.exists(IMAGE_FOLDER):
    if os.path.exists(ZIP_FILE):
        print(f"Unzipping {ZIP_FILE}...")
        with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
            zip_ref.extractall(IMAGE_FOLDER)
    else:
        print(f" Warning: {ZIP_FILE} not found.")

# Load CSV
try:
    df = pd.read_csv(CSV_FILE)
    print(f"Loaded dataset: {len(df)} rows")
except FileNotFoundError:
    print(f"Error: {CSV_FILE} not found.")
    exit()

# Fix Image Paths
print("Fixing image paths...")
df['Relative_Path'] = df['Image Path'].apply(lambda x: os.path.join(*x.split(os.sep)[-2:]))
df['Corrected_Path'] = df['Relative_Path'].apply(lambda x: os.path.join(IMAGE_FOLDER, x))

# Preprocess Tabular Data
TABULAR_COLS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
scaler = StandardScaler()
df[TABULAR_COLS] = scaler.fit_transform(df[TABULAR_COLS])

# Encode Labels
label_encoder = LabelEncoder()
df['Label_Encoded'] = label_encoder.fit_transform(df['Label'])
num_classes = len(label_encoder.classes_)
print(f"Classes found: {num_classes}")

# Split Data
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)


# DATASET CLASS

class MultimodalDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.tabular_cols = TABULAR_COLS

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        
        # Load Image
        img_path = row['Corrected_Path']
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            # Return black image if file missing/corrupt
            image = Image.new('RGB', (224, 224))
            
        if self.transform:
            image = self.transform(image)
            
        # Load Tabular
        tabular = torch.tensor(row[self.tabular_cols].values.astype(np.float32))
        
        # Load Label
        label = torch.tensor(row['Label_Encoded'], dtype=torch.long)
        
        return image, tabular, label

# Transforms
img_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# DataLoaders
train_ds = MultimodalDataset(train_df, transform=img_transforms)
test_ds = MultimodalDataset(test_df, transform=img_transforms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)


# MODEL DEFINITION (Swin + LSTM)

class SwinLSTMModel(nn.Module):
    def __init__(self, num_classes):
        super(SwinLSTMModel, self).__init__()
        
        # Branch 1: Swin Transformer (Images)
        # Using 'timm' library
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=0)
        self.swin_feature_dim = self.swin.num_features
        
        # Branch 2: LSTM (Tabular)
        # Input size 1 because we treat the 7 features as a sequence of 7 steps
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.tabular_dense = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        
        # Fusion
        fusion_dim = self.swin_feature_dim + 16
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, img, tab):
        # Image Path
        x_img = self.swin(img) 
        
        # Tabular Path (Reshape (Batch, 7) -> (Batch, 7, 1))
        x_tab = tab.unsqueeze(-1) 
        _, (h_n, _) = self.lstm(x_tab) 
        x_tab = h_n[-1] 
        x_tab = self.relu(self.tabular_dense(x_tab))
        
        # Fusion
        combined = torch.cat((x_img, x_tab), dim=1)
        output = self.classifier(combined)
        return output

model = SwinLSTMModel(num_classes=num_classes).to(device)
print("\n--- Step 2: Model Initialized ---")


# TRAINING LOOP

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print(f"\n--- Step 3: Starting Training for {EPOCHS} Epochs ---")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (images, tabular, labels) in enumerate(train_loader):
        images, tabular, labels = images.to(device), tabular.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images, tabular)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        if i % 10 == 0:
            print(f"Epoch {epoch+1} [Batch {i}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
    epoch_acc = 100 * correct / total
    print(f"✅ Epoch {epoch+1}/{EPOCHS} Finished | Avg Loss: {running_loss/len(train_loader):.4f} | Acc: {epoch_acc:.2f}%")

# EVALUATION

print("\n--- Step 4: Final Evaluation ---")
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, tabular, labels in test_loader:
        images, tabular, labels = images.to(device), tabular.to(device), labels.to(device)
        outputs = model(images, tabular)
        _, predicted = torch.max(outputs.data, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))
