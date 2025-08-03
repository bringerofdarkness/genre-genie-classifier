import sys
import os
sys.path.append(os.path.abspath("."))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from models.cnn_model import GenreCNN # Using your old model

# === Hyperparameters ===
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001
FEATURE_PATH = "data/features"
TARGET_SHAPE = (1, 128, 1292)  # Adjust this if needed

# === Custom Dataset Loader ===
class GenreDataset(Dataset):
    def __init__(self, file_paths, labels, target_shape=(1, 128, 1292)):
        self.file_paths = file_paths
        self.labels = labels
        self.target_shape = target_shape

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        X = np.load(self.file_paths[idx])
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(0)

        # Padding or cropping
        _, H, W = X_tensor.shape
        _, target_H, target_W = self.target_shape

        if W < target_W:
            pad_right = target_W - W
            X_tensor = torch.nn.functional.pad(X_tensor, (0, pad_right), mode='constant', value=0)
        elif W > target_W:
            X_tensor = X_tensor[:, :, :target_W]

        y_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        return X_tensor, y_tensor

# === Load Data ===
def load_data(feature_path):
    file_paths = []
    labels = []
    genre_names = sorted(os.listdir(feature_path))
    genre_to_idx = {genre: idx for idx, genre in enumerate(genre_names)}

    for genre in genre_names:
        genre_folder = os.path.join(feature_path, genre)
        for fname in os.listdir(genre_folder):
            if fname.endswith(".npy"):
                file_paths.append(os.path.join(genre_folder, fname))
                labels.append(genre_to_idx[genre])

    print(f"📁 Found {len(file_paths)} files across {len(genre_names)} genres.")
    return file_paths, labels, genre_names

# === Train Loop ===
def train_model(model, train_loader, val_loader, criterion, optimizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

        accuracy = correct / total
        print(f"✅ Epoch {epoch+1} - Loss: {running_loss:.4f}, Accuracy: {accuracy:.4f}")

        # === Validation ===
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

        val_accuracy = correct / total
        print(f"🧪 Validation Accuracy: {val_accuracy:.4f}")

    # === Save the trained model ===
    torch.save(model.state_dict(), "genre_cnn_30epoch.pth")
    print("💾 Model saved to genre_cnn_30epoch.pth")

# === Main ===
if __name__ == "__main__":
    file_paths, labels, genre_names = load_data(FEATURE_PATH)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        file_paths, labels, test_size=0.2, stratify=labels, random_state=42
    )

    train_loader = DataLoader(GenreDataset(train_paths, train_labels, TARGET_SHAPE), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(GenreDataset(val_paths, val_labels, TARGET_SHAPE), batch_size=BATCH_SIZE)

    model = GenreCNN(num_classes=len(genre_names))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_model(model, train_loader, val_loader, criterion, optimizer)
