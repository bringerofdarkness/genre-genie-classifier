import os
import sys
sys.path.append(os.path.abspath("."))

import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.cnn_model import GenreCNN  # ✅ Make sure this matches

# === Settings ===
BATCH_SIZE = 16
TARGET_SHAPE = (1, 128, 1292)
CHECKPOINT_PATH = "genre_cnn_30epoch.pth"
FEATURE_PATH = "data/features"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Dataset ===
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

        # Pad or crop
        _, H, W = X_tensor.shape
        _, target_H, target_W = self.target_shape

        if W < target_W:
            pad_right = target_W - W
            X_tensor = torch.nn.functional.pad(X_tensor, (0, pad_right), mode='constant', value=0)
        elif W > target_W:
            X_tensor = X_tensor[:, :, :target_W]

        y_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        return X_tensor, y_tensor

# === Load Features ===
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

    return file_paths, labels, genre_names

# === Evaluation ===
def evaluate(model, val_loader, val_labels, genre_labels):
    model.eval()
    all_preds = []

    with torch.no_grad():
        for inputs, _ in tqdm(val_loader, desc="Evaluating"):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())

    acc = accuracy_score(val_labels, all_preds)
    print("\n📊 Classification Report:\n")
    print(classification_report(val_labels, all_preds, target_names=genre_labels))
    print(f"✅ Accuracy: {acc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(val_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=genre_labels, yticklabels=genre_labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

# === Main ===
if __name__ == "__main__":
    file_paths, labels, genre_labels = load_data(FEATURE_PATH)
    _, val_paths, _, val_labels = train_test_split(file_paths, labels, test_size=0.2, stratify=labels, random_state=42)

    val_loader = DataLoader(GenreDataset(val_paths, val_labels, TARGET_SHAPE), batch_size=BATCH_SIZE)
    model = GenreCNN(num_classes=len(genre_labels))
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.to(DEVICE)

    evaluate(model, val_loader, val_labels, genre_labels)
