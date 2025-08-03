import os
import sys
import torch
import torchaudio
import torchaudio.transforms as T

# === Fix Import Path ===
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.cnn_model import GenreCNN   # Now it will work

# === Settings ===
NUM_CLASSES = 10
CHECKPOINT_PATH = "genre_cnn_30epoch.pth"  # ✅ Match the new file name
SAMPLE_RATE = 22050
TARGET_WIDTH = 1292  # ✅ Must match training input
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Load Model ===
model = GenreCNN(num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# === Audio Preprocessing Function ===
def preprocess_audio(file_path):
    waveform, sample_rate = torchaudio.load(file_path)
    if sample_rate != SAMPLE_RATE:
        resample = T.Resample(orig_freq=sample_rate, new_freq=SAMPLE_RATE)
        waveform = resample(waveform)

    mel_spectrogram = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=512, n_mels=128
    )
    mel = mel_spectrogram(waveform)

    # Pad or crop to 1292 width
    if mel.shape[-1] < TARGET_WIDTH:
        pad_width = TARGET_WIDTH - mel.shape[-1]
        mel = torch.nn.functional.pad(mel, (0, pad_width))
    else:
        mel = mel[:, :, :TARGET_WIDTH]

    return mel.unsqueeze(0).to(DEVICE)  # Shape: [1, 1, 128, 1292]

# === Predict Function ===
def predict(file_path, class_names):
    mel = preprocess_audio(file_path)
    with torch.no_grad():
        outputs = model(mel)
        _, predicted = torch.max(outputs, 1)
    return class_names[predicted.item()]

# === Run Prediction ===
if __name__ == "__main__":
    genre_labels = ['blues', 'classical', 'country', 'disco', 'hiphop',
                    'jazz', 'metal', 'pop', 'reggae', 'rock']
    test_file = test_file = r"F:\Fun project\Genre Genie - Music Genre Classifier\data\gtzan\genres_original\blues\blues.00004.wav"  # 🔁 Replace with your actual audio file
    if os.path.exists(test_file):
        prediction = predict(test_file, genre_labels)
        print(f"🎵 Predicted Genre: {prediction}")
    else:
        print("⚠️ File not found:", test_file)
