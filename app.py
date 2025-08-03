import streamlit as st
import torch
import torchaudio
import torchaudio.transforms as T
import numpy as np
from models.cnn_model import GenreCNN

# === Model Settings ===
MODEL_PATH = "genre_cnn_30epoch.pth"
NUM_CLASSES = 10
CLASS_NAMES = ['blues', 'classical', 'country', 'disco', 'hiphop',
               'jazz', 'metal', 'pop', 'reggae', 'rock']

# === Load Model ===
@st.cache_resource
def load_model():
    model = GenreCNN(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

# === Preprocess Function ===
def preprocess_audio(file):
    waveform, sample_rate = torchaudio.load(file)

    # Convert stereo to mono if needed
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    resampler = T.Resample(orig_freq=sample_rate, new_freq=22050)
    waveform = resampler(waveform)

    mel_spectrogram = T.MelSpectrogram(
        sample_rate=22050,
        n_fft=1024,
        hop_length=512,
        n_mels=128
    )
    mel = mel_spectrogram(waveform)  # (1, 128, Time)

    # Pad or truncate to fixed shape (1292)
    if mel.shape[-1] < 1292:
        mel = torch.nn.functional.pad(mel, (0, 1292 - mel.shape[-1]))
    else:
        mel = mel[:, :, :1292]

    mel = mel.unsqueeze(0)  # Add batch dim: (1, 1, 128, 1292)
    return mel

# === Predict Function ===
def predict(mel):
    with torch.no_grad():
        outputs = model(mel)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_idx = torch.argmax(probabilities).item()
        confidence = probabilities[0, predicted_idx].item()
        return CLASS_NAMES[predicted_idx], confidence

# === Streamlit UI ===
st.set_page_config(page_title="Genre Genie 🎵", layout="centered")
st.title("🎶 Genre Genie – Music Genre Classifier")
st.write("Upload a `.wav` file and discover its predicted music genre.")

uploaded_file = st.file_uploader("Choose a WAV file", type="wav")

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')
    try:
        mel = preprocess_audio(uploaded_file)
        predicted_genre, confidence = predict(mel)

        st.success(f"🎧 Predicted Genre: **{predicted_genre}**")
        st.info(f"Confidence: {confidence:.2%}")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
