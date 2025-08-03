import os
import librosa
import numpy as np
from tqdm import tqdm

# Define your paths
RAW_DATA_DIR = "F:/Fun project/Genre Genie - Music Genre Classifier/data/gtzan/genres_original"
OUTPUT_DIR = "F:/Fun project/Genre Genie - Music Genre Classifier/data/features"

# Parameters
SR = 22050  # Sample rate
N_MELS = 128
DURATION = 30  # seconds
SAMPLES_PER_TRACK = SR * DURATION

def extract_mel_spectrogram(file_path):
    y, sr = librosa.load(file_path, sr=SR, duration=DURATION)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db

def process_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    genres = os.listdir(RAW_DATA_DIR)

    for genre in genres:
        genre_path = os.path.join(RAW_DATA_DIR, genre)
        save_path = os.path.join(OUTPUT_DIR, genre)
        os.makedirs(save_path, exist_ok=True)

        for filename in tqdm(os.listdir(genre_path), desc=f"Processing {genre}"):
            if filename.endswith(".wav"):
                file_path = os.path.join(genre_path, filename)
                try:
                    mel_spec = extract_mel_spectrogram(file_path)
                    out_file = os.path.join(save_path, filename.replace(".wav", ".npy"))
                    np.save(out_file, mel_spec)
                except Exception as e:
                    print(f"❌ Error with {file_path}: {e}")

if __name__ == "__main__":
    process_dataset()
