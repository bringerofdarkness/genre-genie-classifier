🎶 Genre Genie – Music Genre Classifier

Genre Genie is a fun deep learning project built with PyTorch to classify music genres from audio using mel spectrograms. It uses a simple custom CNN model and provides predictions via a clean Streamlit interface.

📂 Dataset

Source: GTZAN Genre Collection

Genres: 10 classes: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock

Input Format: .wav files converted into mel spectrogram .npy format for model training

🧠 Model Architecture

Custom Convolutional Neural Network (CNN)

Trained for 30 epochs with Adam optimizer and CrossEntropyLoss

Input: (1, 128, 1292) mel spectrogram

Output: 10-class genre prediction

🛠️ Project Structure

├── data/                # Processed mel spectrograms
├── images_original/     # Raw audio waveform plots (optional)
├── models/              # Trained models and CNN code
├── outputs/             # Evaluation results and confusion matrix
├── scripts/             # Training, prediction, evaluation
├── app.py               # Streamlit App
└── requirements.txt     # Python dependencies

🚀 How to Run

🔧 Install Dependencies

pip install -r requirements.txt

🏋️ Train the Model

python scripts/train.py

🔍 Evaluate the Model

python scripts/evaluate.py

🎛️ Run the Streamlit App

streamlit run app.py

🌟 Demo

Upload a .wav file and let the app classify it into one of 10 genres. Works best with 30-second clips.



🖼️ Screenshots
<img width="764" height="784" alt="Screenshot 2025-08-03 164859" src="https://github.com/user-attachments/assets/793ad136-e6c1-4d5f-84d1-3785de632c9e" />

✅ Streamlit App UI
<img width="1005" height="402" alt="Screenshot 2025-08-03 181429" src="https://github.com/user-attachments/assets/b308a158-e2d8-4477-a250-25a4add916ad" />

📊 Confusion Matrix




<img width="1803" height="970" alt="Screenshot 2025-08-03 160712" src="https://github.com/user-attachments/assets/ede4c07f-243b-4904-b455-c1acf5a1a53d" />

🎵 Waveform & Spectrogram

(Add them to /images and reference in README if needed)

🤘 Acknowledgments

Built with 💻 PyTorch + 🧠 torchaudio + 🎨 Streamlit

Inspired by the legendary GTZAN dataset

📌 Author

### 👤 Author

**Md Shahrul Zakaria**  
🔗 [LinkedIn Profile](https://www.linkedin.com/in/md-shahrul-zakaria-24a805230/)

📜 License

MIT License

