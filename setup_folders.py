import os

base_path = "F:/Fun project/Genre Genie – Music Genre Classifier"

folders = [
    "data/gtzan",
    "data/features",
    "scripts",
    "models",
    "utils",
    "notebooks",
    "outputs/checkpoints",
    "outputs/plots"
]

for folder in folders:
    path = os.path.join(base_path, folder)
    os.makedirs(path, exist_ok=True)
    print(f"✅ Created: {path}")
