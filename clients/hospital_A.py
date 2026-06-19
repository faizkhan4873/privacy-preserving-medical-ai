from utils.data_loader import load_hospital_dataset
from model.cnn_model import build_cnn_model
from pathlib import Path

print("=================================")
print(" Hospital A - Local Training")
print("=================================")

# Load Hospital A Data

train_ds = load_hospital_dataset("hospital_A")

# Build Local CNN

model = build_cnn_model()

# Local Training

history = model.fit(
    train_ds,
    epochs=2
)

# Save Local Model

OUTPUT_DIR = Path("checkpoints")
OUTPUT_DIR.mkdir(exist_ok=True)

model.save(OUTPUT_DIR / "hospital_A_model.keras")

print("\nHospital A local training completed.")
print("Local model saved successfully.")