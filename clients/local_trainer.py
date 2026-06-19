import sys
from pathlib import Path

from utils.data_loader import load_hospital_dataset
from model.cnn_model import build_cnn_model

# Hospital Name

hospital_name = sys.argv[1]

print("=" * 40)
print(f"{hospital_name} - Local Training")
print("=" * 40)


# Load Local Dataset

train_ds = load_hospital_dataset(hospital_name)


# Build Model

from tensorflow.keras.models import load_model
from pathlib import Path

GLOBAL_MODEL = Path("checkpoints/global_model.keras")

if GLOBAL_MODEL.exists():
    print("Loading global model...")
    model = load_model(GLOBAL_MODEL)
else:
    print("No global model found. Building fresh model...")
    model = build_cnn_model()


# Local Training

history = model.fit(
    train_ds,
    epochs=2
)


from privacy.dp_utils import add_gaussian_noise

weights = model.get_weights()

weights = add_gaussian_noise(
    weights,
    noise_std=0.01
)

model.set_weights(weights)


# Save Local Model

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

model.save(
    CHECKPOINT_DIR /
    f"{hospital_name}_model.keras"
)

print("\nTraining Complete.")
print(f"Saved {hospital_name}_model.keras")