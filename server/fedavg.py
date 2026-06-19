from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model

CHECKPOINT_DIR = Path("checkpoints")

from pathlib import Path

def count_images(hospital_name):

    base = (
        Path("dataset")
        / "hospital_split"
        / hospital_name
        / "train"
    )

    total = 0

    for cls in ["NORMAL", "PNEUMONIA"]:
        total += len(
            list((base / cls).glob("*"))
        )

    return total
  
nA = count_images("hospital_A")
nB = count_images("hospital_B")
nC = count_images("hospital_C")

# Load Client Models

model_A = load_model(
    CHECKPOINT_DIR / "hospital_A_model.keras"
)

model_B = load_model(
    CHECKPOINT_DIR / "hospital_B_model.keras"
)

model_C = load_model(
    CHECKPOINT_DIR / "hospital_C_model.keras"
)

print("Loaded all hospital models.")


# Extract Weights

weights_A = model_A.get_weights()
weights_B = model_B.get_weights()
weights_C = model_C.get_weights()


# FedAvg

avg_weights = []

for wA, wB, wC in zip(
    weights_A,
    weights_B,
    weights_C
):
    nA = 1740
nB = 1739
nC = 1749

total = nA + nB + nC

avg_weights.append(
    (
        nA * wA +
        nB * wB +
        nC * wC
    ) / total
)


# Create Global Model

global_model = load_model(
    CHECKPOINT_DIR / "hospital_A_model.keras"
)

global_model.set_weights(avg_weights)

global_model.save(
    CHECKPOINT_DIR / "global_model.keras"
)

print("Global model created successfully!")