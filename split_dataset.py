import random
import shutil
from pathlib import Path

# ----------------------------
# Paths
# ----------------------------
BASE_PATH = Path("dataset/raw/chest_xray/train")
OUTPUT_PATH = Path("dataset/hospital_split")

HOSPITALS = ["hospital_A", "hospital_B", "hospital_C"]
CLASSES = ["NORMAL", "PNEUMONIA"]

# ----------------------------
# Create folder structure
# ----------------------------
for hospital in HOSPITALS:
    for cls in CLASSES:
        (OUTPUT_PATH / hospital / "train" / cls).mkdir(
            parents=True, exist_ok=True
        )

# ----------------------------
# Split each class
# ----------------------------
for cls in CLASSES:
    images = list((BASE_PATH / cls).glob("*"))
    random.shuffle(images)

    splits = [
        images[0::3],
        images[1::3],
        images[2::3]
    ]

    for hospital, hospital_images in zip(HOSPITALS, splits):
        for img_path in hospital_images:
            destination = (
                OUTPUT_PATH
                / hospital
                / "train"
                / cls
                / img_path.name
            )
            shutil.copy(img_path, destination)

print("Dataset successfully split across hospitals!")