from pathlib import Path

BASE = Path("dataset/hospital_split")

for hospital in [
    "hospital_A",
    "hospital_B",
    "hospital_C"
]:

    total = 0

    for cls in ["NORMAL", "PNEUMONIA"]:
        total += len(
            list(
                (BASE / hospital / "train" / cls).glob("*")
            )
        )

    print(hospital, total)