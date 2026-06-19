import tensorflow as tf
from pathlib import Path


# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Project root folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset paths
DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "chest_xray"

TRAIN_DIR = DATASET_PATH / "train"
VAL_DIR = DATASET_PATH / "val"
TEST_DIR = DATASET_PATH / "test"



# Load datasets

def load_datasets():
    train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_dataset, val_dataset, test_dataset

def load_hospital_dataset(hospital_name):
    from pathlib import Path
    import tensorflow as tf

    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 32

    train_dir = (
        Path("dataset")
        / "hospital_split"
        / hospital_name
        / "train"
    )

    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    return dataset