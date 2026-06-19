from tensorflow.keras.models import load_model
from utils.data_loader import load_datasets

def evaluate_global_model():

    model = load_model(
        "checkpoints/global_model.keras"
    )

    _, _, test_ds = load_datasets()

    loss, accuracy = model.evaluate(
        test_ds,
        verbose=0
    )

    return accuracy, loss