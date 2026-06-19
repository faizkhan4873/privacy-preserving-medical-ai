import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from pathlib import Path

# Load trained model
MODEL_PATH = Path("checkpoints") / "baseline_model.keras"
model = load_model(MODEL_PATH)


# Image to test
IMAGE_PATH = input("Enter image path: ")

img = image.load_img(
    IMAGE_PATH,
    target_size=(224, 224)
)

img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)


# Prediction

prediction = model.predict(img_array)

class_names = ["NORMAL", "PNEUMONIA"]

predicted_class = class_names[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("\n========== Prediction ==========")
print(f"Class      : {predicted_class}")
print(f"Confidence : {confidence:.2f}%")
print("================================")