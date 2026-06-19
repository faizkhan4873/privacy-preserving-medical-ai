import streamlit as st
import tensorflow as tf
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# Load Global Model


model = load_model(
    "checkpoints/global_model.keras"
)

st.title(
    "Privacy-Preserving Medical AI"
)

st.subheader(
    "Federated Learning X-Ray Classifier"
)

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    img = image.load_img(
        uploaded_file,
        target_size=(224,224)
    )

    st.image(
        img,
        caption="Uploaded Image"
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(
        img_array
    )

    class_names = [
        "NORMAL",
        "PNEUMONIA"
    ]

    predicted_class = class_names[
        np.argmax(prediction)
    ]

    confidence = (
        np.max(prediction)
        * 100
    )

    st.success(
        f"Prediction: {predicted_class}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )