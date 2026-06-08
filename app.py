import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("🤟 Sign Language Recognition")

model = tf.keras.models.load_model("sign_model.keras")

class_names = ['A', 'B', 'C', 'D', 'E']

uploaded_file = st.file_uploader(
    "Upload a hand sign image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image")

    img = image.resize((64, 64))

    img_array = np.array(img)

    if len(img_array.shape) == 2:
        img_array = np.stack((img_array,) * 3, axis=-1)

    if img_array.shape[-1] == 4:
        img_array = img_array[:, :, :3]

    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_class = class_names[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    st.success(
        f"Predicted Sign: {predicted_class}"
    )

    st.write(
        f"Confidence: {confidence:.2f}%"
    )