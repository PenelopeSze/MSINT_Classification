import streamlit as st
from fastai.vision.all import *

import pathlib
import platform
import sys

sys.modules["pathlib._local"] = pathlib

if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath

st.title("MSINT Classifier")
st.write("Upload photo of the number to be classified")

def extract_number(file_path):
    return None

model = load_learner("msint_model.pkl")

upload_file = st.file_uploader("Upload file", type=["jpg", "png", "jpeg"])
if upload_file is not None:
    img = PILImage.create(upload_file)

    st.image(img, caption="Uploaded image", width='content')

    pred, pred_index, probs = model.predict(img) # model.predict always returns pred, pred_index and probs
    confidence = probs[pred_index].item() * 100

    st.success(f"Predicted number {pred} with {confidence}%")

