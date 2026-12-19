# app/streamlit_app.py
import sys
import os
import json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st
import cv2
import torch
import time
import numpy as np
from PIL import Image
from torchvision import transforms
from models.pose_model import PoseEstimationModel
from inference.visualize import draw_pose, KEYPOINT_NAMES

@st.cache_resource
def load_model():
    model = PoseEstimationModel(pretrained=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("weights/pose_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    return model, device

def load_results():
    # Written by `python -m training.evaluate`; never hard-code these numbers.
    try:
        with open("results/evaluation_results.json") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None

def main():
    st.set_page_config(page_title="Human Pose Estimation", layout="wide")

    st.title("Human Pose Estimation")
    st.markdown("Body joint detection using deep learning (single person, ResNet-50 regression)")

    st.sidebar.header("Model Info")
    results = load_results()
    if results:
        st.sidebar.metric("PCK@0.2 (torso)", f"{results['pck_torso']['0.2']}%")
        st.sidebar.metric("PCK@0.1 (torso)", f"{results['pck_torso']['0.1']}%")
        st.sidebar.metric("Mean joint error", f"{results['mean_pixel_error']} px")
        st.sidebar.metric("Latency (batch 1)", f"{results['latency_ms']} ms")
        st.sidebar.caption(f"COCO val2017, {results['people']} people, {results['device']}")
    else:
        st.sidebar.info("Run `python -m training.evaluate` to measure accuracy.")
    st.sidebar.markdown("---")
    st.sidebar.write("Architecture: ResNet-50 + FPN + Spatial Attention")
    st.sidebar.write("Method: Direct Joint Regression (No Heatmaps)")
    st.sidebar.write("Dataset: COCO 2017 (128K images)")
    st.sidebar.write("Keypoints: 17 body joints")

    model, device = load_model()
    transform = transforms.Compose([
        transforms.Resize((256, 192)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    uploaded = st.file_uploader("Upload an image of a person", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        tensor = transform(image).unsqueeze(0).to(device)
        start = time.time()
        with torch.no_grad():
            keypoints = model(tensor)[0].cpu().numpy()
        inference_ms = (time.time() - start) * 1000

        img_array = np.array(image)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        result = draw_pose(img_bgr, keypoints)
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        with col2:
            st.subheader("Pose Detection")
            st.image(result_rgb, use_container_width=True)

        st.success("17 keypoints detected in " + str(round(inference_ms, 1)) + "ms!")

        with st.expander("View Detected Keypoints"):
            for i, (x, y) in enumerate(keypoints):
                st.write(KEYPOINT_NAMES[i] + ": (" + str(round(x, 3)) + ", " + str(round(y, 3)) + ")")
    else:
        st.info("Upload an image to see pose estimation in action!")

if __name__ == "__main__":
    main()

    # streamlit run app/streamlit_app.py
    #  python -m inference.webcam_demo