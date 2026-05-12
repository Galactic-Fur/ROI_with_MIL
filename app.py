import streamlit as st
import torch
import torch.nn.functional as F
import cv2
import numpy as np

from attention_mil2_clam import AttentionMIL
from patch_extraction import get_tissue_mask, extract_patches
from extractor import get_feature_extractor, extract_features

# ----------------------------
# Setup
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_models():
    mil_model = AttentionMIL()
    mil_model.load_state_dict(torch.load("attention_mil2_clam.pth", map_location=device))
    mil_model.to(device)
    mil_model.eval()

    feature_model = get_feature_extractor(device)

    return mil_model, feature_model

mil_model, feature_model = load_models()

# ----------------------------
# UI
# ----------------------------
st.title("Tumor ROI Detection using MIL")

uploaded_file = st.file_uploader("Upload a histopathology slide", type=["png", "jpg"])

if uploaded_file is not None:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.subheader("Original Image")
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)

    if st.button("Generate ROI Heatmap"):

        with st.spinner("Processing..."):

            # ----------------------------
            # Pipeline
            # ----------------------------
            mask = get_tissue_mask(image)
            patches, coords = extract_patches(image, mask)

            features = extract_features(patches, feature_model, device)

            with torch.no_grad():
                output, _, raw_attention, _, _ = mil_model(features.to(device))

            probs = F.softmax(output, dim=0)

            pred_class = torch.argmax(probs).item()
            confidence = probs[pred_class].item()
            label_names = {
                0: "Glioblastoma",
                1: "Astrocytoma",
                2: "Oligodendroglioma"
            }

            prediction_text = f"Prediction: {label_names[pred_class]}"
            confidence_text = f"Confidence: {confidence:.2f}"

            st.write(prediction_text)
            st.write(confidence_text)

            attention = raw_attention.squeeze().cpu().numpy()

            # Normalize
            eps = 1e-8
            attention = (attention - attention.min()) / (attention.max() - attention.min() + eps)

            # Boost contrast
            attention = np.power(attention, 0.5)

            # ----------------------------
            # Heatmap
            # ----------------------------
            H, W, _ = image.shape
            overlay = image.copy()

            patch_size = 256

            # OPTIONAL: Top-K filtering
            # topk = int(0.1 * len(attention))
            # topk_indices = np.argsort(attention)[-topk:]

            for i, ((x, y), score) in enumerate(zip(coords, attention)):

                # if i not in topk_indices:
                #     continue

                color = (
                    int(255 * (1 - score)),  # Blue
                    0,
                    int(255 * score)         # Red
                )

                thickness = int(2 + 6 * score)

                cv2.rectangle(
                    overlay,
                    (x, y),
                    (x + patch_size, y + patch_size),
                    color,
                    thickness
                )

            overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

            st.subheader("ROI Heatmap")
            st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_container_width=True)