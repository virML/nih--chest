import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv

# Load model
model = xrv.models.DenseNet(weights="densenet121-res224-all")
model.eval()

labels = xrv.datasets.default_pathologies

# Page config
st.set_page_config(
    page_title="Chest X-ray AI Prediction",
    page_icon="🩺",
    layout="centered"
)

# Custom CSS for nicer design
st.markdown(
    """
    <style>
    body {
        background-color: #f5f7fa;
        color: #0b3d91;
        font-family: 'Arial', sans-serif;
    }
    .stButton>button {
        background-color: #0b3d91;
        color: white;
    }
    .condition {
        font-weight: bold;
        color: #0b3d91;
    }
    .probability {
        font-weight: bold;
        color: #1f77b4;
    }
    .abnormal {
        color: #d62728;
        font-weight: bold;
    }
    .normal {
        color: #2ca02c;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True
)

st.markdown("# 🩺 Chest X-ray AI Prediction", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Chest X-ray", use_container_width=True)

    image = Image.open(uploaded_file).convert("L").resize((224, 224))
    img_tensor = transforms.ToTensor()(image) * 2048 - 1024
    img_tensor = img_tensor.unsqueeze(0)

    with torch.no_grad():
        preds = model(img_tensor)[0]

    results = [(labels[i], float(p)) for i, p in enumerate(preds)]
    results.sort(key=lambda x: x[1], reverse=True)
    top3 = results[:3]
    abnormal_conditions = [(lbl, prob) for lbl, prob in results if prob > 0.60]

    # Most likely
    if abnormal_conditions:
        st.markdown('<h2 class="abnormal">Assessment: Most likely Abnormal ⚠️</h2>', unsafe_allow_html=True)
    else:
        st.markdown('<h2 class="normal">Assessment: Most likely Normal ✅</h2>', unsafe_allow_html=True)

    # Top 3 conditions
    st.markdown('<h3>Predicted Conditions:</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns([2,1])
    col1.markdown("**Condition**")
    col2.markdown("**Probability**")
    for lbl, prob in top3:
        col1, col2 = st.columns([2,1])
        col1.markdown(f'<span class="condition">{lbl}</span>', unsafe_allow_html=True)
        col2.markdown(f'<span class="probability">{prob*100:.1f}%</span>', unsafe_allow_html=True)

    # Other possible conditions
    if len(abnormal_conditions) > 3:
        with st.expander("Other possible conditions"):
            col1, col2 = st.columns([2,1])
            col1.markdown("**Condition**")
            col2.markdown("**Probability**")
            for lbl, prob in abnormal_conditions[3:]:
                col1, col2 = st.columns([2,1])
                col1.markdown(f'<span class="condition">{lbl}</span>', unsafe_allow_html=True)
                col2.markdown(f'<span class="probability">{prob*100:.1f}%</span>', unsafe_allow_html=True)
