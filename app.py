import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

st.set_page_config(page_title="HAM10000 Skin Lesion Classifier", layout="centered")

CLASSES = [
    ("akiec", "Actinic Keratoses / Bowen's Disease (Pre-cancerous)"),
    ("bcc", "Basal Cell Carcinoma (Malignant)"),
    ("bkl", "Benign Keratosis-like Lesions (Benign)"),
    ("df", "Dermatofibroma (Benign)"),
    ("mel", "Melanoma (Malignant)"),
    ("nv", "Melanocytic Nevi (Benign)"),
    ("vasc", "Vascular Lesions (Benign)")
]

@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    model.load_state_dict(torch.load("ham10000_mobilenetv2.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

st.title("Dermatoscopic Skin Lesion Classifier")
st.warning("⚠️ Academic research prototype built on HAM10000 for the BDAA Research Gala. Not for medical diagnosis.")

uploaded_file = st.file_uploader("Upload a dermatoscopic lesion image (.jpg, .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    image = Image.open(uploaded_file).convert("RGB")
    
    with col1:
        st.image(image, caption="Input Image", use_container_width=True)
        
    input_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
        
    top_idx = int(np.argmax(probs))
    code, label = CLASSES[top_idx]
    
    with col2:
        st.subheader("Prediction")
        st.success(f"**{label}** (`{code}`)")
        st.metric("Confidence", f"{probs[top_idx]*100:.1f}%")
        
        st.write("**Class Probabilities:**")
        prob_dict = {CLASSES[i][0]: float(probs[i]) for i in range(len(CLASSES))}
        st.bar_chart(prob_dict)
