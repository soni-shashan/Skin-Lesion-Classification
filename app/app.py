"""
Skin Cancer Classification — Streamlit Web App
4-model ensemble: EfficientNet-B4 (CE + Focal) + Swin-B (CE + Focal)
HAM10000 · AUC 0.9865 · 7-class dermoscopy classification
"""

import io
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import gdown
import os
from pathlib import Path
from torchvision import transforms
from torchvision.models import efficientnet_b4, swin_b

# ─────────────────────────────────────────────────────────────
# Page config — must be first Streamlit call
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Lesion Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_FULL = {
    "akiec": "Actinic Keratosis",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevi",
    "vasc":  "Vascular Lesion",
}
CLASS_RISK = {
    "akiec": ("⚠️ Pre-cancerous", "#f39c12"),
    "bcc":   ("🔴 Malignant",     "#e74c3c"),
    "bkl":   ("✅ Benign",        "#27ae60"),
    "df":    ("✅ Benign",        "#27ae60"),
    "mel":   ("🔴 Malignant",     "#e74c3c"),
    "nv":    ("✅ Benign",        "#27ae60"),
    "vasc":  ("✅ Benign",        "#27ae60"),
}
CLASS_DESC = {
    "akiec": "A pre-cancerous skin growth caused by sun damage. Can progress to squamous cell carcinoma if untreated.",
    "bcc":   "The most common skin cancer. Grows slowly and rarely spreads but needs prompt removal.",
    "bkl":   "A harmless wart-like skin growth common in older adults. No treatment required unless symptomatic.",
    "df":    "A benign fibrous nodule, usually on the legs. Completely harmless and very common.",
    "mel":   "The most dangerous skin cancer. Early detection is critical — survival rate drops sharply with late diagnosis.",
    "nv":    "A common mole (melanocytic nevus). Usually benign but should be monitored for changes.",
    "vasc":  "Benign vascular lesion (angioma/pyogenic granuloma). Not cancerous, may bleed if injured.",
}

# Model weights — update these Google Drive IDs to your actual uploaded checkpoints
# Each ID is from: drive.google.com/file/d/{FILE_ID}/view
GDRIVE_IDS = {
    "swin_focal": "1O-so1atjpR9tSYP4wr8oFvb7kVGadd0U",   # swin_b_focal_best.pth (~330MB)
    "swin_ce":    "1MUPKSBDe8dF8ojXQgsuHHXCZPrghke7I",       # swin_b_ham10000_best.pth
    "effb4_focal":"1KWvDLj_Cnb4LEpQESzHyjNOxdVtDn-FG", # effb4_ham10000_focal_best.pth
    "effb4_v5":   "1rg-0dQuiCNtY-vsWBi4PZPwJRpq861Ei",      # effb4_ham10000_v5_best.pth
}
CKPT_DIR = Path("checkpoints")
CKPT_DIR.mkdir(exist_ok=True)

NUM_CLASSES = 7
EFFB4_SIZE  = 380
SWIN_SIZE   = 256
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────────────────────
# Model builders
# ─────────────────────────────────────────────────────────────
class CheckpointedBlock(nn.Module):
    def __init__(self, block):
        super().__init__(); self.block = block
    def forward(self, x):
        return cp.checkpoint(self.block, x, use_reentrant=False)

@st.cache_resource
def load_effb4(ckpt_path):
    model = efficientnet_b4(weights=None)
    model.features = nn.Sequential(*[
        CheckpointedBlock(l) if i > 0 else l
        for i, l in enumerate(model.features)])
    in_f = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4, inplace=True), nn.Linear(in_f, 512),
        nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(512, NUM_CLASSES))
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return model.eval()

@st.cache_resource
def load_swin(ckpt_path):
    model = swin_b(weights=None)
    in_f  = model.head.in_features
    model.head = nn.Sequential(
        nn.LayerNorm(in_f), nn.Dropout(0.3),
        nn.Linear(in_f, 512), nn.GELU(),
        nn.Dropout(0.2), nn.Linear(512, NUM_CLASSES))
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return model.eval()

# ─────────────────────────────────────────────────────────────
# Checkpoint download helper
# ─────────────────────────────────────────────────────────────
def download_checkpoint(name, file_id, filename):
    path = CKPT_DIR / filename
    if not path.exists():
        with st.spinner(f"Downloading {name} checkpoint (~330MB first run)..."):
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, str(path), quiet=False)
    return str(path)

# ─────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────
def make_tf(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

tf_eff  = make_tf(EFFB4_SIZE)
tf_swin = make_tf(SWIN_SIZE)

# ─────────────────────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model       = model
        self.activations = None
        self.gradients   = None
        self._fwd = target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        self._bwd = target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def __call__(self, tensor, class_idx):
        self.model.zero_grad()
        tensor = tensor.requires_grad_(True)
        out    = self.model(tensor)
        out[0, class_idx].backward()
        act  = self.activations
        grad = self.gradients
        # Handle Swin (B,H,W,C) → (B,C,H,W)
        if act.shape[-1] > act.shape[1]:
            act  = act.permute(0, 3, 1, 2).contiguous()
            grad = grad.permute(0, 3, 1, 2).contiguous()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(1).squeeze()).cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam

    def remove(self):
        self._fwd.remove(); self._bwd.remove()

def make_overlay(pil_img, cam, size, alpha=0.45):
    img_np  = np.array(pil_img.resize((size, size))).astype(float)
    cam_up  = np.array(Image.fromarray(
        (cam * 255).astype(np.uint8)).resize((size, size))).astype(float) / 255.0
    heatmap = (plt.cm.jet(cam_up)[:, :, :3] * 255)
    overlay = (alpha * heatmap + (1 - alpha) * img_np).clip(0, 255).astype(np.uint8)
    return Image.fromarray(overlay)

# ─────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────
def safe_probs(logits):
    p = torch.softmax(logits.float(), dim=1).detach().numpy()
    return p / p.sum(axis=1, keepdims=True)

def predict(pil_img, models_dict, mode="ensemble"):
    """
    mode: "single" uses swin_focal only
          "ensemble" uses all 4 models
    """
    results = {}
    for name, (model, tf, size) in models_dict.items():
        tensor = tf(pil_img).unsqueeze(0)
        with torch.no_grad():
            out = model(tensor)
        results[name] = safe_probs(out)[0]   # (7,)

    if mode == "single":
        probs = results["swin_focal"]
    else:
        w = {"effb4_v5":0.20,"effb4_focal":0.20,
             "swin_ce":0.25,"swin_focal":0.35}
        probs = sum(w[k] * results[k] for k in w)
        probs = probs / probs.sum()

    pred_idx  = int(np.argmax(probs))
    pred_name = CLASS_NAMES[pred_idx]
    return probs, pred_idx, pred_name, results

def get_gradcam(pil_img, model, tf, size, pred_idx, model_type):
    tensor = tf(pil_img).unsqueeze(0)
    if model_type == "effb4":
        last = model.features[-1]
        target = last.block if isinstance(last, CheckpointedBlock) else last
    else:
        target = model.features[-1]
    cam_obj = GradCAM(model, target)
    cam     = cam_obj(tensor, pred_idx)
    cam_obj.remove()
    return make_overlay(pil_img, cam, size)

# ─────────────────────────────────────────────────────────────
# UI Helpers
# ─────────────────────────────────────────────────────────────
def confidence_bar(probs):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    colors  = ["#e74c3c" if CLASS_NAMES[i] in ["mel","bcc"]
               else "#f39c12" if CLASS_NAMES[i] == "akiec"
               else "#2ecc71"
               for i in range(NUM_CLASSES)]
    bars = ax.barh(
        [CLASS_FULL[c] for c in CLASS_NAMES],
        probs * 100, color=colors, edgecolor="none", height=0.6)
    pred = int(np.argmax(probs))
    bars[pred].set_edgecolor("#1a1a1a")
    bars[pred].set_linewidth(2)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)", fontsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=9)
    for i, (bar, p) in enumerate(zip(bars, probs)):
        ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                f"{p*100:.1f}%", va="center", fontsize=8,
                fontweight="bold" if i==pred else "normal")
    ax.spines[["top","right","left"]].set_visible(False)
    fig.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 About")
    st.markdown("""
**Skin Cancer Classification**

7-class dermoscopy image classifier trained on HAM10000.

**Architecture:**
- EfficientNet-B4 (CE + Focal)
- Swin Transformer-B (CE + Focal)
- 4-model weighted ensemble

**Performance (HAM10000 test):**
- AUC-ROC: **0.9865**
- Accuracy: **91.1%**
- Macro F1: **0.8641**
- Mel recall: **80.2%**
    """)
    st.divider()
    mode = st.radio(
        "Inference mode",
        ["Ensemble (best accuracy)", "Swin-B focal only (fastest)"],
        index=0)
    show_gradcam = st.checkbox("Show Grad-CAM heatmap", value=True)
    show_all_models = st.checkbox("Show per-model breakdown", value=False)
    st.divider()
    st.markdown("⚠️ **Disclaimer:** For research only. Not a medical device.")

# ─────────────────────────────────────────────────────────────
# Main page
# ─────────────────────────────────────────────────────────────
st.title("🔬 Skin Cancer Classification")
st.markdown(
    "Upload a dermoscopy image to classify among **7 skin lesion types** "
    "using a 4-model ensemble (EfficientNet-B4 + Swin Transformer).")

st.info(
    "📌 **Demo tip:** Use images from the "
    "[ISIC archive](https://www.isic-archive.com/) or HAM10000 dataset.",
    icon="ℹ️")

# ─────────────────────────────────────────────────────────────
# Load models (cached — only runs once)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models (first run only)...")
def load_all_models():
    ckpts = {}
    # Download if IDs provided, else look for local files
    for name, file_id in GDRIVE_IDS.items():
        fname = {
            "swin_focal":  "swin_b_focal_best.pth",
            "swin_ce":     "swin_b_ham10000_best.pth",
            "effb4_focal": "effb4_ham10000_focal_best.pth",
            "effb4_v5":    "effb4_ham10000_v5_best.pth",
        }[name]
        local = CKPT_DIR / fname
        if not local.exists():
            if file_id != f"YOUR_{name.upper()}_FILE_ID":
                url = f"https://drive.google.com/uc?id={file_id}"
                gdown.download(url, str(local), quiet=False)
            else:
                st.error(
                    f"Checkpoint `{fname}` not found. "
                    "Update GDRIVE_IDS in app.py or place .pth files in checkpoints/",
                    icon="❌")
                st.stop()
        ckpts[name] = str(local)

    return {
        "effb4_v5":    (load_effb4(ckpts["effb4_v5"]),    tf_eff,  EFFB4_SIZE),
        "effb4_focal": (load_effb4(ckpts["effb4_focal"]),  tf_eff,  EFFB4_SIZE),
        "swin_ce":     (load_swin(ckpts["swin_ce"]),       tf_swin, SWIN_SIZE),
        "swin_focal":  (load_swin(ckpts["swin_focal"]),    tf_swin, SWIN_SIZE),
    }

models_dict = load_all_models()

# ─────────────────────────────────────────────────────────────
# Upload
# ─────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a dermoscopy image",
    type=["jpg", "jpeg", "png"],
    help="JPEG or PNG dermoscopy image")

if uploaded is None:
    # Show sample layout
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 1️⃣ Upload image")
        st.markdown("Drag and drop a dermoscopy image above.")
    with c2:
        st.markdown("#### 2️⃣ Model runs")
        st.markdown("4-model ensemble processes your image in seconds.")
    with c3:
        st.markdown("#### 3️⃣ See results")
        st.markdown("Prediction + confidence + Grad-CAM heatmap.")
    st.stop()

# ─────────────────────────────────────────────────────────────
# Process uploaded image
# ─────────────────────────────────────────────────────────────
pil_img = Image.open(uploaded).convert("RGB")

inf_mode = "single" if "fastest" in mode else "ensemble"
with st.spinner("Analysing image..."):
    probs, pred_idx, pred_name, per_model = predict(
        pil_img, models_dict, mode=inf_mode)

risk_label, risk_color = CLASS_RISK[pred_name]

# ─────────────────────────────────────────────────────────────
# Results layout
# ─────────────────────────────────────────────────────────────
col_img, col_result = st.columns([1, 1.6], gap="large")

with col_img:
    st.markdown("#### Input image")
    st.image(pil_img, use_container_width=True)

    if show_gradcam:
        with st.spinner("Generating Grad-CAM..."):
            swin_focal_model, swin_tf, swin_size = models_dict["swin_focal"]
            overlay = get_gradcam(
                pil_img, swin_focal_model, swin_tf,
                swin_size, pred_idx, "swin")
        st.markdown("#### Grad-CAM (Swin-B focal)")
        st.image(overlay, use_container_width=True,
                 caption="Red = model attention area")

with col_result:
    st.markdown("#### Prediction")

    # Main prediction card
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border-radius: 12px; padding: 20px; margin-bottom: 16px;
            border-left: 5px solid {risk_color};">
          <div style="color:#aaa; font-size:12px; margin-bottom:4px">PREDICTED CLASS</div>
          <div style="color:white; font-size:26px; font-weight:700">
            {CLASS_FULL[pred_name]}
          </div>
          <div style="color:#aaa; font-size:13px; margin-top:4px">
            ({pred_name.upper()})
          </div>
          <div style="margin-top:12px; font-size:15px; color:{risk_color}; font-weight:600">
            {risk_label}
          </div>
          <div style="margin-top:8px; color:#bbb; font-size:13px; line-height:1.6">
            {CLASS_DESC[pred_name]}
          </div>
          <div style="margin-top:14px; color:white; font-size:22px; font-weight:700">
            Confidence: {probs[pred_idx]*100:.1f}%
          </div>
        </div>
        """,
        unsafe_allow_html=True)

    # Confidence chart
    st.markdown("#### Confidence scores")
    fig = confidence_bar(probs)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ─────────────────────────────────────────────────────────────
# Per-model breakdown
# ─────────────────────────────────────────────────────────────
if show_all_models:
    st.markdown("---")
    st.markdown("#### Per-model breakdown")
    cols = st.columns(4)
    model_labels = {
        "effb4_v5":    "EffB4 v5",
        "effb4_focal": "EffB4 focal",
        "swin_ce":     "Swin-B CE",
        "swin_focal":  "Swin-B focal",
    }
    for col, (mname, mprobs) in zip(cols, per_model.items()):
        mp_idx  = int(np.argmax(mprobs))
        mp_name = CLASS_NAMES[mp_idx]
        correct = (mp_idx == pred_idx)
        col.metric(
            label=model_labels[mname],
            value=CLASS_FULL[mp_name],
            delta=f"{mprobs[mp_idx]*100:.1f}%")

# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#888; font-size:12px">
    Built with PyTorch · EfficientNet-B4 · Swin Transformer · HAM10000<br>
    AUC 0.9865 · Accuracy 91.1% · Macro F1 0.864<br>
    ⚠️ For educational and research use only — not a clinical diagnostic tool
    </div>
    """,
    unsafe_allow_html=True)
