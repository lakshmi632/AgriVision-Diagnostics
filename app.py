import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

APP_NAME = "AgriVision Diagnostics"
CONFIDENCE_THRESHOLD = 0.80

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-banner {
        padding: 1.4rem 1.75rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(21, 128, 61, 0.14), rgba(13, 148, 136, 0.08));
        border: 1px solid rgba(21, 128, 61, 0.28);
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.85;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    .panel-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.72;
        margin-bottom: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ADVICE = {
    "healthy": "No disease pattern detected. Continue routine monitoring every few days.",
    "Early_blight": "Prune heavily affected lower leaves, clear fallen plant debris, and practice crop rotation.",
    "Late_blight": (
        "URGENT: Rapidly spreading pathogen. Contact an agricultural extension officer today "
        "and seal infected plants in bags—do not compost them."
    ),
    "Septoria": "Remove infected lower foliage, avoid overhead irrigation, and do not handle wet plants.",
    "Leaf_Mold": "Improve air circulation, reduce canopy humidity, and keep leaves dry.",
}


@st.cache_resource
def load_model():
    with open("classes.json") as f:
        classes = json.load(f)
    return tf.keras.models.load_model("model.keras"), classes


def pretty(name: str) -> str:
    return name.replace("___", " — ").replace("_", " ")


def looks_like_leaf(img: Image.Image) -> bool:
    """Rejects screenshots, documents, and non-plant images lacking organic foliage hues."""
    hsv = np.array(img.resize((224, 224)).convert("HSV"))
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # PIL HSV hue is 0-255; healthy green to blighted yellow/brown foliage sits roughly in 18-105
    foliage_pixels = (hue >= 18) & (hue <= 105) & (sat >= 35) & (val >= 30)
    return float(np.mean(foliage_pixels)) >= 0.12


def heatmap(model, x, index):
    """Grad-CAM: highlights regions that pushed the model toward the predicted class."""
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    pool = next(
        l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)
    )
    features = base(x / 127.5 - 1, training=False)
    with tf.GradientTape() as tape:
        tape.watch(features)
        score = model.layers[-1](pool(features))[:, index]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(features[0] * weights[0], axis=-1))
    return (cam / (tf.reduce_max(cam) + 1e-8)).numpy()


# Sidebar
with st.sidebar:
    st.subheader("Image Capture Guide", divider="gray")
    st.markdown(
        """
        1. **Capture a single leaf** against a plain surface.
        2. **Use bright daylight** without harsh glare or shadows.
        3. **Keep lesions sharp** and centered in the frame.
        """
    )

    st.subheader("Supported Crops", divider="gray")
    st.markdown("- **Tomato** (*Solanum lycopersicum*)\n- **Potato** (*Solanum tuberosum*)")

    st.subheader("Agronomy Helpline", divider="gray")
    st.info("**Kisan Call Centre**\n\nToll-Free: **1800-180-1551**")

# Header Banner
st.markdown(
    f"""
    <div class="hero-banner">
        <p class="hero-title">{APP_NAME}</p>
        <p class="hero-subtitle">
            Computer-vision foliar disease screening for Tomato and Potato crops with Grad-CAM visual attribution.
            Designed as an early screening aid—confirm with an agricultural officer before applying treatment.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Input Tabs
upload_tab, camera_tab = st.tabs(["Upload Leaf Images", "Live Camera Capture"])
with upload_tab:
    files = st.file_uploader(
        "Select one or more leaf images (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
with camera_tab:
    camera_on = st.toggle("Enable camera feed")
    shot = st.camera_input("Capture leaf sample") if camera_on else None

photos = list(files or []) + ([shot] if shot else [])

if not photos:
    st.container(border=True).markdown(
        "**No samples loaded.** Upload one or more leaf images above or switch to **Live Camera Capture** to start screening."
    )

report = []
if photos:
    model, classes = load_model()

for idx, photo in enumerate(photos, start=1):
    img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")

    # Non-leaf validation gate
    if not looks_like_leaf(img):
        with st.container(border=True):
            st.markdown(f"#### Sample {idx} — `{photo.name}`")
            col_img, col_err = st.columns([1, 2.45], gap="large")
            with col_img:
                st.image(img, use_container_width=True)
            with col_err:
                st.error(
                    "**Invalid Image — No Leaf Detected**\n\n"
                    "This image does not appear to contain a plant leaf. Please upload a clear, "
                    "close-up photograph of a Tomato or Potato leaf against a plain background."
                )
        report.append(
            {
                "Sample": photo.name,
                "Status": "Rejected (Not a Leaf)",
                "Classification": "N/A",
                "Confidence": "—",
            }
        )
        continue

    x = np.array(img.resize((224, 224)), dtype="float32")[None]
    probs = model.predict(x, verbose=0)[0]
    top = int(probs.argmax())
    sure = probs[top] >= CONFIDENCE_THRESHOLD
    is_healthy = "healthy" in classes[top].lower()

    with st.container(border=True):
        st.markdown(f"#### Sample {idx} — `{photo.name}`")
        left, mid, right = st.columns([1, 1, 1.45], gap="large")

        with left:
            st.markdown('<div class="panel-label">Original Specimen</div>', unsafe_allow_html=True)
            st.image(img, use_container_width=True)

        with mid:
            st.markdown('<div class="panel-label">Grad-CAM Attention Map</div>', unsafe_allow_html=True)
            cam = Image.fromarray(np.uint8(heatmap(model, x, top) * 255)).resize(img.size)
            red = Image.new("RGB", img.size, (220, 38, 38))
            st.image(
                Image.composite(red, img, cam.point(lambda v: v // 2)),
                use_container_width=True,
            )

        with right:
            st.markdown('<div class="panel-label">Diagnostic Assessment</div>', unsafe_allow_html=True)
            if not sure:
                st.warning(
                    f"**Inconclusive Screening ({probs[top]:.0%} confidence)**\n\n"
                    f"Prediction confidence is below the {CONFIDENCE_THRESHOLD:.0%} threshold. "
                    "Ensure the image shows a single Tomato or Potato leaf in bright, even lighting, "
                    "or consult an agricultural specialist."
                )
            else:
                if is_healthy:
                    st.success(f"**{pretty(classes[top])}** ({probs[top]:.0%} confidence)")
                else:
                    st.error(f"**Suspected: {pretty(classes[top])}** ({probs[top]:.0%} confidence)")

                advice_text = next(
                    (v for k, v in ADVICE.items() if k in classes[top]),
                    "Please consult a local agricultural officer for targeted management advice.",
                )
                st.markdown(f"**Recommended Action:** {advice_text}")

            st.markdown(
                '<div class="panel-label" style="margin-top: 1rem;">Top 3 Class Probabilities</div>',
                unsafe_allow_html=True,
            )
            for i in probs.argsort()[::-1][:3]:
                st.progress(float(probs[i]), text=f"{pretty(classes[i])} — {probs[i]:.1%}")

    status = (
        "Inconclusive"
        if not sure
        else ("Healthy" if is_healthy else "Disease Suspected")
    )
    report.append(
        {
            "Sample": photo.name,
            "Status": status,
            "Classification": pretty(classes[top]) if sure else "Inconclusive",
            "Confidence": f"{probs[top]:.1%}",
        }
    )

if report:
    st.divider()
    st.subheader("Batch Screening Summary")

    total = len(report)
    healthy_count = sum(1 for r in report if r["Status"] == "Healthy")
    alert_count = sum(1 for r in report if r["Status"] == "Disease Suspected")
    rejected_count = sum(1 for r in report if r["Status"] == "Rejected (Not a Leaf)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples Uploaded", total)
    c2.metric("Healthy Leaves", healthy_count)
    c3.metric("Attention Required", alert_count)
    c4.metric("Rejected / Non-Leaf", rejected_count)

    table = pd.DataFrame(report)
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button(
        label="Export Screening Report (CSV)",
        data=table.to_csv(index=False),
        file_name="agrivision_screening_report.csv",
        mime="text/csv",
        type="primary",
    )