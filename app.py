import os, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="HybridNeuro Console", layout="wide")

CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]
PRETTY = {"glioma": "Glioma", "meningioma": "Meningioma",
          "pituitary": "Pituitary tumor", "notumor": "No tumor"}
BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)

MODELS = {
    "central": {"label": "Centralized (ResNet50 + CBAM)",
                "ckpt": "results_centralized/resnet50_cbam_keras.weights.h5",
                "privacy": "None", "acc": None},
    "fl": {"label": "Federated, non-private (round 10)",
           "ckpt": "ckpt_runD_nodp_10/round_010.weights.h5",
           "privacy": "None", "acc": "94.45%"},
    "dp": {"label": "Federated + differential privacy (round 12)",
           "ckpt": "ckpt_runE_12rounds/round_012.weights.h5",
           "privacy": "epsilon 4.50, delta 1e-5", "acc": "62.94%"},
}
METHODS = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++",
           "scorecam": "Score-CAM", "lime": "LIME", "shap": "SHAP"}
METHOD_HELP = {
    "gradcam": "Grad-CAM: regions that most increased the predicted class score.",
    "gradcampp": "Grad-CAM++: a tighter version of Grad-CAM.",
    "scorecam": "Score-CAM: gradient-free, built from masked-input score changes.",
    "lime": "LIME: outlined regions supported the prediction.",
    "shap": "SHAP: red pushes toward the prediction, blue pushes away.",
}

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.conf {font-family: monospace; font-size: 2rem; margin: 0;}
.cname {font-size: 1.5rem; font-weight: 600; margin: 0;}
</style>
""", unsafe_allow_html=True)


def find_acc(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and "acc" in k.lower() and "test" in k.lower():
                return v
        for v in obj.values():
            r = find_acc(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_acc(v)
            if r is not None:
                return r
    return None


def central_acc():
    try:
        d = json.load(open("results_centralized/resnet50_cbam_keras.json"))
        v = d["test"]["accuracy"]
        if v is None:
            return "n/a"
        return f"{v * 100:.2f}%" if v <= 1 else f"{v:.2f}%"
    except Exception:
        return "n/a"


MODELS["central"]["acc"] = central_acc()


@st.cache_resource(show_spinner="Loading model...")
def load_model(key):
    if key == "central":
        from train_centralized import BUILDERS
        model = BUILDERS["resnet50_cbam"]()
    else:
        from model import build_hybridneuro
        model = build_hybridneuro()
    model.load_weights(MODELS[key]["ckpt"])
    return model


def preprocess(img_bytes):
    import io
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224), Image.BILINEAR)
    rgb = np.array(img, dtype=np.uint8)
    x = rgb.astype(np.float32)[..., ::-1] - BGR_MEAN
    return np.expand_dims(x, 0), rgb


@st.cache_data(show_spinner=False)
def run_predict(key, img_bytes):
    model = load_model(key)
    x, _ = preprocess(img_bytes)
    return model.predict(x, verbose=0)[0].tolist()


def shap_overlay(sv, rgb):
    import cv2
    v = np.squeeze(np.array(sv.values)[0])
    if v.ndim == 3:
        v = v.sum(-1)
    v = cv2.resize(v.astype(np.float32), (224, 224))
    v = v / (np.abs(v).max() + 1e-8)
    a = np.abs(v)[..., None] * 0.75
    color = np.where(v[..., None] > 0, np.array([225, 50, 50]), np.array([50, 100, 230]))
    return np.uint8(rgb * (1 - a) + color * a)


@st.cache_data(show_spinner=False)
def run_explain(key, img_bytes, method, class_idx):
    import xai as X
    model = load_model(key)
    x, rgb = preprocess(img_bytes)
    if method == "gradcam":
        return X.overlay_heatmap(X.grad_cam(model, x, class_idx), rgb)
    if method == "gradcampp":
        return X.overlay_heatmap(X.grad_cam_plusplus(model, x, class_idx), rgb)
    if method == "scorecam":
        return X.overlay_heatmap(X.score_cam(model, x, class_idx), rgb)
    if method == "lime":
        out = X.lime_explain(model, rgb, class_idx, num_samples=300)
        return np.uint8(np.clip(out, 0, 1) * 255)
    sv = X.shap_explain(model, x, None, class_idx)
    return shap_overlay(sv, rgb)


@st.cache_data(show_spinner=False)
def load_examples():
    try:
        import csv
        res = Path("results_centralized")
        pool = list(csv.DictReader(open(res / "pool_unique.csv")))
        label_of = {r["path"]: r["label"] for r in pool}
        sp = json.load(open(res / "split_seed42.json"))
        te = sp["test"]
        return [(f"Test image {i} (true class: {PRETTY[label_of[te[i]]]})", te[i])
                for i in [38, 532, 1055, 0, 3]]
    except Exception:
        return []


def show_result(key, img_bytes, method, title=None):
    probs = run_predict(key, img_bytes)
    top = int(np.argmax(probs))
    M = MODELS[key]
    if title:
        st.markdown(f"**{title}**")
    c1, c2 = st.columns([1, 1])
    with c1:
        try:
            with st.spinner(f"Computing {METHODS[method]}..."):
                ov = run_explain(key, img_bytes, method, top)
            st.image(ov, caption=f"{METHODS[method]} for the predicted class",
                     use_container_width=True)
        except Exception as e:
            st.error(f"Explanation failed: {e}")
    with c2:
        st.caption("PREDICTED CLASS")
        st.markdown(f"<p class='cname'>{PRETTY[CLASS_NAMES[top]]}</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='conf'>{probs[top]*100:.1f}%</p>", unsafe_allow_html=True)
        if probs[top] >= 0.9:
            st.success("High confidence")
        else:
            st.warning("Lower confidence. Review manually.")
        for i, c in enumerate(CLASS_NAMES):
            st.progress(float(probs[i]), text=f"{PRETTY[c]}: {probs[i]*100:.1f}%")
        st.caption(f"Model: {M['label']}  |  Privacy: {M['privacy']}  |  Test accuracy: {M['acc']}")
    return probs[top]


st.title("HybridNeuro Console")
st.caption("Brain tumor MRI classification with federated learning and differential privacy")
st.warning("Research demo. Not a medical device.")

tab1, tab2 = st.tabs(["Analyze", "Privacy and results"])

with tab1:
    left, right = st.columns([1.1, 1])
    with left:
        up = st.file_uploader("Upload an MRI image (JPG or PNG)", type=["jpg", "jpeg", "png"])
        examples = load_examples()
        ex = None
        if examples:
            ex = st.selectbox("Or choose a test image", ["None"] + [e[0] for e in examples])
    with right:
        mkey = st.selectbox("Model", list(MODELS), index=2,
                            format_func=lambda k: MODELS[k]["label"])
        method = st.selectbox("Explanation", list(METHODS), format_func=lambda k: METHODS[k])
        cmp_on = st.checkbox("Compare private and non-private models")

    img_bytes = None
    if up is not None:
        img_bytes = up.getvalue()
    elif ex and ex != "None":
        path = dict(examples)[ex]
        img_bytes = open(path, "rb").read()

    if img_bytes is None:
        st.info("Upload an MRI image or choose a test image to begin.")
    else:
        st.divider()
        if cmp_on:
            a, b = st.columns(2)
            with a:
                ca = show_result("fl", img_bytes, method, "Federated, non-private")
            with b:
                cb = show_result("dp", img_bytes, method, "Federated + DP (epsilon 4.50)")
            st.info(f"Confidence change with privacy: {(cb - ca) * 100:.1f} points. "
                    "Test accuracy: 94.45% (non-private) vs 62.94% (private).")
        else:
            show_result(mkey, img_bytes, method)
        st.caption(METHOD_HELP[method])

with tab2:
    st.subheader("Privacy budget")
    cols = st.columns(6)
    for c, (v, l) in zip(cols, [("4.50", "epsilon"), ("1e-5", "delta"), ("3.5", "noise multiplier"),
                                ("1.0", "clip norm"), ("12", "rounds"), ("5", "clients")]):
        c.metric(l, v)
    st.progress(4.50 / 5.0, text="4.50 used of the 5.00 allowed (requirement FR6)")
    st.write("A lower epsilon means one patient's scan changes the trained model less. "
             "The cost is accuracy: 94.45% without privacy, 62.94% with epsilon 4.50.")

    st.subheader("Accuracy against privacy")
    E = [1.1858, 1.6983, 2.1050, 2.4476, 2.7754, 3.0646, 3.3344, 3.5923, 3.8338, 4.0646, 4.2893, 4.5031]
    A = [32.48, 38.58, 45.32, 50.31, 56.63, 60.72, 60.37, 62.32, 62.04, 62.66, 63.01, 62.94]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(E, A, marker="o", color="#0b6e8a", label="Federated + DP")
    ax.axhline(94.45, color="#1d7f55", linestyle="--", label="Non-private 94.45%")
    ax.axvline(5, color="#b3372b", linestyle=":", label="Limit epsilon = 5")
    ax.set_xlabel("Privacy loss epsilon (lower is more private)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(20, 100)
    ax.grid(alpha=0.25)
    ax.legend(loc="center left")
    st.pyplot(fig)

    st.subheader("How the model was trained")
    dot = """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#e6f2f6", color="#0b6e8a", fontname="Helvetica"];
    A [label="Hospital A"]; B [label="Hospital B"]; C [label="Hospital C"]; D [label="Hospital D"]; E [label="Hospital E"];
    S [label="Server\\naverages 5 updates"];
    A -> S [label="clipped + noised"]; B -> S; C -> S; D -> S; E -> S; }"""
    st.graphviz_chart(dot)
    st.write("Five hospitals train on their own scans. Only clipped, noised updates leave each "
             "hospital, and the server averages them. No image is shared.")

st.caption("Research prototype for thesis evaluation.")
