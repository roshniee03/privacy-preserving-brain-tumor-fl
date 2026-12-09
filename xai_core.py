"""
xai_core.py -- Five-method XAI module for the centralized ResNet50+CBAM
HybridNeuro-family model: Grad-CAM, Grad-CAM++, Score-CAM (gradient-based /
gradient-free, implemented directly in TF against the model's last conv
layer), LIME (perturbation-based, via the `lime` package), and SHAP
(attribution-based, via the `shap` package).

All five explain the SAME prediction from the SAME trained checkpoint --
no retraining involved (Section 3.6.4 / FR4 of the thesis).
"""
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]

# Same Keras/Caffe-style normalization validated throughout this project
# (train_centralized.py's to_model_space(mode="keras")).
BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def load_and_preprocess(path, size=224):
    """Returns (model_input [1,H,W,3] float32 keras-normalized,
                display_img [H,W,3] uint8 RGB for overlays)."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    rgb_uint8 = np.array(img, dtype=np.uint8)
    x = rgb_uint8.astype(np.float32)
    x_bgr = x[..., ::-1] - BGR_MEAN          # RGB->BGR, mean-subtract (no rescale)
    return np.expand_dims(x_bgr, axis=0), rgb_uint8


def find_last_conv_layer(model):
    """Auto-detects the last layer with a 4D (batch,H,W,C) output -- this is
    the feature map Grad-CAM/Grad-CAM++/Score-CAM need, whatever the exact
    layer name is in your model.py (works for plain ResNet50+CBAM or any
    variant without hardcoding a name). Uses layer.output.shape (a
    TensorShape) rather than layer.output_shape, since output_shape is not
    always a plain tuple across TF versions."""
    for layer in reversed(model.layers):
        try:
            out = layer.output
            shape = out.shape
        except Exception:
            continue
        if shape is not None and len(shape) == 4:
            return layer.name
    raise ValueError("No 4D conv-like layer found in model.")


def _predict_fn(model):
    def f(x):
        return model(x, training=False).numpy()
    return f


# ---------------------------------------------------------------------------
# 1. Grad-CAM
# ---------------------------------------------------------------------------
def gradcam(model, x, class_idx, layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x)
        loss = preds[:, class_idx]
    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))          # GAP over gradients
    cam = tf.reduce_sum(weights[:, None, None, :] * conv_out, axis=-1)
    cam = tf.nn.relu(cam)[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam


# ---------------------------------------------------------------------------
# 2. Grad-CAM++
# ---------------------------------------------------------------------------
def gradcam_plusplus(model, x, class_idx, layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape3:
        with tf.GradientTape() as tape2:
            with tf.GradientTape() as tape1:
                conv_out, preds = grad_model(x)
                loss = preds[:, class_idx]
            grads = tape1.gradient(loss, conv_out)
        grads2 = tape2.gradient(grads, conv_out)
    grads3 = tape3.gradient(grads2, conv_out)

    global_sum = tf.reduce_sum(conv_out, axis=(1, 2), keepdims=True)
    alpha_num = grads2
    alpha_denom = 2.0 * grads2 + global_sum * grads3
    alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.ones_like(alpha_denom))
    alphas = alpha_num / alpha_denom
    weights = tf.reduce_sum(alphas * tf.nn.relu(grads), axis=(1, 2))
    cam = tf.reduce_sum(weights[:, None, None, :] * conv_out, axis=-1)
    cam = tf.nn.relu(cam)[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam


# ---------------------------------------------------------------------------
# 3. Score-CAM (gradient-free)
# ---------------------------------------------------------------------------
def scorecam(model, x, class_idx, layer_name, max_channels=64, batch_size=16):
    act_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output])
    activations = act_model(x)[0].numpy()          # (h, w, C)
    h, w, C = activations.shape
    n_use = min(C, max_channels)
    idx = np.linspace(0, C - 1, n_use).astype(int)  # subsample channels for speed

    masks = []
    for c in idx:
        amap = activations[..., c]
        amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
        amap = tf.image.resize(amap[..., None], (224, 224)).numpy()[..., 0]
        masks.append(amap)
    masks = np.stack(masks, axis=0)                  # (n_use, 224, 224)

    base_img = (x[0] + BGR_MEAN)[..., ::-1]           # back to RGB 0-255 for masking
    scores = []
    for i in range(0, n_use, batch_size):
        batch_masks = masks[i:i + batch_size]
        masked = base_img[None, ...] * batch_masks[..., None]
        masked_bgr = masked[..., ::-1] - BGR_MEAN
        preds = model(masked_bgr.astype(np.float32), training=False).numpy()
        scores.append(preds[:, class_idx])
    scores = np.concatenate(scores)
    weights = scores / (scores.sum() + 1e-8)

    cam = np.tensordot(weights, masks, axes=(0, 0))
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    return cam


# ---------------------------------------------------------------------------
# 4. LIME (perturbation-based)
# ---------------------------------------------------------------------------
def lime_explain(model, rgb_uint8, class_idx, num_samples=500):
    from lime import lime_image

    def batch_predict(images_rgb):
        arr = images_rgb.astype(np.float32)
        arr_bgr = arr[..., ::-1] - BGR_MEAN
        return model(arr_bgr, training=False).numpy()

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        rgb_uint8, batch_predict, top_labels=4, hide_color=0,
        num_samples=num_samples
    )
    temp, mask = explanation.get_image_and_mask(
        class_idx, positive_only=True, num_features=8, hide_rest=False
    )
    return temp, mask


# ---------------------------------------------------------------------------
# 5. SHAP (attribution-based)
# ---------------------------------------------------------------------------
def shap_explain(model, x, background, class_idx, nsamples=100):
    import shap

    def f(data):
        data_bgr = data
        return model(data_bgr, training=False).numpy()

    masker = shap.maskers.Image("inpaint_telea", x[0].shape)
    explainer = shap.Explainer(f, masker, output_names=CLASS_NAMES)
    sv = explainer(x, max_evals=nsamples, outputs=[class_idx])
    return sv.values[0][..., 0]   # per-pixel attribution map for class_idx


# ---------------------------------------------------------------------------
# Visualization: combine all five into one panel
# ---------------------------------------------------------------------------
def overlay(rgb_uint8, heatmap, alpha=0.45):
    hm = tf.image.resize(heatmap[..., None], (224, 224)).numpy()[..., 0]
    colored = cm.jet(hm)[..., :3]
    out = (1 - alpha) * (rgb_uint8 / 255.0) + alpha * colored
    return np.clip(out, 0, 1)


def save_combined(rgb_uint8, cams, lime_img, shap_map, true_label, pred_label,
                   confidence, out_path):
    fig, axes = plt.subplots(1, 6, figsize=(20, 4))
    axes[0].imshow(rgb_uint8); axes[0].set_title(f"Original\ntrue={true_label}"); axes[0].axis("off")

    titles = ["Grad-CAM", "Grad-CAM++", "Score-CAM"]
    for ax, title, cam in zip(axes[1:4], titles, cams):
        ax.imshow(overlay(rgb_uint8, cam)); ax.set_title(title); ax.axis("off")

    axes[4].imshow(lime_img); axes[4].set_title("LIME"); axes[4].axis("off")

    shap_norm = (shap_map - shap_map.min()) / (shap_map.max() - shap_map.min() + 1e-8)
    axes[5].imshow(overlay(rgb_uint8, shap_norm)); axes[5].set_title("SHAP"); axes[5].axis("off")

    fig.suptitle(f"pred={pred_label} (conf={confidence:.2f})  |  true={true_label}", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
