import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config import HEATMAP_OUTPUT_PATH, MODEL_PATH
from preprocess import prepare_model_input

_model = None


def get_model():
    """Lazily load and cache the trained Keras model."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at '{MODEL_PATH}'. Run 'python src/train.py' first."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def find_conv_target(model_to_search):
    """Find the last Conv2D layer, including inside a nested transfer-learning base model."""
    for idx, layer in reversed(list(enumerate(model_to_search.layers))):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return None, None, layer.name
        if isinstance(layer, tf.keras.Model):
            for inner_layer in reversed(layer.layers):
                if isinstance(inner_layer, tf.keras.layers.Conv2D):
                    return idx, layer, inner_layer.name
    return None, None, None


def compute_gradcam_heatmap(model, img_batch):
    """Compute a normalized Grad-CAM heatmap with respect to the final stone prediction."""
    base_idx, base_model, last_conv_name = find_conv_target(model)
    if last_conv_name is None:
        return None

    if base_idx is not None:
        conv_extractor = tf.keras.models.Model(
            inputs=base_model.inputs,
            outputs=[base_model.get_layer(last_conv_name).output, base_model.output],
        )
        x = tf.convert_to_tensor(img_batch, dtype=tf.float32)
        for layer in model.layers[:base_idx]:
            x = layer(x, training=False)

        with tf.GradientTape() as tape:
            conv_outputs, base_out = conv_extractor(x, training=False)
            y = base_out
            for layer in model.layers[base_idx + 1 :]:
                y = layer(y, training=False)
            class_channel = y[:, 0]
    else:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_batch, training=False)
            class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def predict_image(image_path):
    """Run kidney stone prediction and generate a Grad-CAM heatmap overlay."""
    model = get_model()
    has_rescaling = any("rescaling" in layer.name.lower() for layer in model.layers)
    img_rgb, img_batch = prepare_model_input(image_path, has_rescaling=has_rescaling)

    prediction = float(model.predict(img_batch, verbose=0)[0][0])
    if prediction > 0.5:
        label = f"Stone Detected ({prediction * 100:.1f}% Confidence)"
    else:
        label = f"Normal Kidney ({(1.0 - prediction) * 100:.1f}% Confidence)"

    try:
        heatmap = compute_gradcam_heatmap(model, img_batch)
        if heatmap is not None:
            heatmap_uint8 = np.uint8(255 * heatmap)
            colormap = plt.get_cmap("jet")
            heatmap_colors = colormap(np.arange(256))[:, :3][heatmap_uint8]
            heatmap_colors = cv2.resize(
                heatmap_colors, (img_rgb.shape[1], img_rgb.shape[0])
            )

            superimposed_img = heatmap_colors * 0.4 + (img_rgb.astype(np.float32) / 255.0) * 0.6
            superimposed_img = np.clip(superimposed_img, 0.0, 1.0)

            plt.imsave(HEATMAP_OUTPUT_PATH, superimposed_img)
            return label, str(HEATMAP_OUTPUT_PATH)
    except Exception as exc:
        print(f"Heatmap generation bypassed: {exc}")

    return label, str(image_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_ct_image>")
        sys.exit(1)

    pred_label, out_path = predict_image(sys.argv[1])
    print(pred_label)
    print(f"Saved visualization at: {out_path}")
