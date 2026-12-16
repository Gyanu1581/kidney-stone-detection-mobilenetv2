import os

# Mute annoying TensorFlow C++ backend warnings (Must be before importing tf)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras import callbacks

from config import BATCH_SIZE, IMG_SIZE, MODEL_DIR, MODEL_PATH, SEED, find_dataset_dir
from model import build_model

EPOCHS = 30


def load_datasets():
    """Load training and validation datasets from the resolved dataset directory."""
    data_dir = str(find_dataset_dir())
    print(f"📁 Found clean data at: {data_dir}")

    # 1. Load Training Data
    train_data = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    # 2. Load Validation Data (Pristine, completely unaugmented)
    val_data = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    # Performance optimization: Load data into RAM to keep the GPU/CPU fed faster
    autotune = tf.data.AUTOTUNE
    train_data = train_data.cache().prefetch(buffer_size=autotune)
    val_data = val_data.cache().prefetch(buffer_size=autotune)
    return train_data, val_data


def train():
    train_data, val_data = load_datasets()
    model = build_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks to prevent overfitting and help the model un-stick itself
    early_stop = callbacks.EarlyStopping(
        monitor="val_accuracy", patience=5, restore_best_weights=True
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6
    )

    print("\n🚀 Starting training...")
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[early_stop, reduce_lr],
        verbose=2,  # Keeps the terminal clean (one line per epoch)
    )

    # Ensure the save directory exists
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\n✅ Training complete. Best model saved to '{MODEL_PATH}'.")


if __name__ == "__main__":
    train()
