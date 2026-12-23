"""
Build sequences from dataset/raw/<class_name>/*.mp4, train a Bi-LSTM model,
save best_isl_lstm.keras + label_map.json, and export evaluation plots.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from config import (
    RAW_DATASET_DIR,
    CACHE_PATH,
    MODEL_PATH,
    LABEL_MAP_PATH,
    OUTPUTS_DIR,
    SEQUENCE_LENGTH,
    IMAGE_SIZE,
    VIDEO_EXTS,
)
from features import video_to_sequence


def build_isl_lstm(seq_len: int, feat_dim: int, num_classes: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(seq_len, feat_dim), name="landmark_sequence")
    x = tf.keras.layers.Masking(mask_value=0.0)(inp)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True))(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64))(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="ISL_BiLSTM_Local")


def load_or_build_dataset():
    if CACHE_PATH.exists():
        data = np.load(CACHE_PATH, allow_pickle=True)
        return (
            data["X_train"], data["y_train"],
            data["X_val"], data["y_val"],
            data["X_test"], data["y_test"],
            list(data["class_names"]),
        )

    samples = [
        (p.parent.name, p)
        for p in sorted(RAW_DATASET_DIR.rglob("*"))
        if p.suffix.lower() in VIDEO_EXTS
    ]
    if not samples:
        raise FileNotFoundError(
            f"No video files found in {RAW_DATASET_DIR}. "
            "Add videos in dataset/raw/<word_name>/*.mp4 or run collect_data.py first."
        )

    class_names = sorted({lbl for lbl, _ in samples})
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    X_all, y_all = [], []

    for i, (lbl, path) in enumerate(samples, 1):
        print(f"[{i}/{len(samples)}] Processing {lbl}: {path.name}")
        seq = video_to_sequence(path, SEQUENCE_LENGTH, IMAGE_SIZE)
        if seq is not None:
            X_all.append(seq)
            y_all.append(label_to_idx[lbl])

    X_all = np.asarray(X_all, dtype=np.float32)
    y_all = np.asarray(y_all, dtype=np.int64)

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X_all, y_all, test_size=0.30, stratify=y_all, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42
    )

    np.savez_compressed(
        CACHE_PATH,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        class_names=np.array(class_names),
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, class_names


def main():
    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_or_build_dataset()
    LABEL_MAP_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    model = build_isl_lstm(X_train.shape[1], X_train.shape[2], len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=40,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    best_model = tf.keras.models.load_model(str(MODEL_PATH))
    y_pred = np.argmax(best_model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
    print(f"Test Accuracy: {acc:.4f}")
    print(report)

    (OUTPUTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "accuracy_curve.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "loss_curve.png")
    plt.close()

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=len(class_names) <= 20, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png")
    plt.close()


if __name__ == "__main__":
    main()
