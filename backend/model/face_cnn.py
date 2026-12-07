"""Face CNN branch (TensorFlow/Keras): 1-D conv over the per-frame face-feature series (T=150, 4 channels)."""
from __future__ import annotations

SEQ_LEN, N_CH, EMB = 150, 4, 32


def build_face_cnn(emb_dim: int = EMB):
    from tensorflow import keras
    from tensorflow.keras import layers as L
    inp = keras.Input((SEQ_LEN, N_CH))
    x = L.BatchNormalization()(inp)
    for f in (32, 64):
        x = L.Conv1D(f, 5, padding="same", activation="relu")(x); x = L.MaxPool1D(2)(x)
    x = L.GlobalAveragePooling1D()(x)
    emb = L.Dense(emb_dim, activation="relu", name="face_embedding")(L.Dropout(0.3)(x))
    out = L.Dense(1, activation="sigmoid")(emb)
    return keras.Model(inp, emb, name="face_encoder"), keras.Model(inp, out, name="face_classifier")


def pad_series(series, length: int = SEQ_LEN):
    import numpy as np
    a = np.zeros((length, N_CH), dtype="float32")
    s = np.asarray(series, dtype="float32").reshape(-1, N_CH)[:length] if len(series) else a[:0]
    a[: len(s)] = s
    return a
