"""Speech CNN branch (TensorFlow/Keras): 2-D conv over the MFCC matrix (13 coeffs x 200 frames)."""
from __future__ import annotations

N_MFCC, FRAMES, EMB = 13, 200, 32


def build_speech_cnn(emb_dim: int = EMB):
    from tensorflow import keras
    from tensorflow.keras import layers as L
    inp = keras.Input((N_MFCC, FRAMES, 1))
    x = L.BatchNormalization()(inp)
    for f in (16, 32, 64):
        x = L.Conv2D(f, (3, 3), padding="same", activation="relu")(x); x = L.MaxPool2D((1, 2))(x)
    x = L.GlobalAveragePooling2D()(x)
    emb = L.Dense(emb_dim, activation="relu", name="speech_embedding")(L.Dropout(0.3)(x))
    out = L.Dense(1, activation="sigmoid")(emb)
    return keras.Model(inp, emb, name="speech_encoder"), keras.Model(inp, out, name="speech_classifier")
