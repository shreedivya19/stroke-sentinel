"""Attention fusion + risk head (PyTorch), data helpers shared by training and inference, and the inference pipeline."""
from __future__ import annotations
import json, os
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .lstm import SessionLSTM
from ..scoring.baseline import NAMES

from .data import user_z, K_BASE   # noqa: F401  (torch-free helper, unit-tested)

D = 32


class AttentionFusion(nn.Module):
    """tokens = [face_emb, speech_emb, LSTM state, current-session z-features] → project to D → attention pool → risk logit."""
    def __init__(self, n_features: int, face_dim=32, speech_dim=32, hidden=32):
        super().__init__()
        self.lstm = SessionLSTM(n_features, hidden)
        self.proj = nn.ModuleList([nn.Linear(d, D) for d in (face_dim, speech_dim, hidden, n_features)])
        self.q = nn.Parameter(torch.randn(D) / D ** 0.5)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, face_emb, speech_emb, z_seq):          # z_seq (N,T,F), last step = current session
        toks = torch.stack([p(t) for p, t in zip(self.proj, (face_emb, speech_emb, self.lstm(z_seq), z_seq[:, -1]))], 1)
        att = torch.softmax((toks * self.q).sum(-1) / D ** 0.5, dim=1)   # (N,4)
        return self.head((att.unsqueeze(-1) * toks).sum(1)).squeeze(-1), att


class Pipeline:
    def __init__(self, face_enc, speech_enc, fusion, meta):
        self.face_enc, self.speech_enc, self.fusion, self.meta = face_enc, speech_enc, fusion.eval(), meta

    def embed(self, mfcc: np.ndarray, face_series) -> tuple[np.ndarray, np.ndarray]:
        from .face_cnn import pad_series
        fe = self.face_enc.predict(pad_series(face_series)[None], verbose=0)
        se = self.speech_enc.predict(np.asarray(mfcc, "float32")[None, :, :, None], verbose=0)
        return fe, se

    @torch.no_grad()
    def score(self, X: np.ndarray, history: list, embeddings) -> np.ndarray:
        """X: (N,F) candidate current-session scalar rows (SHAP perturbs these); history: prior sessions' raw rows."""
        fe, se = embeddings
        hist = np.stack(history).astype(float)
        out = []
        for x in np.atleast_2d(X):
            z = user_z(np.vstack([hist, x[None]]))
            out.append(z)
        z_seq = torch.tensor(np.stack(out))
        n = len(z_seq)
        logit, _ = self.fusion(torch.tensor(fe).repeat(n, 1), torch.tensor(se).repeat(n, 1), z_seq)
        return torch.sigmoid(logit).numpy()


@lru_cache(maxsize=2)
def load_pipeline(ckpt_dir: str) -> Pipeline:
    from tensorflow import keras
    meta = json.load(open(os.path.join(ckpt_dir, "meta.json")))
    fusion = AttentionFusion(len(NAMES))
    fusion.load_state_dict(torch.load(os.path.join(ckpt_dir, "fusion_lstm.pt"), map_location="cpu"))
    return Pipeline(keras.models.load_model(os.path.join(ckpt_dir, "face_cnn.keras")),
                    keras.models.load_model(os.path.join(ckpt_dir, "speech_cnn.keras")), fusion, meta)
