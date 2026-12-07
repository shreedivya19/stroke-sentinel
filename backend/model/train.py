"""Train the Stroke Sentinel model on a REAL labelled dataset you supply.

DATA FORMAT  (one .npz, one row per completed session, rows for a user in chronological order)
  user_id      (N,)        str/int  participant id. Splits are made BY USER so no person appears in two splits.
  session_idx  (N,)        int      1,2,3,... (1-3 are the baseline sessions; sessions >=4 become training samples)
  label        (N,)        int 0/1  participant-level outcome per YOUR protocol (e.g. 1 = clinically confirmed stroke/TIA
                                    within the follow-up window), identical for all rows of a user
  scalars      (N,11)      float    columns in backend.scoring.baseline.NAMES order (same features the app computes)
  face_seq     (N,150,4)   float    per-frame [symmetry_index, ear_mean, ear_asymmetry, |mouth_angle|], zero-padded
  mfcc         (N,13,200)  float    MFCC matrix exactly as the app stores it

STAGES   1) Keras face CNN  2) Keras speech CNN  (each pre-trained on the label, then used as frozen encoders)
         3) PyTorch LSTM + attention fusion + risk head on [CNN embeddings, z-scored history]
SPLIT    60/20/20 train/val/test by user, stratified on label, seeded.
METRICS  AUC, sensitivity, specificity — threshold chosen on VAL (Youden J), reported on TEST. Written to meta.json.
OUTPUT   <out>/face_cnn.keras, speech_cnn.keras, fusion_lstm.pt, meta.json   (best-val checkpoints)

    python -m backend.model.train --data my_dataset.npz --out backend/model/checkpoints --epochs 40
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from ..scoring.baseline import NAMES
from .data import user_z, K_BASE


def load(path):
    d = np.load(path, allow_pickle=True)
    need = {"user_id", "session_idx", "label", "scalars", "face_seq", "mfcc"}
    if need - set(d.files): raise SystemExit(f"Dataset is missing arrays: {sorted(need - set(d.files))}")
    if d["scalars"].shape[1] != len(NAMES): raise SystemExit(f"scalars must have {len(NAMES)} columns: {NAMES}")
    return {k: d[k] for k in d.files}


def split_users(user, label, seed):
    ids = np.array(sorted(set(user.tolist()))); lab = np.array([label[user == u][0] for u in ids])
    tr, rest, _, lrest = train_test_split(ids, lab, test_size=0.4, stratify=lab, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=lrest, random_state=seed)
    return set(tr), set(va), set(te)


def build_samples(D, users):
    """One sample per session idx>K_BASE; z_seq = that user's z-scored sessions up to and including this one (padded left)."""
    rows = []
    for u in users:
        m = np.where(D["user_id"] == u)[0]; m = m[np.argsort(D["session_idx"][m])]
        if len(m) <= K_BASE: continue
        z = user_z(D["scalars"][m].astype(float))
        for j in range(K_BASE, len(m)): rows.append((m[j], z[: j + 1]))
    return rows


def pad_seq(seqs, T):
    out = np.zeros((len(seqs), T, len(NAMES)), "float32")
    for i, s in enumerate(seqs): s = s[-T:]; out[i, T - len(s):] = s     # left-pad with zeros (= "at baseline")
    return out


def metrics(y, p, thr):
    pred = p >= thr; tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    return {"auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "sensitivity": float(tp / max(1, (y == 1).sum())), "specificity": float(tn / max(1, (y == 0).sum())), "threshold": float(thr), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="backend/model/checkpoints")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", action="store_true", help="mark meta as smoke-test (synthetic data)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import tensorflow as tf, torch
    from tensorflow import keras
    from .face_cnn import build_face_cnn; from .speech_cnn import build_speech_cnn; from .fusion import AttentionFusion
    tf.keras.utils.set_random_seed(a.seed); torch.manual_seed(a.seed)
    D = load(a.data); tr_u, va_u, te_u = split_users(D["user_id"], D["label"], a.seed)
    S = {n: build_samples(D, u) for n, u in (("train", tr_u), ("val", va_u), ("test", te_u))}
    if not all(S.values()): raise SystemExit("Each split needs users with more than 3 sessions.")
    idx = {n: np.array([i for i, _ in S[n]]) for n in S}; y = {n: D["label"][idx[n]].astype("float32") for n in S}
    T = int(max(len(z) for n in S for _, z in S[n])); Z = {n: pad_seq([z for _, z in S[n]], T) for n in S}
    face = {n: D["face_seq"][idx[n]].astype("float32") for n in S}; mf = {n: D["mfcc"][idx[n]].astype("float32")[..., None] for n in S}
    cb = lambda p: [keras.callbacks.ModelCheckpoint(p, monitor="val_auc", mode="max", save_best_only=True),
                    keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=8, restore_best_weights=True)]
    enc = {}
    for name, build, X in (("face_cnn", build_face_cnn, face), ("speech_cnn", build_speech_cnn, mf)):
        e, c = build(); c.compile("adam", "binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
        c.fit(X["train"], y["train"], validation_data=(X["val"], y["val"]), epochs=a.epochs, batch_size=32, verbose=2, callbacks=cb(os.path.join(a.out, f"_{name}_cls.keras")))
        e.save(os.path.join(a.out, f"{name}.keras")); enc[name] = e
    emb = {n: (torch.tensor(enc["face_cnn"].predict(face[n], verbose=0)), torch.tensor(enc["speech_cnn"].predict(mf[n], verbose=0))) for n in S}
    net = AttentionFusion(len(NAMES)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    pw = torch.tensor((y["train"] == 0).sum() / max(1, (y["train"] == 1).sum())); lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    pred = lambda n: torch.sigmoid(net(*emb[n], torch.tensor(Z[n]))[0]).detach().numpy()
    best, bad = -1, 0
    for ep in range(a.epochs):
        net.train(); perm = np.random.default_rng(a.seed + ep).permutation(len(y["train"]))
        for b in range(0, len(perm), 32):
            i = perm[b:b + 32]; opt.zero_grad()
            loss = lossf(net(emb["train"][0][i], emb["train"][1][i], torch.tensor(Z["train"][i]))[0], torch.tensor(y["train"][i])); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): auc = roc_auc_score(y["val"], pred("val")) if len(set(y["val"])) > 1 else 0
        print(f"fusion epoch {ep + 1}: val AUC {auc:.3f}")
        if auc > best: best, bad = auc, 0; torch.save(net.state_dict(), os.path.join(a.out, "fusion_lstm.pt"))
        else:
            bad += 1
            if bad >= 8: break
    net.load_state_dict(torch.load(os.path.join(a.out, "fusion_lstm.pt"))); net.eval()
    with torch.no_grad(): pv, pt = pred("val"), pred("test")
    fpr, tpr, thr = roc_curve(y["val"], pv); t = float(thr[np.argmax(tpr - fpr)])
    meta = {"feature_names": NAMES, "val": metrics(y["val"], pv, t), "test": metrics(y["test"], pt, t), "seed": a.seed,
            "n_users": {"train": len(tr_u), "val": len(va_u), "test": len(te_u)}, "smoke_test_synthetic_data": bool(a.smoke)}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2); print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
