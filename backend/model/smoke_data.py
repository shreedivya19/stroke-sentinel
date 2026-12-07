"""SYNTHETIC data generator used ONLY to prove train.py runs end-to-end. It carries no clinical meaning; never ship its checkpoints.
    python -m backend.model.smoke_data /tmp/smoke.npz"""
import sys, numpy as np
from ..scoring.baseline import NAMES

def make(path, users=40, sessions=8, seed=0):
    r = np.random.default_rng(seed); U, S, L, X, F, M = [], [], [], [], [], []
    base = np.array([.05, .3, .03, 3, 150, 30, 130, .2, 25, 12, 20])
    for u in range(users):
        lab = u % 2
        for s in range(1, sessions + 1):
            drift = lab * max(0, s - 3) * .06
            x = base * (1 + r.normal(0, .03, len(NAMES))); x[[0, 3, 7]] *= 1 + 4 * drift; x[[6, 8, 9]] *= 1 - drift
            U.append(u); S.append(s); L.append(lab); X.append(x)
            F.append(np.tile([x[0], x[1], x[2], x[3]], (150, 1)) + r.normal(0, .01, (150, 4))); M.append(r.normal(0, 1, (13, 200)))
    np.savez(path, user_id=np.array(U), session_idx=np.array(S), label=np.array(L), scalars=np.array(X), face_seq=np.array(F), mfcc=np.array(M))

if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "/tmp/smoke.npz"); print("wrote synthetic SMOKE data (not real)")
