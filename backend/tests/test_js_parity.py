"""Cross-check frontend/face.js against backend/features/face.py on the same landmarks (skipped if node is missing)."""
import json, shutil, subprocess, pathlib, numpy as np, pytest
from backend.features import face
from backend.tests.test_features import synthetic_face

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_js_matches_python(tmp_path):
    rng = np.random.default_rng(1)
    lm = synthetic_face(droop=7, asym=9, eye_open=0.22) + rng.normal(0, 0.8, (478, 2))
    (tmp_path / "lm.json").write_text(json.dumps(lm.tolist()))
    script = f"import {{frameFeatures}} from '{ROOT}/frontend/face.js'; import fs from 'fs'; " \
             f"console.log(JSON.stringify(frameFeatures(JSON.parse(fs.readFileSync('{tmp_path}/lm.json')))))"
    (tmp_path / "t.mjs").write_text(script)
    out = json.loads(subprocess.run(["node", str(tmp_path / "t.mjs")], capture_output=True, text=True, check=True).stdout)
    py = face.frame_features(lm)
    for k, v in py.items():
        assert out[k] == pytest.approx(v, rel=1e-9, abs=1e-9), k
