"""One-shot golden fixture generator for the ver.0.03 port parity tests.

Run from the oracle clone with its src/ on PYTHONPATH (read-only):
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.raw/Engramer/src uv run --no-project \
  --with numpy==2.4.6 -- python bench/golden003.py

Writes tests/fixtures/projection_augmented.json and prints the calibrated
threshold goldens that the Rust tests inline.
"""

import itertools
import json
from pathlib import Path

import numpy as np

from engramer.projection import SemanticProjection, mine_hard_negatives

out = Path("tests/fixtures")
out.mkdir(parents=True, exist_ok=True)

cases = []
for n, d in [(2, 11), (10, 10), (20, 4)]:
    rng = np.random.default_rng(45)
    x, y = rng.normal(size=(2, n, d))
    x[-1] = x[0]
    anchor = np.sqrt(0.3) * np.eye(d)
    expected = np.linalg.lstsq(
        np.vstack([x, anchor]), np.vstack([y, anchor]), rcond=None
    )[0]
    model = SemanticProjection.fit(x, y, ridge=0.3)
    assert model.matrix.dtype == np.float32
    assert np.allclose(model.matrix, expected, atol=1e-6), (n, d)
    z = x @ expected
    target = z / np.linalg.norm(z, axis=1)[:, None]
    assert np.allclose(model(x), target, atol=1e-6), (n, d)
    cases.append(
        {
            "n": n,
            "d": d,
            "ridge": 0.3,
            "x": x.tolist(),
            "y": y.tolist(),
            "expected": expected.tolist(),
            "projected": model(x).tolist(),
        }
    )

(out / "projection_augmented.json").write_text(json.dumps(cases), encoding="utf8")
print("wrote", out / "projection_augmented.json")

# Chunk-boundary mining reference (numpy seed 77) for the report; the Rust test
# replays the property with deterministic local inputs (numpy's PCG64 is not
# ported), so only the expected indices are recorded here.
rng = np.random.default_rng(77)
p = rng.normal(size=(513, 6))
n = rng.normal(size=(1025, 6))
n[-1] = p[-1]
unit_p = p / np.linalg.norm(p, axis=1, keepdims=True)
unit_n = n / np.linalg.norm(n, axis=1, keepdims=True)
reference = np.argsort(-(unit_n @ unit_p.T).max(axis=1), kind="stable")[:8]
top = mine_hard_negatives(p, n)
assert top.tolist() == reference.tolist()
print("mining chunk reference:", reference.tolist())
