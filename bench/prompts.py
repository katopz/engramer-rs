"""Exercise the upstream PromptIndex and ConfidenceGate in both directions.

Run from the crate root with upstream src on PYTHONPATH, as for exchange.py.
"""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from engramer import ConfidenceGate, PromptIndex


class Tokenizer:
    def get_vocab(self):
        return {"badge": 0, "007": 1, "09": 2, "pass": 3}

    def __call__(self, texts, *, add_special_tokens):
        assert not add_special_tokens
        vocab = self.get_vocab()
        return {"input_ids": [[vocab[w] for w in t.split()] for t in texts]}

    def __len__(self):
        return len(self.get_vocab())


def encode(texts):
    vectors = {"badge": [1, 0, 0], "pass": [0, 1, 0],
               "rent": [0, 0, 1], "weak": [0.1, 0, -1]}
    return np.array([vectors[t] for t in texts], dtype=np.float32)


with TemporaryDirectory() as root:
    src = Path(root)
    dst = src / "rust"
    tokenizer = Tokenizer()
    original = PromptIndex.fit(["badge 007", "badge 09"], tokenizer,
                               encoder=encode, aliases={0: ["pass 007"]},
                               negatives=["rent 007"])
    gate = ConfidenceGate.fit(original, ["pass 007", "weak 007"], [0, None])
    original.save_pretrained(src)
    gate.save_pretrained(src)
    run(["cargo", "run", "--features", "tensors", "--example", "prompts",
         "--", str(src), str(dst), original.vocab_hash], check=True)
    loaded = PromptIndex.from_pretrained(dst, tokenizer=tokenizer, encoder=encode)
    fitted = ConfidenceGate.from_pretrained(dst)
    assert loaded.token_ids == original.token_ids
    np.testing.assert_allclose(fitted.weights, gate.weights, rtol=0, atol=1e-6)
    queries = ["badge 09", "pass 007", "rent 007", "pass 7", "weak 007"]
    for index, confidence in [(original, gate), (loaded, fitted)]:
        assert index.match_many(queries) == [1, 0, None, None, None]
        assert index.match_many(queries, gate=confidence) == [None, 0, None, None, None]
    print("Python ↔ Rust prompt index and confidence gate passed")
