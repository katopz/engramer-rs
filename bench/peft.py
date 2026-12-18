# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.2", "transformers>=4.57,<5", "peft>=0.18.1,<1"]
# ///
"""Run from the repo root with uv run --no-project --python 3.12 bench/peft.py."""

import os
import sys
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

# Avoid shadowing the installed PEFT library with this script.
sys.path = [p for p in sys.path if Path(p).resolve() != Path(__file__).resolve().parent]
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from peft import PeftModel
from transformers import GPT2Config, GPT2LMHeadModel


@torch.no_grad()
def verify():
    torch.manual_seed(42)
    config = GPT2Config(
        vocab_size=16, n_positions=8, n_embd=12, n_head=2, n_layer=1,
        pad_token_id=0, bos_token_id=None, eos_token_id=None, tie_word_embeddings=False,
    )
    base = GPT2LMHeadModel(config).eval()
    prompts = torch.tensor([[1, 2], [3, 4]])
    hidden = base.transformer(prompts).last_hidden_state[:, -1]
    original = base(prompts).logits[:, -1]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "adapter"
        run(
            ["cargo", "run", "--example", "peft", "--features", "lora,tensors",
             "--", str(folder), *map(str, hidden.flatten().tolist())],
            cwd=Path(__file__).resolve().parents[1], check=True,
        )
        model = PeftModel.from_pretrained(base, str(folder), local_files_only=True).eval()
        with model.disable_adapter():
            torch.testing.assert_close(model(prompts).logits[:, -1], original)
        change = model(prompts).logits[:, -1] - original
        torch.testing.assert_close(change[:, :8], torch.zeros_like(change[:, :8]))
        torch.testing.assert_close(change[:, 10:], torch.zeros_like(change[:, 10:]))
        if not (change[[0, 1], [8, 9]] > 1).all():
            raise AssertionError(change)
        generated = model.generate(prompts, max_new_tokens=1, do_sample=False)[:, -1].tolist()
        if generated != [8, 9]:
            raise AssertionError(generated)
        print("PEFT loaded the Rust adapter. Generated token IDs", generated)


if __name__ == "__main__":
    verify()
