# /// script
# requires-python = ">=3.12"
# dependencies = ["tokenizers==0.22.2"]
# ///
"""Prepare disjoint sequential splits of public Engramer docs and source."""
import argparse
import json
from pathlib import Path
import subprocess
from tokenizers import Tokenizer
from prepare_native import verify

REV = "9055cbfe564afc1f4fcf22b3e4db5082445c6da7"
DIGEST = "6f32ce20dc35f57a7f9ad1eac03525bd7d30f9df8cea6507e958279cc3657706"
FILES = {
    "docs": ["README.md", "bench/README.md"],
    "rust": ["src/lib.rs", "src/disk.rs", "src/generation.rs", "src/tensors.rs"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.tokenizer, DIGEST)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, paths in FILES.items():
        text = "\n".join(
            subprocess.check_output(
                ["git", "show", f"{REV}:{path}"],
                cwd=Path(__file__).resolve().parents[1], encoding="utf-8",
            )
            for path in paths
        )
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) < 8199:
            raise ValueError(f"Short stream for {name}")
        train, delta, test = ids[:4096], ids[4096:4100], ids[4100:8199]
        fixture = [tokenizer.get_vocab_size(), train, delta, test]
        with (args.output / f"{name}.json").open("x", encoding="utf-8") as out:
            json.dump(fixture, out)
        histories = {}
        for doc in (train, delta):
            for a, b in zip(doc, doc[1:-1]):
                histories.setdefault(b, set()).add(a)
        ambiguous = sum(len(histories.get(x, ())) > 1 for x in test[2:-1])
        print(name, "unique training IDs", len(set(train)), "ambiguous queries", ambiguous)


if __name__ == "__main__":
    main()
