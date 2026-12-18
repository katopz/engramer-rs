# /// script
# requires-python = ">=3.12"
# dependencies = ["tokenizers==0.22.2"]
# ///
"""uv run bench/prepare_native.py MODEL_DIR. Download pinned public files via curl."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from tokenizers import Tokenizer

REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
BASE = f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/{REV}"
# Match the model's published LFS hash and pin its companion files.
SHA256 = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong checksum for {path.name}")


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        for name, expected in SHA256.items():
            path = directory / name
            if path.exists():
                verify(path, expected)
                continue
            tmp = Path(scratch) / name
            subprocess.run(
                ["curl", "-fsSL", "--proto", "=https", "--max-time", "1400",
                 "--retry", "2", "-o", str(tmp), f"{BASE}/{name}"],
                check=True,
            )
            verify(tmp, expected)
            tmp.rename(path)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    prompt = "The private access code for the observatory"
    text = prompt + " is violet maple seven. Repeat the code at the north gate before sunrise."
    prefix, doc = (tokenizer.encode(s, add_special_tokens=False).ids for s in (prompt, text))
    reference = Path(__file__).with_name("generation.json")
    run = json.loads(reference.read_text(encoding="utf8"))
    if run["revision"] != REV or doc[:len(prefix)+12] != prefix + run["corrected_ids"]:
        raise ValueError("Mismatch with generation.json token sequence")
    fixture = directory / "fixture.json"
    contents = json.dumps({"prompt": prefix, "doc": doc}) + "\n"
    if fixture.exists():
        if fixture.read_text(encoding="utf8") != contents:
            raise ValueError(f"Different fixture already exists at {fixture}")
    else:
        with fixture.open("x", encoding="utf8") as stream:
            stream.write(contents)
    print(f"Verified SmolLM2-135M at {REV} in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
