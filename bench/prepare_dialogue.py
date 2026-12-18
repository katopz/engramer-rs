# /// script
# requires-python = ">=3.12"
# dependencies = ["tokenizers==0.22.2"]
# ///
"""Prepare independent MultiWOZ 2.2 conversations for backend_compare."""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer
from prepare_lookup import DIGEST
from prepare_native import verify

HASHES = {
    "train": "895a8109bf01fa5ecf15ccdbd2dfe1628bd923f6b61dcd2e26b10ee5076a1596",
    "test": "d6f43876cf130fdb2dfa8f96bc056b0995354137f02122e004925d01264ed386",
}


def sample(dialogues, tokenizer, labeled, *, evaluation):
    remaining = 4096
    docs = []
    # Each evaluation conversation needs three prefix tokens before the
    # first next-token query. Never splice two conversations together.
    extra = 3 if evaluation else 0
    for dialogue in dialogues:
        turns = [
            (turn["speaker"] + ": " if labeled else "") + turn["utterance"]
            for turn in dialogue["turns"]
        ]
        ids = tokenizer.encode("\n".join(turns), add_special_tokens=False).ids
        if len(ids) <= extra:
            continue
        if not remaining:
            if evaluation:
                break
            if len(ids) >= 4:
                return docs, ids[:4]
            continue
        part = ids[:remaining + extra]
        docs.append(part)
        remaining -= len(part) - extra
    if remaining or not evaluation:
        raise ValueError("Too few tokens for this cohort")
    return docs, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    verify(args.tokenizer, DIGEST)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    data = {}
    seen = set()
    for split, digest in HASHES.items():
        path = args.directory / f"{split}.json"
        verify(path, digest)
        data[split] = json.loads(path.read_text(encoding="utf-8"))
        for dialogue in data[split]:
            key = dialogue["dialogue_id"]
            if key in seen:
                raise ValueError(f"Duplicate conversation {key}")
            seen.add(key)
    for i in range(3):
        cohort = slice(i * 128, (i + 1) * 128)
        for labeled in (False, True):
            train, delta = sample(data["train"][cohort], tokenizer, labeled, evaluation=False)
            test, _ = sample(data["test"][cohort], tokenizer, labeled, evaluation=True)
            name = ("roles" if labeled else "plain") + str(i)
            with (args.directory / f"{name}.json").open("x", encoding="utf-8") as out:
                json.dump([tokenizer.get_vocab_size(), train, delta, test], out)
            print(name, len(train), len(test), len({x for doc in train for x in doc}))


if __name__ == "__main__":
    main()
