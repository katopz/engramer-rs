"""Frozen MPS generation with a common Transformers loop and two suffix backends."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

import torch
import transformers
from engramer import EngramAdapter
from engramer.generation import EngramLogitsProcessor

MODEL = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


class Worker:
    def __init__(self, process, config, doc):
        self.config = config
        self.process = process
        print(config.vocab_size, file=process.stdin)
        print(*doc, file=process.stdin, flush=True)
        self.stats = tuple(map(int, process.stdout.readline().split()))

    def lookup(self, suffix):
        print(*suffix, file=self.process.stdin, flush=True)
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("lookup worker exited")
        return {int(k): float(v) for k, v in (pair.split(":") for pair in line.split())}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-snapshot", help="local copy of pinned SmolLM2 model")
    parser.add_argument("--smoke", action="store_true", help="check only, without timing")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required")
    name = args.local_snapshot or MODEL
    tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=REV)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, revision=REV, dtype=torch.float16, use_safetensors=True
    ).eval().requires_grad_(False).to("mps")
    if model.config.model_type != "llama" or model.config.vocab_size != len(tokenizer):
        raise ValueError("unexpected model or vocabulary")
    prompt = "The private access code for the observatory"
    text = prompt + " is violet maple seven. Repeat the code at the north gate before sunrise."
    doc = tokenizer.encode(text, add_special_tokens=False)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    steps = 12
    expected = doc[len(prefix):len(prefix)+steps]
    if doc[:len(prefix)] != prefix or len(expected) != steps:
        raise ValueError("unexpected tokenization")
    inputs = torch.tensor([prefix], device="mps")
    memory = EngramAdapter.fit([doc], vocab_size=len(tokenizer))
    worker = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release/examples/generate"
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf8") as process:
        rust = Worker(process, memory.config, doc)
        if rust.stats != (memory.num_contexts, memory.nnz):
            raise ValueError("fit statistics differ")
        processors = {"base": [], "python": [memory.logits_processor(strength=3)],
                      "rust": [EngramLogitsProcessor(rust, 3)]}

        def run(arm):
            torch.mps.synchronize()
            start = None if args.smoke else perf_counter()
            ids = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                 logits_processor=processors[arm], do_sample=False,
                                 min_new_tokens=steps, max_new_tokens=steps, use_cache=True,
                                 pad_token_id=tokenizer.eos_token_id)
            torch.mps.synchronize()
            elapsed = None if start is None else perf_counter() - start
            return ids[0, len(prefix):].tolist(), elapsed

        base = run("base")[0]
        if base == expected:
            raise ValueError("base model already reproduced the memory")
        samples = []
        for i in range(1 if args.smoke else 8):
            pair = {}
            for arm in (("python", "rust") if i % 2 else ("rust", "python")):
                output, pair[arm] = run(arm)
                if output != expected:
                    raise ValueError((arm, output, expected))
            if i:
                samples.append(pair)
        process.stdin.close()
        if process.wait(timeout=10):
            raise RuntimeError("lookup worker failed")
    report = dict(model=MODEL, revision=REV, torch=torch.__version__,
                  transformers=transformers.__version__, device="mps", dtype="float16",
                  base_ids=base, corrected_ids=expected, continuation=tokenizer.decode(expected))
    if samples:
        report["round_seconds"] = samples
        report["median_seconds"] = {arm: median(r[arm] for r in samples) for arm in pair}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
