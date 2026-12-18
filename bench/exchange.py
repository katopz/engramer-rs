"""Use the same Python environment as compare.py."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from engramer import EngramAdapter
from engramer.ssd import SSDMemory

with TemporaryDirectory() as root:
    src = Path(root)
    dst = src / "rust"
    original = EngramAdapter.fit([[1,2,3],[5,2,4]], vocab_size=6, min_order=1, max_order=2)
    original.save_pretrained(src)
    original.save_ssd_pretrained(src)
    run(["cargo", "run", "--features", "disk,tensors", "--example", "exchange",
         "--", str(src), str(dst)], check=True)
    loaded = EngramAdapter.from_pretrained(dst)
    with SSDMemory(dst) as disk:
        for ids in [[1], [2], [5], [1,2], [5,2], [0]]:
            assert original.lookup(ids) == disk.lookup(ids) == loaded.lookup(ids)
