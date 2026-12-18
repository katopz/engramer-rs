"""Use the same Python environment as compare.py."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from engramer import EngramAdapter
from engramer.ssd import SSDMemory, OnlineMemory

with TemporaryDirectory() as root:
    src = Path(root)
    dst = src / "rust"
    original = EngramAdapter.fit([[1,2,3],[5,2,4]], vocab_size=6, min_order=1, max_order=2)
    original.save_pretrained(src)
    original.save_ssd_pretrained(src)
    with OnlineMemory.create(src/"live",vocab_size=6,min_order=1,max_order=2) as live:
        live.update([[1,2,3]])
    run(["cargo", "run", "--features", "disk,tensors", "--example", "exchange",
         "--", str(src), str(dst)], check=True)
    loaded = EngramAdapter.from_pretrained(dst)
    with SSDMemory(dst) as disk:
        for ids in [[1], [2], [5], [1,2], [5,2], [0]]:
            assert original.lookup(ids) == disk.lookup(ids) == loaded.lookup(ids)

    with OnlineMemory(dst/"live") as live, SSDMemory(src/"live") as peer:
        live.update([[5,2,4]])
        assert (live.num_contexts, live.nnz) == (peer.num_contexts, peer.nnz) == (5,6)
        for ids in [[1], [2], [5], [1,2], [5,2], [0]]:
            assert original.lookup(ids) == live.lookup(ids) == peer.lookup(ids)
