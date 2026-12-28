"""Verify the training data on the VM.

Run from the repo root. This does not upload files or provision anything.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile

PILOT_BYTES = 64 * 2**20
NODE_BYTES = 128 * 2**20
NODE_SHA256 = "c724c02f3817f2a3ed0c1fabc2535ddce345b3ff0085eb078a8484ee00317e4a"
# Four nodes read twice as many sequences per step as two: the first 2**26 tokens of the same shard, so the
# 128 MiB corpus is its first half and a run that fits in the smaller one reads the same sequences from either.
WIDE_BYTES = 256 * 2**20
WIDE_SHA256 = "286184e46a2ea6bf1f964584d8585124348ee2f0e88df954b841ce497f21199f"
NODE_CORPORA = {NODE_BYTES: NODE_SHA256, WIDE_BYTES: WIDE_SHA256}
NCCL_SOURCE = Path("outputs/nccl-tests-2.22.0.tar.gz")
NCCL_SHA256 = "98a5e51a3b02f570afc5ac9e391befa641766d96dde55182faef63a7acbe2164"
# First 2**24 uint32 tokens of 00000.bin from manifest_2files.json.
PILOT_SHA256 = "f1e49c50fddedbe945cf68a7de456e9814fbd887762edfe6b8958230a3df2c73"
REFERENCE = Path(__file__).with_name("manifest_2files.json")
SHARDS = Path("data/shards")


def verify_prefix(data: bytes) -> None:
    if len(data) != PILOT_BYTES or hashlib.sha256(data).hexdigest() != PILOT_SHA256:
        raise ValueError("Pilot data differs from the reference token prefix")


def verify_shards(folder: Path = SHARDS) -> int:
    files = sorted(folder.glob("*.bin"))
    if files == [folder / "node.bin"]:
        size = files[0].stat().st_size
        if hashlib.sha256(files[0].read_bytes()).hexdigest() != NODE_CORPORA.get(size):
            raise ValueError("Invalid Stage 2 data prefix")
        return size // 4
    if files == [folder / "pilot.bin"]:
        verify_prefix(files[0].read_bytes())
        return PILOT_BYTES // 4
    expected = json.loads(REFERENCE.read_text())
    layout = {s["file"]: 4 * s["tokens"] for s in expected["shards"]}
    if {f.name: f.stat().st_size for f in files} != layout:
        raise ValueError("Expected either the pilot alone or all reference shards with matching sizes")
    if json.loads((folder / "manifest.json").read_text()) != expected:
        raise ValueError("Manifest differs from the reference")
    with files[0].open("rb") as f:
        verify_prefix(f.read(PILOT_BYTES))
    return expected["tokens"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check"])
    parser.parse_args()
    print(verify_shards(), "tokens")
