"""Tokenize FineWeb-Edu into flat uint32 shards for harness/data.py.

    python -m data_prep.tokenize --tokenizer meta-llama/Llama-3.1-8B --files 3 --out data/shards

Each document becomes BOS + tokens + EOS (TorchTitan's own convention) and documents are concatenated in file order.
The training loader cuts this stream into fixed-length sequences, so sequences cross document boundaries.

--tokenizer is a local `tokenizer.json` or a Hugging Face repo that has one. The Llama repos are gated: log in first with
`hf auth login` (the token is never passed on the command line). The dataset itself is public.
--parquet takes local parquet files instead of downloading (used by the tests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

DATASET = "HuggingFaceFW/fineweb-edu"
SUBSET = "sample/10BT/"
BOS, EOS = "<|begin_of_text|>", "<|end_of_text|>"


class ShardWriter:
    """Appends token IDs and cuts a new `NNNNN.bin` every `shard_tokens` tokens."""

    def __init__(self, out_dir: Path, shard_tokens: int):
        self.out_dir, self.shard_tokens = out_dir, shard_tokens
        self.buffer: list[np.ndarray] = []
        self.buffered = 0
        self.shards: list[dict] = []
        out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, ids: np.ndarray) -> None:
        self.buffer.append(ids)
        self.buffered += len(ids)
        while self.buffered >= self.shard_tokens:
            data = np.concatenate(self.buffer)
            self._write(data[: self.shard_tokens])
            self.buffer, self.buffered = [data[self.shard_tokens :]], len(data) - self.shard_tokens

    def close(self) -> None:
        if self.buffered:
            self._write(np.concatenate(self.buffer))
            self.buffer, self.buffered = [], 0

    def _write(self, data: np.ndarray) -> None:
        name = f"{len(self.shards):05d}.bin"
        data.astype(np.uint32).tofile(self.out_dir / name)
        self.shards.append({"file": name, "tokens": int(len(data))})


def documents(parquet_files: Iterable[Path], batch_docs: int = 2048) -> Iterator[list[str]]:
    for path in parquet_files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_docs, columns=["text"]):
            yield batch.column("text").to_pylist()


def tokenize(batches: Iterable[list[str]], tokenizer: Tokenizer, writer: ShardWriter, max_tokens: int | None = None) -> dict:
    bos, eos = tokenizer.token_to_id(BOS), tokenizer.token_to_id(EOS)
    if bos is None or eos is None:
        raise ValueError(f"tokenizer has no {BOS} / {EOS}")
    docs = tokens = reported = 0
    start = time.time()
    for texts in batches:
        for enc in tokenizer.encode_batch(texts, add_special_tokens=False):
            ids = np.empty(len(enc.ids) + 2, dtype=np.uint32)
            ids[0], ids[1:-1], ids[-1] = bos, enc.ids, eos
            writer.add(ids)
            docs += 1
            tokens += len(ids)
        if tokens - reported >= 25_000_000:
            reported = tokens
            print(f"  {tokens / 1e6:,.0f}M tokens, {docs:,} documents, {tokens / 1e6 / (time.time() - start):.2f}M tokens/s", flush=True)
        if max_tokens is not None and tokens >= max_tokens:
            break
    writer.close()
    return {"documents": docs, "tokens": tokens, "bos_id": bos, "eos_id": eos}


def load_tokenizer(source: str) -> tuple[Tokenizer, str]:
    """Returns the tokenizer and the SHA-256 of its tokenizer.json."""
    path = Path(source)
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(source, "tokenizer.json"))
    return Tokenizer.from_file(str(path)), hashlib.sha256(path.read_bytes()).hexdigest()


def download(n_files: int, raw_dir: Path) -> list[Path]:
    from huggingface_hub import hf_hub_download, list_repo_files

    names = sorted(f for f in list_repo_files(DATASET, repo_type="dataset") if f.startswith(SUBSET) and f.endswith(".parquet"))
    return [Path(hf_hub_download(DATASET, name, repo_type="dataset", local_dir=raw_dir)) for name in names[:n_files]]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/shards"))
    ap.add_argument("--files", type=int, default=3, help="how many of the 14 parquet files to download")
    ap.add_argument("--parquet", type=Path, nargs="*", help="local parquet files; skips the download")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--max-tokens", type=int, default=None, help="stop after about this many tokens")
    args = ap.parse_args(argv)

    if any(args.out.glob("*.bin")):
        raise SystemExit(f"{args.out} already holds shards; pick an empty folder")
    tokenizer, sha = load_tokenizer(args.tokenizer)
    files = args.parquet or download(args.files, args.raw_dir)
    writer = ShardWriter(args.out, args.shard_tokens)
    start = time.time()
    stats = tokenize(documents(files), tokenizer, writer, args.max_tokens)
    manifest = {
        "dataset": DATASET, "subset": SUBSET, "source_files": [f.name for f in files], "tokenizer": args.tokenizer,
        "tokenizer_json_sha256": sha, "vocab_size": tokenizer.get_vocab_size(), **stats, "dtype": "uint32", "shards": writer.shards,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{stats['documents']:,} documents, {stats['tokens']:,} tokens, {len(writer.shards)} shards in {time.time() - start:.0f} s → {args.out}")
    return manifest


if __name__ == "__main__":
    main()
