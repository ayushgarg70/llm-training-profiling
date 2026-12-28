"""data_prep/tokenize.py on a tiny local tokenizer and parquet file (no network)."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from data_prep import tokenize
from harness.data import load_shards

VOCAB = {"<|begin_of_text|>": 0, "<|end_of_text|>": 1, "[UNK]": 2, "the": 3, "cat": 4, "sat": 5, "on": 6, "mat": 7}


@pytest.fixture
def inputs(tmp_path):
    tok = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    docs = ["the cat sat", "on the mat", "the dog sat on the mat"]
    pq.write_table(pa.table({"text": docs, "id": ["a", "b", "c"]}), tmp_path / "docs.parquet")
    return tmp_path


def run(inputs, *extra):
    out = inputs / "shards"
    manifest = tokenize.main(["--tokenizer", str(inputs / "tokenizer.json"), "--parquet", str(inputs / "docs.parquet"), "--out", str(out), *extra])
    return out, manifest


def test_stream_is_bos_tokens_eos_per_document(inputs):
    out, manifest = run(inputs, "--shard-tokens", "7")
    expected = [0, 3, 4, 5, 1, 0, 6, 3, 7, 1, 0, 3, 2, 5, 6, 3, 7, 1]  # "dog" is unknown → 2
    assert load_shards(out).tolist() == expected
    assert load_shards(out).dtype == np.uint32
    assert [s["tokens"] for s in manifest["shards"]] == [7, 7, 4]
    assert (manifest["documents"], manifest["tokens"], manifest["vocab_size"]) == (3, 18, 8)
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert len(manifest["tokenizer_json_sha256"]) == 64


def test_refuses_to_add_to_existing_shards(inputs):
    run(inputs)
    with pytest.raises(SystemExit, match="already holds shards"):
        run(inputs)


def test_max_tokens_stops_early_and_missing_special_tokens_fail(inputs):
    _, manifest = run(inputs, "--max-tokens", "1")
    assert manifest["documents"] == 3  # stops at a batch boundary, and all three documents are one batch
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "the": 1}, unk_token="[UNK]"))
    with pytest.raises(ValueError, match="tokenizer has no"):
        tokenize.tokenize([["the"]], tok, tokenize.ShardWriter(inputs / "other", 10))
