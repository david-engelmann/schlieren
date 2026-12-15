"""Unit tests for remote HF Hub Range inspection, OOD probes, and Python CLI."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import patch

import schlieren
from schlieren.cli import main as cli_main


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_inspect_hf_header_mocked_range_requests(tmp_path: Path) -> None:
    header_obj = {
        "__metadata__": {"format": "pt"},
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "BF16",
            "shape": [16, 8],
            "data_offsets": [0, 256],
        },
        "model.layers.0.self_attn.k_proj.weight": {
            "dtype": "BF16",
            "shape": [8, 8],
            "data_offsets": [256, 384],
        },
    }
    header_bytes = json.dumps(header_obj).encode("utf-8")
    prefix = struct.pack("<Q", len(header_bytes))
    cfg_bytes = json.dumps(
        {
            "model_type": "gemma4",
            "num_hidden_layers": 1,
            "hidden_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "attention_k_eq_v": True,
        }
    ).encode("utf-8")

    def fake_urlopen(req: object, timeout: int = 20) -> _FakeResponse:
        url = getattr(req, "full_url", "")
        headers = getattr(req, "headers", {})
        rng = headers.get("Range")
        if url.endswith("config.json"):
            return _FakeResponse(cfg_bytes)
        if rng == "bytes=0-7":
            return _FakeResponse(prefix)
        if rng == f"bytes=8-{8 + len(header_bytes) - 1}":
            return _FakeResponse(header_bytes)
        raise AssertionError(f"Unexpected URL/Range: {url} {rng}")

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = schlieren.inspect_hf_header("org/mock-gemma4")
        assert res["tensor_count"] == 2
        assert res["total_params"] == 192
        assert res["estimated_payload_bytes"] == 384
        assert res["architecture"]["model_family"] == "gemma4"
        assert res["architecture"]["layer_groups"][0]["has_v_proj"] is False

        out_json = tmp_path / "hub.json"
        rc = cli_main(["hub-inspect", "org/mock-gemma4", "--json", str(out_json)])
        assert rc == 0
        assert json.loads(out_json.read_text(encoding="utf-8"))["tensor_count"] == 2


def test_builtin_probes_and_custom_probe_loading(tmp_path: Path) -> None:
    builtin = schlieren.load_anchor_probes()
    assert len(builtin) >= 6
    assert all("clean" in p and "corrupted" in p for p in builtin)

    jsonl_path = tmp_path / "probes.jsonl"
    jsonl_path.write_text('{"clean":"a","corrupted":"b"}\n', encoding="utf-8")
    custom = schlieren.load_anchor_probes(jsonl_path)
    assert custom == [{"clean": "a", "corrupted": "b"}]
