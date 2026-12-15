"""Zero-download remote HuggingFace Hub safetensors header & architecture inspector."""

from __future__ import annotations

import json
import os
import struct
import urllib.error
import urllib.request
from typing import Any

from schlieren import _native


def _dtype_nbytes(dtype: str) -> int:
    return {
        "F64": 8,
        "I64": 8,
        "U64": 8,
        "F32": 4,
        "I32": 4,
        "U32": 4,
        "F16": 2,
        "BF16": 2,
        "I16": 2,
        "U16": 2,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "I8": 1,
        "U8": 1,
        "BOOL": 1,
    }.get(dtype, 0)


def _fetch_bytes(url: str, *, byte_range: str | None = None, token: str | None = None) -> bytes:
    headers = {"User-Agent": "schlieren-hub-inspector/0.3"}
    if byte_range is not None:
        headers["Range"] = byte_range
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def inspect_hf_header(
    repo_id: str,
    *,
    filename: str = "model.safetensors",
    revision: str = "main",
    token: str | None = None,
    base_url: str = "https://huggingface.co",
) -> dict[str, Any]:
    """Read only the safetensors header & config.json from HuggingFace Hub via HTTP Range."""
    tok = token or os.environ.get("HF_TOKEN")
    st_url = f"{base_url.rstrip('/')}/{repo_id}/resolve/{revision}/{filename}"
    prefix = _fetch_bytes(st_url, byte_range="bytes=0-7", token=tok)
    if len(prefix) != 8:
        raise ValueError(f"Expected 8-byte header prefix from {st_url}, got {len(prefix)}")
    (header_len,) = struct.unpack("<Q", prefix)
    if header_len == 0 or header_len > 64 * 1024 * 1024:
        raise ValueError(f"Refusing anomalous safetensors header length: {header_len}")

    header_raw = _fetch_bytes(st_url, byte_range=f"bytes=8-{8 + header_len - 1}", token=tok)
    header: dict[str, Any] = json.loads(header_raw.decode("utf-8"))

    tensors: dict[str, dict[str, Any]] = {}
    total_params = 0
    total_bytes = 0
    for name, info in sorted(header.items()):
        if name == "__metadata__":
            continue
        shape = list(info.get("shape", []))
        dtype = str(info.get("dtype", "UNKNOWN"))
        numel = 1
        for dim in shape:
            numel *= int(dim)
        total_params += numel
        total_bytes += numel * _dtype_nbytes(dtype)
        tensors[name] = {"dtype": dtype, "shape": shape, "numel": numel}

    config_json: dict[str, Any] | None = None
    cfg_url = f"{base_url.rstrip('/')}/{repo_id}/resolve/{revision}/config.json"
    try:
        config_raw = _fetch_bytes(cfg_url, token=tok)
        config_json = json.loads(config_raw.decode("utf-8"))
    except urllib.error.HTTPError:
        config_json = None

    arch = (
        json.loads(_native.detect_architecture_json(json.dumps(config_json)))
        if config_json is not None
        else None
    )
    return {
        "repo_id": repo_id,
        "revision": revision,
        "filename": filename,
        "header_bytes": int(header_len),
        "tensor_count": len(tensors),
        "total_params": total_params,
        "estimated_payload_bytes": total_bytes,
        "architecture": arch,
        "tensors": tensors,
    }
