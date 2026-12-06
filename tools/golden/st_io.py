"""Minimal safetensors reader/writer and BF16 conversion (numpy only)."""

import json
import struct
from pathlib import Path

import numpy as np


def bf16_to_f64(raw: np.ndarray) -> np.ndarray:
    """uint16 bfloat16 -> float64 (exact)."""
    return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> uint16 bfloat16, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    data = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    header.pop("__metadata__", None)
    base = 8 + n
    out = {}
    for name, meta in header.items():
        a, b = meta["data_offsets"]
        raw = data[base + a : base + b]
        shape = meta["shape"]
        if meta["dtype"] == "BF16":
            arr = bf16_to_f64(np.frombuffer(raw, dtype="<u2")).reshape(shape)
        elif meta["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float64).reshape(shape)
        elif meta["dtype"] == "I64":
            arr = np.frombuffer(raw, dtype="<i8").reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {meta['dtype']} for {name}")
        out[name] = arr
    return out


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """tensors: name -> (dtype, array). BF16 arrays are given as uint16."""
    header = {}
    blobs = []
    off = 0
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    header["__metadata__"] = {"format": "pt"}
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)
