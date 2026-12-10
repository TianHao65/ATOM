"""Read the pinned FP4PTPC tensors without materializing whole shards."""

import hashlib
import json
import struct

import torch


LAYER_COUNT = 40
TP_SIZE = 4
GROUPS = 2
INPUT = 4096
OUTPUT = 1024


def load_tp_slice(path, key, rank, rows, cols, tag, dtype):
    with path.open("rb") as shard:
        header_size = struct.unpack("<Q", shard.read(8))[0]
        meta = json.loads(shard.read(header_size))[key]
        if meta["shape"] != [TP_SIZE * rows, cols] or meta["dtype"] != tag:
            raise ValueError(f"Unexpected checkpoint tensor for {key}: {meta}")
        shard.seek(8 + header_size + meta["data_offsets"][0] + rank * rows * cols)
        data = bytearray(shard.read(rows * cols))
    if len(data) != rows * cols:
        raise ValueError(f"Truncated checkpoint tensor: {key}")
    return torch.frombuffer(data, dtype=torch.uint8).view(dtype).reshape(rows, cols)


def load_weights(model, rank):
    from atom.model_ops.blockscale import dequantize_fp8_weight

    config = model / "config.json"
    index = model / "model.safetensors.index.json"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (config, index)}
    index = json.loads(index.read_text())["weight_map"]
    weights = []
    for layer in range(LAYER_COUNT):
        prefix = f"layers.{layer}.attn.wo_a"
        w_key, s_key = f"{prefix}.weight", f"{prefix}.scale"
        w = load_tp_slice(
            model / index[w_key], w_key, rank, GROUPS * OUTPUT, INPUT,
            "F8_E4M3", torch.float8_e4m3fn,
        ).cuda()
        s = load_tp_slice(
            model / index[s_key], s_key, rank, GROUPS * OUTPUT // 32, INPUT // 32,
            "F8_E8M0", torch.float8_e8m0fnu,
        ).cuda()
        weights.append(dequantize_fp8_weight(w, s).view(GROUPS, OUTPUT, INPUT))
    return weights, hashes



class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}

    def tensor(self, key):
        shard = self.path / self.index[key]
        with shard.open("rb") as stream:
            if shard not in self.headers:
                header_size = struct.unpack("<Q", stream.read(8))[0]
                self.headers[shard] = (8 + header_size, json.loads(stream.read(header_size)))
            header_offset, header = self.headers[shard]
            info = header[key]
            start, end = info["data_offsets"]
            stream.seek(header_offset + start)
            data = bytearray(stream.read(end - start))
        if len(data) != end - start:
            raise ValueError(f"Truncated checkpoint tensor: {key}")
        dtype = {
            "BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn,
        }[info["dtype"]]
        return torch.frombuffer(data, dtype=dtype).reshape(info["shape"]).cuda()
