"""Read the pinned FP4PTPC tensors without materializing whole shards."""

import json
import struct

import torch


TP_SIZE = 4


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


class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.headers = {}

    def tensor(self, key):
        shard = self.path / self.index[key]
        with shard.open("rb") as stream:
            if shard not in self.headers:
                header_size = struct.unpack("<Q", stream.read(8))[0]
                self.headers[shard] = (
                    8 + header_size,
                    json.loads(stream.read(header_size)),
                )
            header_offset, header = self.headers[shard]
            info = header[key]
            start, end = info["data_offsets"]
            stream.seek(header_offset + start)
            data = bytearray(stream.read(end - start))
        if len(data) != end - start:
            raise ValueError(f"Truncated checkpoint tensor: {key}")
        dtype = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F8_E4M3": torch.float8_e4m3fn,
        }[info["dtype"]]
        return torch.frombuffer(data, dtype=dtype).reshape(info["shape"]).cuda()
