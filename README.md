# PR #4386 FP8 query underflow check

On an 80-CU MI308X (gfx942), the reported input produced E4M3FNUZ byte `0x00` in the AITER reference, fused eager launch and fused CUDA graph replay. All three paths matched the CPU FNUZ oracle across 37 probes. Each path produced zero `0x80` bytes in every 1,280-element Indexer latent, and all 8,192 elements of each projected query were finite.

| Q entries with unit norm weights and the remaining entries set to 1 | Expected and observed FP8 bytes |
|---|---|
| `-2^-24` at lane 0 | `00` |
| `[-2^-25, -2^-19, -2^-18, +2^-19, +2^-18, 0]` | `00 00 81 00 01 00` |
| Both signs of `2^k` for `k=-30 ... -16` | All 30 bytes matched the CPU oracle |

The three cases ran at positions 127, 128 and 259 in slots 0, 1 and 1. Both fused modes matched the reference bit for bit on the full FP8 latent, FP32 scale, rotated BF16 query and BF16 KV ring. The reference uses AITER dual RMSNorm with per-token FP8 quantization, the preshuffled GEMM and the ATOM RoPE/window update. The CPU oracle converts the exact scaled ratio `240 * q` to E4M3FNUZ.

The repository graph replay test also passed at `948bde8`. The selected GPU reported `Enabled / VECTOR,F8` before launch and throughout all 18 samples. The sample records show zero foreign GPU contexts. [Results and source hashes](results.json) · [PTL receipts](ptl.json)

## Reproduction

The test used ATOM `948bde8768227e6802b59037b3c3525bc7864b4a`, AITER `e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0`, ROCm 7.2.4, PyTorch 2.10.0 and FlyDSL 0.5.5. Run from the pinned ATOM checkout with its Python environment and one MI308X visible.

```sh
PYTHONPATH="$PWD" python3 -B /path/to/repro.py
PYTHONPATH="$PWD" python3 -B -m pytest -q tests/gpu/models/deepseek_v41/test_decode_query_window.py
```
