#!/usr/bin/env python3
"""Stage a measured output-projection arm on an isolated ATOM source tree."""

import argparse
from pathlib import Path
import re
import shutil


ATTENTION = Path("atom/models/deepseek_v41/attention.py")
KERNEL = Path("atom/model_ops/deepseek_v41/woa_m1.py")
ANCHORS = (
    "from atom.model_ops.deepseek_v41.paged_scoring import (",
    "    def _project_out(self, output, rope, positions, *, inverse_rope_fused=False):",
    "            torch.bmm(x.transpose(0, 1), w.transpose(1, 2), out=y.transpose(0, 1))",
    "            inverse_rope_fused=hip_rope is not None,",
)


def substitute_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Combined attention source anchor is absent or ambiguous: {old}")
    return source.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-atom", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.combined_atom.resolve():
        parser.error("Stage the candidate into a separate source tree")
    arm = re.fullmatch(r"triton_n(\d+)_k(\d+)_w(\d+)(\+fused_quant)?", args.arm)
    skinny = args.arm == "aiter.wv_splitk_small"
    if not (arm or skinny):
        parser.error("Use the measured Triton arm name or aiter.wv_splitk_small")

    path = args.combined_atom / ATTENTION
    source = path.read_text()
    imports = "from atom.model_ops.deepseek_v41.woa_m1 import woa_m1\n"
    if skinny:
        imports = "from aiter import wv_splitk_small_fp16_bf16\n"
    if arm and arm[4]:
        imports += "from aiter import dtypes\n"
    source = substitute_once(source, ANCHORS[0], imports + ANCHORS[0])
    source = substitute_once(
        source, ANCHORS[1],
        "    def _project_out(\n"
        "        self, output, rope, positions, *, inverse_rope_fused=False, decode=False\n"
        "    ):",
    )
    source = substitute_once(source, ANCHORS[3], ANCHORS[3] + "\n            decode=step.decode,")
    guard = (
        "            if (\n"
        "                decode\n"
        "                and inverse_rope_fused\n"
        "                and x.shape == (1, 2, 4096)\n"
        "                and w.shape == (2, 1024, 4096)\n"
        "                and w.is_contiguous()\n"
    )
    if arm and arm[4]:
        bn, bk, warps = (int(v) for v in arm.group(1, 2, 3))
        if bk == 4096:
            parser.error("Fused per-token quantization requires a split combine")
        guard += (
            "                and self.wo_b.quant_type.value == QuantType.per_Token.value\n"
            "                and self.wo_b.params_dtype == dtypes.fp8\n"
            "            ):\n"
            "                q = torch.empty((1, 2048), dtype=dtypes.fp8, device=x.device)\n"
            "                s = torch.empty((1, 1), dtype=torch.float32, device=x.device)\n"
            f"                woa_m1(x, w, q, {bn}, {bk}, {warps}, scale=s)\n"
            "                return self.wo_b(\n"
            "                    q.view(*output.shape[:-2], -1),\n"
            "                    x_scale=s.view(*output.shape[:-2], 1),\n"
            "                )\n"
        )
        source = substitute_once(source, "            y = torch.empty(\n", guard + "            y = torch.empty(\n")
    else:
        guard += "            ):\n"
        if skinny:
            guard += (
                "                cu_count = torch.cuda.get_device_properties(x.device).multi_processor_count\n"
                "                for group in range(2):\n"
                "                    wv_splitk_small_fp16_bf16(\n"
                "                        w[group], x[:, group], y[:, group], 1, cu_count\n"
                "                    )\n"
            )
        else:
            bn, bk, warps = (int(v) for v in arm.group(1, 2, 3))
            guard += f"                woa_m1(x, w, y, {bn}, {bk}, {warps})\n"
        source = substitute_once(source, ANCHORS[2], guard + "            else:\n    " + ANCHORS[2])
    compile(source, str(ATTENTION), "exec")
    destination = args.output / ATTENTION
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source)
    if arm:
        kernel = args.output / KERNEL
        kernel.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("dsv41_woa.py"), kernel)


if __name__ == "__main__":
    main()
