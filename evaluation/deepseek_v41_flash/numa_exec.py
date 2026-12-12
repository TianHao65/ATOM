"""Apply the tested process NUMA policy, then exec the supplied command."""
import ctypes
import json
import os
from pathlib import Path
import platform
import re
import sys

POLICY, MASK_BITS = 3, 64  # MPOL_INTERLEAVE
SET_MEMPOLICY, GET_MEMPOLICY = 238, 239  # Linux x86_64 syscalls


def interleave_memory():
    if platform.machine() != "x86_64":
        raise RuntimeError("The tested NUMA wrapper requires x86_64")
    allowed = re.search(r"^Mems_allowed_list:\s*(.*)$", Path("/proc/self/status").read_text(), re.M)[1]
    nodes = []
    for part in allowed.split(","):
        bounds = list(map(int, part.split("-")))
        nodes.extend(range(bounds[0], bounds[-1] + 1))
    if not nodes or max(nodes) >= MASK_BITS:
        raise RuntimeError("NUMA nodes do not fit the tested memory-policy mask")
    mask = ctypes.c_ulong(sum(1 << node for node in nodes))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(SET_MEMPOLICY, POLICY, ctypes.byref(mask), MASK_BITS):
        raise OSError(ctypes.get_errno(), "set_mempolicy(MPOL_INTERLEAVE); Docker needs SYS_NICE")
    policy = ctypes.c_int()
    if libc.syscall(GET_MEMPOLICY, ctypes.byref(policy), None, 0, None, 0) or policy.value != POLICY:
        raise RuntimeError("Could not verify the process NUMA memory policy")
    print(json.dumps({"server_memory_policy": "interleave", "nodes": nodes,
                      "host_numa_balancing": Path("/proc/sys/kernel/numa_balancing").read_text().strip()}), flush=True)


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("Usage: numa_exec.py command [args...]")
    interleave_memory()
    if sys.argv[1:] != ["--probe-only"]:
        os.execvp(sys.argv[1], sys.argv[1:])
