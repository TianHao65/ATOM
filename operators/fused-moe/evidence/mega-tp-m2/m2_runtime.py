"""Load the pinned candidate alongside the image's original AITER runtime."""

import importlib
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys


def load_candidate(source_tree):
    """Return the M2 entry point while preserving the installed AITER modules."""
    path = Path(source_tree).resolve() / "aiter" / "ops" / "flydsl"
    if not (path / "mega_moe_tp_gfx942.py").is_file():
        raise FileNotFoundError(f"M2 FlyDSL entry point is missing under {path}")

    name = "aiter.ops._mega_moe_m2"
    if name not in sys.modules:
        # Resolve candidate-relative imports from its source tree. Absolute
        # AITER imports continue to use the original runtime and native modules.
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(path)]
        sys.modules[name] = module_from_spec(spec)
    elif sys.modules[name].__path__ != [str(path)]:
        raise RuntimeError(f"M2 already loaded from {sys.modules[name].__path__}")
    # The candidate's package initializer imports gfx942 helpers that refer
    # to these new modules by absolute name. Supply them on older AITER images.
    for dependency in ("aot_cache", "aot_launch"):
        installed_name = f"aiter.ops.flydsl.{dependency}"
        if importlib.util.find_spec(installed_name) is None:
            sys.modules[installed_name] = importlib.import_module(
                f"{name}.{dependency}"
            )
    return importlib.import_module(f"{name}.mega_moe_tp_gfx942")
