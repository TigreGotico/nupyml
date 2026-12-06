"""Which ``nupyml.nn`` modules export to ONNX, and how far onnxruntime is from nupyml.

Writes ``benchmarks/results/onnx_support.json``. Run it from the repository root.
"""
import importlib
import inspect
import json
import pkgutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import onnx_models  # noqa: E402
import nupyml.nn as nn  # noqa: E402

RESULT = ROOT / "benchmarks" / "results" / "onnx_support.json"


def public_module_classes():
    found = {}
    for info in pkgutil.iter_modules(nn.__path__):
        module = importlib.import_module(f"nupyml.nn.{info.name}")
        for name, value in vars(module).items():
            if (inspect.isclass(value) and issubclass(value, nn.Module) and not name.startswith("_")
                    and value.__module__.startswith("nupyml.nn")):
                found[name] = value
    return sorted(found)


def measure(row):
    entry = {"status": "exported",
             "max_diff_float32": onnx_models.max_difference(row, np.float32)}
    if row.float64:
        entry["max_diff_float64"] = onnx_models.max_difference(row, np.float64)
    return entry


def attempt(row):
    try:
        return measure(row)
    except Exception as error:
        return {"status": "not exported", "reason": f"{type(error).__name__}: {error}"}


def main():
    rows = {row.name: attempt(row) for row in onnx_models.ROWS}
    refused = {row.name: attempt(row) for row in onnx_models.UNSUPPORTED}
    classes = {}
    for name in public_module_classes():
        classes[name] = (rows.get(name) or refused.get(name)
                         or {"status": "not exported", "reason": "no row in the table"})
    exported = sum(c["status"] == "exported" for c in classes.values())
    RESULT.write_text(json.dumps({"classes": classes, "rows": rows}, indent=1, sort_keys=True))
    print(f"classes in: {len(classes)}, exported: {exported}, "
          f"not exported: {len(classes) - exported}")
    print(f"rows in: {len(rows)}, exported: "
          f"{sum(r['status'] == 'exported' for r in rows.values())}")


if __name__ == "__main__":
    main()
