"""Float32 difference between onnxruntime and nupyml for each exported nn class.

Reads benchmarks/results/onnx_support.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from plot_style import save  # noqa: E402

LIMIT = 1e-4  # the float32 limit of tests/test_export_onnx.py


def build():
    classes = json.loads((ROOT / "benchmarks" / "results" / "onnx_support.json")
                         .read_text(encoding="utf-8"))["classes"]
    exported = [{"class": name, "float32": entry["max_diff_float32"],
                 "float64": entry.get("max_diff_float64")}
                for name, entry in classes.items() if entry["status"] == "exported"]
    exported.sort(key=lambda e: (-e["float32"], e["class"]))
    refused = [{"class": name, "reason": entry["reason"].split(": ", 1)[1]}
               for name, entry in sorted(classes.items())
               if entry["status"] != "exported" and entry["reason"] != "no row in the table"]
    untested = [name for name, entry in classes.items()
                if entry.get("reason") == "no row in the table"]
    return {"limit": LIMIT, "classes": len(classes), "exported": exported, "refused": refused,
            "untested": len(untested),
            "untested_losses": sum(name.endswith("Loss") for name in untested)}


def number(value):
    return "no float64 kernel" if value is None else f"{value:.1e}"


def summary(data):
    return (f"`nupyml.nn` has {data['classes']} public module classes: {len(data['exported'])} "
            f"export, {len(data['refused'])} raise an error, and {data['untested']} have no row "
            f"in the script. Of those {data['untested']}, {data['untested_losses']} are losses, "
            f"which take a target and are not part of a deployed model.")


def read_data():
    return json.loads((ROOT / "docs" / "img" / "onnx_parity.json").read_text(encoding="utf-8"))


def tables(data):
    return {"| Class | Largest difference, float32 | Largest difference, float64 |":
            [f"| `{e['class']}` | {number(e['float32'])} | {number(e['float64'])} |" for e in data["exported"]],
            "| Class | Reason |": [f"| `{r['class']}` | {r['reason']} |" for r in data["refused"]]}


def lines(data):
    """The sentences of a page that the data gives: each replaces its line from its first words."""
    return {"`nupyml.nn` has ": summary(data)}


def rows(data):
    return [summary(data), *(row for body in tables(data).values() for row in body)]


def alt(data):
    worst = data["exported"][0]
    return (f"Largest float32 difference between onnxruntime and nupyml for the "
            f"{len(data['exported'])} exported classes: the largest is {worst['class']} at "
            f"{number(worst['float32'])}, and the test limit is {number(data['limit'])}.")


def draw(fig, theme, data):
    exported = data["exported"]
    ax = fig.subplots()
    ys = range(len(exported))
    ax.hlines(list(ys), 1e-9, [e["float32"] for e in exported], color=theme["grid"], linewidth=1.5)
    ax.plot([e["float32"] for e in exported], list(ys), "o", color=theme["series"][0])
    ax.axvline(data["limit"], color=theme["series"][7], linewidth=1.5)
    ax.text(data["limit"], -1.2, "test limit ", color=theme["series"][7], ha="right", va="center")
    ax.set_xscale("log")
    ax.set_xlim(1e-9, 1e-3)
    ax.set_yticks(list(ys), [e["class"] for e in exported], fontsize=8)
    ax.set_ylim(len(exported) - 0.5, -2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Largest absolute difference of the outputs, float32")


if __name__ == "__main__":
    save("docs/img/onnx_parity", draw, build(), width=7.0, height=8.4)
