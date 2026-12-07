"""Write the API reference: one page per top-level module or subpackage of nupyml.

    PYTHONPATH=. python docs/api/generate.py            # write docs/api/
    PYTHONPATH=. python docs/api/generate.py --out DIR  # write into DIR
    PYTHONPATH=. python docs/api/generate.py --check    # exit 1 when docs/api/ is stale

Public names are the entries of `__all__`, or the public names that the module
defines when it has no `__all__`. Only classes and functions are listed.
"""
import argparse
import importlib
import inspect
import json
import pkgutil
import re
import sys
from pathlib import Path

import nupyml

API_DIR = Path(__file__).resolve().parent
SKIP = {"version"}


def public_names(module):
    if hasattr(module, "__all__"):
        names = module.__all__
    else:
        names = [n for n, v in vars(module).items()
                 if not n.startswith("_") and getattr(v, "__module__", None) == module.__name__]
    return sorted(n for n in names
                  if inspect.isclass(getattr(module, n)) or inspect.isfunction(getattr(module, n)))


def signature(obj):
    try:
        text = str(inspect.signature(obj))
    except ValueError:
        return "(...)"
    return re.sub(r" at 0x[0-9a-f]+", "", text)


def first_line(obj):
    if inspect.isclass(obj):
        doc = obj.__dict__.get("__doc__")
        doc = inspect.cleandoc(doc) if doc else None
    else:
        doc = inspect.getdoc(obj)
    return doc.strip().splitlines()[0].strip() if doc and doc.strip() else ""


def cell(text):
    return text.replace("|", "\\|")


def collect():
    surface = {}
    for info in sorted(pkgutil.iter_modules(nupyml.__path__), key=lambda i: i.name):
        if info.name in SKIP:
            continue
        module = importlib.import_module(f"nupyml.{info.name}")
        rows = []
        for name in public_names(module):
            obj = getattr(module, name)
            kind = "class" if inspect.isclass(obj) else "function"
            rows.append({"name": name, "kind": kind,
                         "signature": signature(obj), "summary": first_line(obj)})
        surface[info.name] = {"ispkg": info.ispkg, "rows": rows}
    return surface


def page(name, entry, before, after):
    rows = entry["rows"]
    classes = sum(r["kind"] == "class" for r in rows)
    lines = [
        f"# nupyml.{name}",
        "<!-- agent-hint",
        f"covers: public classes and functions of nupyml.{name}, with signatures",
        f"source: nupyml/{name}" + ("/__init__.py" if entry["ispkg"] else ".py"),
        "generated: docs/api/generate.py",
        "verify: PYTHONPATH=. python docs/api/generate.py --check",
        "see: index.md",
        "-->",
        "",
        f"{classes} classes and {len(rows) - classes} functions. "
        "Read the docstring of each name for its parameters.",
        "",
        "| Name | Kind | Signature | Summary |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        lines.append(f"| `{r['name']}` | {r['kind']} | `{cell(r['signature'])}` | {cell(r['summary'])} |")
    links = ["[Home](../index.md)"]
    if before:
        links.insert(0, f"[← nupyml.{before}]({before}.md)")
    if after:
        links.append(f"[nupyml.{after} →]({after}.md)")
    lines += ["", "---", " · ".join(links), ""]
    return "\n".join(lines)


def index_page(surface):
    lines = [
        "# API reference",
        "<!-- agent-hint",
        "covers: one page for each top-level module and subpackage of nupyml",
        "source: nupyml/",
        "generated: docs/api/generate.py",
        "verify: PYTHONPATH=. python docs/api/generate.py --check",
        "see: ../index.md",
        "-->",
        "",
        "Run `PYTHONPATH=. python docs/api/generate.py` to rebuild these pages "
        "from the installed package.",
        "",
        "| Page | Classes | Functions |",
        "| :--- | ---: | ---: |",
    ]
    for name, entry in surface.items():
        classes = sum(r["kind"] == "class" for r in entry["rows"])
        lines.append(f"| [nupyml.{name}]({name}.md) | {classes} | {len(entry['rows']) - classes} |")
    lines.append("")
    return "\n".join(lines)


def surface_json(surface):
    out = {}
    for name, entry in surface.items():
        rows = entry["rows"]
        classes = [r["name"] for r in rows if r["kind"] == "class"]
        functions = [r["name"] for r in rows if r["kind"] == "function"]
        out[name] = {"classes": len(classes), "functions": len(functions),
                     "class_names": classes, "function_names": functions}
    return json.dumps(out, indent=1, ensure_ascii=False) + "\n"


def render(surface):
    names = [None, *surface, None]
    files = {f"{name}.md": page(name, surface[name], before, after)
             for before, name, after in zip(names, names[1:], names[2:])}
    files["index.md"] = index_page(surface)
    files["surface.json"] = surface_json(surface)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=API_DIR)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    surface = collect()
    files = render(surface)
    if args.check:
        stale = [n for n, text in files.items()
                 if not (API_DIR / n).exists() or (API_DIR / n).read_text(encoding="utf-8") != text]
        extra = sorted(p.name for p in API_DIR.glob("*.md")
                       if p.name not in files)
        print(f"checked {len(files)} files: {len(stale)} stale, {len(extra)} extra")
        return 1 if stale or extra else 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out / name).write_text(text, encoding="utf-8")
    names = sum(len(e["rows"]) for e in surface.values())
    print(f"in: {len(surface)} subpackages, {names} public names; "
          f"out: {len(files) - 1} files ({len(surface) + 1} pages, {names} rows) and surface.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
