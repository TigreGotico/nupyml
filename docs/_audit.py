"""Audit: public surface vs documented surface for nupyml.

Run with ``python docs/_audit.py``. Writes a markdown summary to
``docs/_coverage.md`` and prints it to stdout. Used by ``TODO.md`` to decide
what's missing.

The audit does a *name-level* match: for each public name exported by a
subpackage's ``__init__`` (or a class/function defined in the submodule if no
``__all__``), it greps every docs/*.md for a word-boundary occurrence of the
name. That is conservative: a name mentioned only in code that doesn't get a
prose explanation still counts as documented here, so the real "what does a
reader understand" coverage is somewhat less than this audit claims. Honest
gap numbers are >= the audit's gap numbers.
"""
import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
NUPYML = ROOT / "nupyml"
DOCS = ROOT / "docs"


def public_names(init_path):
    tree = ast.parse(init_path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        for e in node.value.elts:
                            if isinstance(e, ast.Constant):
                                names.add(e.value)
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            names.add(node.name)
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            names.add(node.name)
    return names


def main():
    docs_text = "\n".join(f.read_text() for f in DOCS.glob("*.md"))
    rows = []
    for sub in sorted(NUPYML.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        init = sub / "__init__.py"
        if not init.exists():
            continue
        names = public_names(init)
        if not names:
            continue
        documented = {n for n in names if re.search(r"\b" + re.escape(n) + r"\b", docs_text)}
        rows.append((sub.name, sorted(names), sorted(documented)))

    rows.sort(key=lambda r: r[0])
    out = ["# Docs coverage audit", "",
           "Public surface vs name-level mentions in docs/*.md.", "",
           f"{'subpkg':<25}{'pub':>6}{'doc':>6}{'pct':>8}",
           "-" * 50]
    total_pub = total_doc = 0
    for name, pub, doc in rows:
        total_pub += len(pub)
        total_doc += len(doc)
        pct = 100 * len(doc) / len(pub) if pub else 0
        out.append(f"{name:<25}{len(pub):>6}{len(doc):>6}{pct:>7.0f}%")
    out.append("-" * 50)
    out.append(f"{'TOTAL':<25}{total_pub:>6}{total_doc:>6}"
               f"{100 * total_doc / max(total_pub, 1):.0f}%")
    out.append("")
    out.append("## Subpackages with <50% coverage")
    for name, pub, doc in rows:
        if pub and len(doc) / len(pub) < 0.5:
            gap = sorted(set(pub) - set(doc))
            out.append(f"- **{name}**: {len(gap)} missing — {gap[:8]}"
                       f"{'...' if len(gap) > 8 else ''}")

    report = "\n".join(out) + "\n"
    (DOCS / "_coverage.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()