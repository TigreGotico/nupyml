"""Docs checks: generated API pages, figure data, page examples and links.

Standard library, numpy and matplotlib only.
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FENCE = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)|!\[[^\]]*\]\(([^)\s]+)\)")


def example_pages():
    pages = [ROOT / "README.md", DOCS / "index.md"]
    pages += sorted(DOCS.glob("[0-9]*.md")) + sorted((DOCS / "tutorials").glob("*.md"))
    return pages


def plot_scripts():
    return sorted(p for p in (DOCS / "img").glob("plot_*.py") if p.stem != "plot_style")


def markdown_files():
    return [ROOT / "README.md"] + sorted(DOCS.rglob("*.md"))


def split_block(block):
    """Return (code, expected output lines). Expected lines are the trailing `# ` comments."""
    lines = block.rstrip("\n").split("\n")
    n = len(lines)
    while n and (lines[n - 1].startswith("# ") or lines[n - 1] == "#"):
        n -= 1
    expected = [ln[2:] if ln.startswith("# ") else "" for ln in lines[n:]]
    return "\n".join(lines[:n]) + "\n", expected


def run_page(path):
    """Run the python blocks of a page in one namespace; return (block index, expected, got) rows."""
    namespace = {"__name__": "__docs__"}
    rows = []
    for index, block in enumerate(FENCE.findall(path.read_text(encoding="utf-8"))):
        code, expected = split_block(block)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, f"{path.name}[{index}]", "exec"), namespace)
        got = [ln.rstrip() for ln in out.getvalue().rstrip("\n").split("\n")] if out.getvalue() else []
        rows.append((index, [e.rstrip() for e in expected], got))
    return rows


def test_api_pages_match_generator():
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        subprocess.run([sys.executable, str(DOCS / "api" / "generate.py"), "--out", tmp],
                       check=True, cwd=ROOT, env=env, capture_output=True)
        fresh = {p.name: p.read_text(encoding="utf-8") for p in Path(tmp).iterdir()}
    committed = {p.name: p.read_text(encoding="utf-8")
                 for p in (DOCS / "api").iterdir() if p.suffix in (".md", ".json")}
    assert sorted(fresh) == sorted(committed)
    stale = [name for name in fresh if fresh[name] != committed[name]]
    assert not stale, f"stale API pages: {stale[:5]}"


@pytest.mark.parametrize("script", plot_scripts(), ids=lambda p: p.stem)
def test_figure_data_matches_committed_json(script):
    stem = DOCS / "img" / script.stem.removeprefix("plot_")
    target = stem.with_suffix(".json")
    committed = json.loads(target.read_text(encoding="utf-8"))
    original = target.read_bytes()
    try:
        env = {**os.environ, "DOCS_FIGURES_DATA_ONLY": "1", "PYTHONPATH": str(ROOT)}
        subprocess.run([sys.executable, str(script)], check=True, cwd=ROOT, env=env, capture_output=True)
        fresh = json.loads(target.read_text(encoding="utf-8"))
    finally:
        target.write_bytes(original)
    assert fresh == committed


@pytest.mark.parametrize("page", example_pages(), ids=lambda p: str(p.relative_to(ROOT)))
def test_page_examples_print_their_comments(page, monkeypatch):
    if page.name == "14-export-torch-loom.md":
        pytest.importorskip("torch")  # an optional extra, not in [test]
    monkeypatch.chdir(ROOT)
    for index, expected, got in run_page(page):
        if expected:
            assert got == expected, f"{page.name} block {index}"


@pytest.mark.parametrize("page", markdown_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(page):
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    for match in LINK.finditer(text):
        target = match.group(1) or match.group(2)
        if re.match(r"[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            continue
        file_part, _, anchor = target.partition("#")
        resolved = (page.parent / file_part).resolve()
        assert resolved.exists(), f"{page.name}: broken link {target}"
        if anchor and resolved.suffix == ".md":
            assert anchor in anchors(resolved), f"{page.name}: missing anchor {target}"


@pytest.mark.parametrize("index, before_first, home", [
    (DOCS / "index.md", [], "index.md"),
    (DOCS / "tutorials" / "index.md", ["index.md"], "../index.md"),
], ids=["pages", "tutorials"])
def test_footers_follow_the_order_of_the_index(index, before_first, home):
    names = re.findall(r"^\| \[[^\]]*\]\(([^)/\s]+\.md)\)", index.read_text(encoding="utf-8"), flags=re.M)
    assert sorted(names) == sorted(p.name for p in index.parent.glob("*.md") if p.name != "index.md")
    for i, name in enumerate(names):
        footer = (index.parent / name).read_text(encoding="utf-8").rstrip().splitlines()[-1]
        targets = [match.group(1) for match in LINK.finditer(footer)]
        assert targets == (names[i - 1:i] or before_first) + [home] + names[i + 1:i + 2], name


def anchors(path):
    found = set()
    body = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    for heading in re.findall(r"^#{1,6}\s+(.*?)\s*$", body, re.M):
        slug = re.sub(r"[^\w\s-]", "", heading.lower().replace("`", "")).strip().replace(" ", "-")
        found.add(slug)
    return found


def load_plot_module(script):
    import importlib.util

    sys.path.insert(0, str(script.parent))
    try:
        spec = importlib.util.spec_from_file_location(script.stem, script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


@pytest.mark.parametrize("script", plot_scripts(), ids=lambda p: p.stem)
def test_figure_alt_text_and_tables_follow_the_data(script):
    module = load_plot_module(script)
    data = json.loads(script.with_name(script.stem.removeprefix("plot_") + ".json").read_text(encoding="utf-8"))
    text = "\n".join(p.read_text(encoding="utf-8") for p in markdown_files())
    png = script.stem.removeprefix("plot_") + ".png"
    assert f"![{module.alt(data)}](img/{png})" in text
    if hasattr(module, "rows"):
        missing = [row for row in module.rows(data) if row not in text]
        assert not missing, missing[:3]
