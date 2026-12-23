"""Docs checks: generated API pages, figure data, page examples and links.

Standard library, numpy and matplotlib only.
"""
import contextlib
import hashlib
import io
import os
import re
import shutil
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


def test_the_figures_and_page_parts_follow_the_measured_files():
    command = regenerate()
    for script in command.plot_scripts(ROOT, aggregates=False):
        module = load_plot_module(script)
        assert module.build() == module.read_data(), f"{script.stem}: run PYTHONPATH=. python tools/regenerate.py"
        assert command.picture_is_current(script), f"{script.stem}: run PYTHONPATH=. python tools/regenerate.py"
    stale = [page.name for page, text in command.pages(ROOT, aggregates=False).items()
             if text != page.read_text(encoding="utf-8")]
    assert not stale, f"{stale}: run PYTHONPATH=. python tools/regenerate.py"


@pytest.mark.skipif(not os.environ.get("NUPYML_CHECK_AGGREGATES"),
                    reason="the aggregates are refreshed after a group of merges; set NUPYML_CHECK_AGGREGATES=1")
def test_the_aggregates_are_current():
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "regenerate.py"), "--check", "--aggregates"],
                          cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("script", plot_scripts(), ids=lambda p: p.stem)
def test_each_plot_script_builds_its_data(script):
    """The build of the library map also asks that each subpackage has an area."""
    assert load_plot_module(script).build()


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


def regenerate():
    """tools/regenerate.py, the command that writes the generated files."""
    script = ROOT / "tools" / "regenerate.py"
    if not script.exists():
        pytest.skip("the source distribution has no tools/")
    return load_plot_module(script)


def test_a_picture_of_other_data_is_not_current(tmp_path):
    script = tmp_path / "plot_x.py"
    (tmp_path / "x.json").write_text("1\n")
    digest = hashlib.sha256(b"1\n").hexdigest().encode()
    (tmp_path / "x.png").write_bytes(b"\x89PNG tEXtData\0" + digest)
    assert regenerate().picture_is_current(script)
    (tmp_path / "x.json").write_text("2\n")
    assert not regenerate().picture_is_current(script)


def test_a_table_gets_the_rows_of_the_data_and_loses_the_others():
    page = "text\n\n| A |\n| :-- |\n| old |\n| gone |\n\nmore\n"
    assert regenerate().replace_table(page, "| A |", ["| new |"]) == "text\n\n| A |\n| :-- |\n| new |\n\nmore\n"


def test_a_page_without_the_picture_keeps_its_own_table_and_sentence(tmp_path):
    shutil.copytree(DOCS, tmp_path / "docs", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / "README.md", tmp_path / "README.md")
    page = tmp_path / "docs" / "02-estimators.md"
    text = page.read_text(encoding="utf-8") + (
        "\n| Class | Reason |\n| :--- | :--- |\n| `A` | b |\n\n`nupyml.nn` has layers and losses. Read them.\n")
    page.write_text(text, encoding="utf-8")
    assert regenerate().pages(tmp_path)[page] == text


def test_a_table_that_no_page_holds_stops_the_command(tmp_path):
    shutil.copytree(DOCS, tmp_path / "docs", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / "README.md", tmp_path / "README.md")
    page = tmp_path / "docs" / "04-library-map.md"
    page.write_text(page.read_text(encoding="utf-8").replace("| Area | Subpackages |", "| Area | Old |"), encoding="utf-8")
    with pytest.raises(SystemExit, match="no page has the table"):
        regenerate().pages(tmp_path)


def test_a_plus_line_that_a_merge_moves_or_drops_is_reported(tmp_path):
    entries = tmp_path / "tools" / "timeline" / "entries"
    entries.mkdir(parents=True)
    file = entries / "text.txt"

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    def commit(text):
        file.write_text(text, encoding="utf-8")
        git("add", "-A")
        git("commit", "-qm", "x")

    git("init", "-q", "-b", "a")
    commit("a | x\n")
    git("checkout", "-qb", "b")
    commit("a | x\nb | y\n")
    git("checkout", "-q", "a")
    commit("a | x\n+ 1990 | S\n")
    git("merge", "-q", "--no-commit", "-s", "ours", "b")
    file.write_text("a | x\n+ 1990 | S\nb | y\n", encoding="utf-8")
    assert regenerate().misplaced_sources(tmp_path) == []
    file.write_text("a | x\nb | y\n+ 1990 | S\n", encoding="utf-8")
    assert regenerate().misplaced_sources(tmp_path) == ["text.txt: a: + 1990 | S"]


def test_a_plus_line_that_one_side_removes_is_not_reported(tmp_path):
    file = tmp_path / "tools" / "timeline" / "entries" / "text.txt"
    file.parent.mkdir(parents=True)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q", "-b", "a")
    file.write_text("a | x\n+ 1990 | S\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "base")
    git("checkout", "-qb", "b")
    file.write_text("a | x\n", encoding="utf-8")
    git("commit", "-qam", "remove")
    git("checkout", "-q", "a")
    git("commit", "-q", "--allow-empty", "-m", "other")
    git("merge", "-q", "--no-ff", "-m", "m", "b")
    assert regenerate().misplaced_sources(tmp_path) == []


def test_the_helper_lines_of_one_reason_are_joined():
    command = regenerate()
    union = "tools | base.A B\nother | nn.C\ntools | base.A D utils.e\n"
    assert command.merged_helpers(union) == "tools | base.A B D utils.e\nother | nn.C\n"
    committed = (ROOT / command.HELPERS).read_text(encoding="utf-8")
    assert command.merged_helpers(committed) == committed, "run PYTHONPATH=. python tools/regenerate.py"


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
