"""Rebuild the generated files of the repository with one command.

    PYTHONPATH=. python tools/regenerate.py               # write, and list the files that changed
    PYTHONPATH=. python tools/regenerate.py --check       # change nothing, exit 1 when a file is stale
    PYTHONPATH=. python tools/regenerate.py --aggregates  # also the aggregates

A pull request that adds a name runs it with no option. It writes the API
reference, tests/registry_names.txt, the list of loadable functions and the
timeline data, and joins two lines of tools/timeline/helpers.txt that have the
same reason. It also writes each figure of a measured result file, with its
data, alt text, tables and sentence. It needs the ``test`` extra.

The aggregates count the whole library, so each new class changes them:
the library map (data, picture, alt text and table) and
benchmarks/results/registry_count.json. Only --aggregates writes them, in a
``chore:`` pull request of their own.

A picture is drawn again only when its data file differs from the data that the
picture holds. After a change of the drawing code only, delete the picture.
Without matplotlib the pictures are not drawn, and the command says so.

The command uses no network. It does not run tools/timeline/verify.py (which
writes records.json) or tools/timeline/check_links.py (which writes links.json),
and it does not measure: benchmarks/results/ keeps each timing and ONNX result,
and bench/harness.py writes bench/results.json.
"""
import argparse
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELPERS = "tools/timeline/helpers.txt"
AGGREGATE = "plot_library_map"  # the figure that counts the classes; the others show a measured file


def load_module(path):
    """Import a script by its path. Its folder is on ``sys.path`` while it loads."""
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def plot_scripts(root, aggregates):
    skip = {"plot_style"} if aggregates else {"plot_style", AGGREGATE}
    return sorted(p for p in (root / "docs" / "img").glob("plot_*.py") if p.stem not in skip)


def figure_of(script):
    """Return the data file and the picture of a plot script."""
    stem = script.parent / script.stem.removeprefix("plot_")
    return stem.with_suffix(".json"), stem.with_suffix(".png")


def picture_is_current(script):
    """True when the picture holds the digest of the committed data file."""
    data, picture = figure_of(script)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    return picture.exists() and b"tEXtData\0" + digest.encode() in picture.read_bytes()


def replace_table(text, header, rows):
    """Replace the body of the table that starts with the line ``header``."""
    lines = text.split("\n")
    start = lines.index(header) + 2
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return "\n".join(lines[:start] + rows + lines[end:])


def pages(root, aggregates=True):
    """Return ``{path: text}``: each page with the alt texts and tables that the data gives."""
    texts = {p: p.read_text(encoding="utf-8") for p in [root / "README.md", *sorted((root / "docs").rglob("*.md"))]}
    for script in plot_scripts(root, aggregates):
        module = load_module(script)
        data = module.read_data()
        picture = figure_of(script)[1].name
        alt = f"![{module.alt(data)}](img/{picture})"
        tables = module.tables(data)
        lines = module.lines(data) if hasattr(module, "lines") else {}
        for path, text in texts.items():
            text = re.sub(rf"!\[[^\]\n]*\]\(img/{re.escape(picture)}\)", lambda _: alt, text)
            for header, rows in tables.items():
                if f"](img/{picture})" in text and header in text.split("\n"):
                    text = replace_table(text, header, rows)
            for start, sentence in lines.items():
                if f"](img/{picture})" in text:
                    text = re.sub(rf"{re.escape(start)}.*", lambda _: sentence, text)
            texts[path] = text
        for header in tables:
            if not any(header in text.split("\n") for text in texts.values()):
                raise SystemExit(f"no page has the table {header!r} of {script.name}; take the page of dev")
    return texts


def merged_helpers(text):
    """Join the lines of helpers.txt that have one reason, as a union merge leaves them.

    A line with no second line of its reason and no repeated name stays as it is.
    """
    split_names = load_module(ROOT / "tools" / "timeline" / "entries.py").split_names
    reasons = {}
    for line in text.splitlines():
        if line.strip():
            reason, names = line.split(" | ")
            reasons.setdefault(reason, []).append((line, split_names(names)))
    out = []
    for reason, found in reasons.items():
        names = [n for _, part in found for n in part]
        unique = list(dict.fromkeys(names))
        if len(found) == 1 and len(unique) == len(names):
            out.append(found[0][0])
            continue
        words, package = [], None
        for name in unique:
            head, tail = name.split(".", 1)
            words.append(tail if head == package else name)
            package = head
        out.append(f"{reason} | {' '.join(words)}")
    return "".join(line + "\n" for line in out)


def sources_of(text):
    """Return ``{names of an entry: its "+" lines}`` for the text of an entry file."""
    found, names = {}, None
    for line in text.splitlines():
        if line.startswith("+"):
            found[names].add(line.strip())
        elif line.strip():
            names = line.split(" | ")[0]
            found[names] = set()
    return found


def misplaced_sources(root):
    """List the "+" lines that a side of the merge has and that their entry does not have here.

    A union merge can put such a line under another entry, or keep one line of two equal ones.
    A line that one side removed or changed on purpose is in the merge base, and is not listed.
    """
    def git(*args):
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8")
        return done.stdout.strip() if done.returncode == 0 else None

    sides = ["HEAD", "MERGE_HEAD"] if git("rev-parse", "-q", "--verify", "MERGE_HEAD") else ["HEAD^1", "HEAD^2"]
    if not git("rev-parse", "-q", "--verify", sides[1]):
        return []
    base = git("merge-base", *sides)
    lost = []
    for path in sorted((root / "tools" / "timeline" / "entries").glob("*.txt")):
        here = sources_of(path.read_text(encoding="utf-8"))
        old, *new = [sources_of(git("show", f"{commit}:{path.relative_to(root)}") or "") for commit in (base, *sides)]
        for side, other in (new, new[::-1]):
            for names, lines in side.items():
                removed = old.get(names, set()) - other.get(names, set())
                lost += [f"{path.name}: {names}: {line}" for line in sorted(lines - here.get(names, lines) - removed)]
    return list(dict.fromkeys(lost))


def run(root, *command, **env):
    """Run one Python script of ``root``. Print its output only when it fails."""
    env = {**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1", **env}
    done = subprocess.run([sys.executable, *map(str, command)], cwd=root, env=env,
                          capture_output=True, text=True)
    if done.returncode:
        print(f"FAILED: {Path(command[0]).relative_to(root)}\n{done.stdout}{done.stderr}", file=sys.stderr)
    return done.returncode == 0


def build_figures(root, aggregates):
    """Write the figures with their data, and the parts of the pages that come from the data."""
    ok = []
    drawing = importlib.util.find_spec("matplotlib") is not None
    for script in plot_scripts(root, aggregates):
        written = run(root, script, DOCS_FIGURES_DATA_ONLY="1")
        if written and not picture_is_current(script):
            if drawing:
                written = run(root, script, DOCS_FIGURES_DATA_ONLY="")
            else:
                name = figure_of(script)[1].relative_to(root)
                print(f"skipped: {name} is stale and was not drawn, because matplotlib is not installed")
        ok.append(written)
    if all(ok):  # the pages come from the data files above
        for path, text in pages(root, aggregates).items():
            path.write_text(text, encoding="utf-8")
    return all(ok)


def build(root, aggregates):
    """Write the generated files under ``root``. Return False when a generator failed."""
    ok = []
    api = root / "docs" / "api"
    with tempfile.TemporaryDirectory() as tmp:
        if run(root, api / "generate.py", "--out", tmp):
            for old in [*api.glob("*.md"), api / "surface.json"]:
                if not (Path(tmp) / old.name).exists():
                    old.unlink()
            for new in Path(tmp).iterdir():
                shutil.copyfile(new, api / new.name)
        else:
            ok.append(False)
    helpers = root / HELPERS
    helpers.write_text(merged_helpers(helpers.read_text(encoding="utf-8")), encoding="utf-8")
    ok.append(run(root, root / "tests" / "registry_cases.py"))
    ok.append(run(root, root / "tests" / "test_persistence.py"))
    ok.append(run(root, root / "tools" / "timeline" / "inventory.py"))
    if ok[-1]:
        ok.append(run(root, root / "tools" / "timeline" / "build_site.py"))
    if aggregates:
        ok.append(run(root, root / "benchmarks" / "registry_count.py"))
    if all(ok):  # the figures come from the files above
        ok.append(build_figures(root, aggregates))
    return all(ok)


def snapshot(root):
    """Return the content of each file that the command can write and git holds."""
    files = [root / "README.md", root / HELPERS, root / "tests" / "loadable_functions.json",
             root / "tests" / "registry_names.txt",
             *(root / "docs").rglob("*"), *(root / "benchmarks" / "results").rglob("*")]
    return {str(p.relative_to(root)): p.read_bytes() for p in files
            if p.is_file() and "__pycache__" not in p.parts}


def copy_tree(to):
    """Copy the parts of the repository that the generators read or write."""
    skip = shutil.ignore_patterns("__pycache__")
    for name in ("nupyml", "docs", "benchmarks", "tests", "tools", "site"):
        shutil.copytree(ROOT / name, to / name, ignore=skip)
    (to / "bench").mkdir()
    for name in ("README.md", "bench/results.json"):
        shutil.copyfile(ROOT / name, to / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="change nothing; exit 1 when a file is stale")
    parser.add_argument("--aggregates", action="store_true",
                        help="also the library map and registry_count.json")
    args = parser.parse_args()
    if not args.aggregates:
        print("aggregates (the library map and registry_count.json) not touched; --aggregates writes them")
    before = snapshot(ROOT)
    conflicted = [name for name, content in before.items()
                  if name.endswith((".md", ".txt")) and re.search(rb"^<{7} ", content, re.M)]
    if conflicted:
        print("resolve these conflicts first (take the side of dev for a generated part):", *conflicted, sep="\n  ")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        root = ROOT
        if args.check:
            root = Path(tmp)
            copy_tree(root)
        ok = build(root, args.aggregates)
        after = snapshot(root)
    changed = sorted(n for n in before.keys() | after.keys() if before.get(n) != after.get(n))
    lost = misplaced_sources(ROOT)
    if lost:
        print("the merge moved or removed these sources; put each one under its entry:", *lost, sep="\n  ")
        ok = False
    title = "stale" if args.check else "changed"
    print(f"{len(after)} files checked, {len(changed)} {title}", *changed, sep="\n  ")
    return 1 if not ok or (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
