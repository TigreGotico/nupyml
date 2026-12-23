"""The timeline page: each public name has an entry with a source, and the page needs no other host."""
import json
import re
import sys
from pathlib import Path

import pytest

from nupyml.registry import public_classes
from nupyml.version import VERSION_STR

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "tools" / "timeline").is_dir():
    pytest.skip("the source distribution has no tools/timeline", allow_module_level=True)
sys.path.insert(0, str(ROOT / "tools" / "timeline"))

import build_site  # noqa: E402
import entries  # noqa: E402
import inventory  # noqa: E402
import verify  # noqa: E402

LINKS = {
    "doi": r"https://doi\.org/10\.\d{4,9}/\S+",
    "arxiv": r"https://arxiv\.org/abs/([a-z-]+(\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})",
    "acl": r"https://aclanthology\.org/[A-Z0-9][A-Za-z0-9.-]+/",
    "wikipedia": r"https://en\.wikipedia\.org/wiki/\S+",
    "other": r"https?://\S+",
}


def test_each_public_name_has_one_place_with_a_source():
    found = inventory.problems(inventory.public_names(), entries.read_entries(), entries.read_helpers())
    if found:
        pytest.fail("\n".join([*found, "", inventory.HOW]), pytrace=False)


def test_each_source_has_a_record():
    """verify.py cannot make a record with "via" "read" or "reference" again, so a merge must keep it."""
    records = json.loads(verify.RECORDS.read_text(encoding="utf-8"))
    lost = [f"{e['where']}: {s['title']}" for e in entries.read_entries() for s in (e["source"], *e["also"])
            if not records.get(verify.key(s))]
    assert not lost, ("no record in tools/timeline/records.json: keep the records of both sides of a merge, "
                      f"then run python tools/timeline/verify.py: {lost}")


def test_the_check_reports_each_kind_of_defect():
    entry = {"where": "text.txt:1", "name": "A", "names": ["text.a", "text.gone"], "also": [],
             "source": {"year": None, "authors": [], "title": "T"}}
    assert inventory.problems({"text.a": "", "text.b": "", "text.c": ""}, [entry], {"text.a": "", "text.c": ""}) == [
        "no timeline entry: text.b",
        "not a public name of nupyml: text.gone",
        "used 2 times: text.a",
        "text.txt:1: a source of 'A' has no year and no authors",
    ]


def test_a_line_that_a_union_merge_leaves_twice_is_reported(tmp_path, monkeypatch):
    (tmp_path / "helpers.txt").write_text("tools | nn.A B\ntools | nn.A\n")
    monkeypatch.setattr(entries, "HERE", tmp_path)
    with pytest.raises(ValueError, match="nn.A is listed twice"):
        entries.read_helpers()
    source = {"year": 2000, "authors": ["X"], "title": "T"}
    later = source | {"year": 2001}
    entry = {"where": "text.txt:1", "name": "A", "names": ["text.a"], "source": source, "also": [later, later]}
    assert inventory.problems({"text.a": ""}, [entry], {}) == ["text.txt:1: the source 'T' is there 2 times"]


def test_a_record_of_another_work_is_refused():
    claim = {"year": 1993, "authors": ["Iglewicz", "Hoaglin"], "title": "How to Detect and Handle Outliers"}
    book = {"title": claim["title"], "year": 1993, "authors": ["Boris Iglewicz", "David C. Hoaglin"], "type": "book"}
    others = [
        book | {"authors": ["Teri Crosby", "Boris Iglewicz", "David C. Hoaglin"]},
        book | {"authors": ["B. I.", "Boris Iglewicz"]},
        book | {"type": "book-review"},
        book | {"type": "erratum"},
        book | {"pages": "S10-S11"},
    ]
    assert verify.matches(claim, [book, *others]) == [book]


def test_the_typed_surname_corrects_the_record():
    names = build_site.tidy_authors(["Potter", "De Jong", "Zhu, Xiaojin"],
                                    ["Mitchell A. Potter", "Kenneth A. Jong", "Xiongjie Zhu"])
    assert names == ["Mitchell A. Potter", "Kenneth A. De Jong", "Xiaojin Zhu"]


def test_page_data():
    data = build_site.build()
    algorithms = data["algorithms"]
    assert data["nupyml_version"] == VERSION_STR
    assert data["counts"]["algorithms"] == len(algorithms) == len({a["id"] for a in algorithms})
    placed = {n for a in algorithms for n in a["names"]} | set(data["helpers"])
    assert {n for n, _ in public_classes()} <= placed
    for a in algorithms:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", a["id"]), a["id"]
        assert a["summary"].endswith("."), a["id"]
        for line in a["imports"]:
            exec(line, {})
        for source in (a, *a["also"]):
            assert source["verified"] == bool(source["checked_with"]), a["id"]
            assert not re.search(r"~|p\.|vol|-$", source.get("pages", ""), re.I), (a["id"], source["pages"])
            for kind, url in source["links"].items():
                assert re.fullmatch(LINKS[kind], url), (a["id"], url)
            arxiv = re.search(r"/(?:[a-z-]+(?:\.[A-Z]{2})?/)?(\d\d)\d\d(?:\.\d{4,5}|\d{3})$",
                              source["links"].get("arxiv", ""))
            if arxiv:
                assert source["year"] <= int(arxiv[1]) + (1900 if int(arxiv[1]) > 90 else 2000), a["id"]


@pytest.mark.parametrize("name", ["index.html", "assets/style.css", "assets/app.js", "assets/theme.js"])
def test_page_loads_nothing_from_another_host_and_uses_relative_paths(name):
    text = (ROOT / "site" / name).read_text(encoding="utf-8")
    assert not re.search(r"""src\s*=\s*["']?(?:https?:)?//|<link[^>]+href=["'](?:https?:)?//|@import"""
                         r"""|(?:url|fetch|import)\s*\(\s*["'`]?(?:https?:)?//|XMLHttpRequest|sendBeacon|innerHTML""", text, re.I)
    if name == "index.html":
        for path in re.findall(r"""(?:src|href)=["']([^"'#]+)["']""", text):
            if not path.startswith("https://") and path != "data/algorithms.json":
                assert not path.startswith("/") and (ROOT / "site" / path).is_file()
