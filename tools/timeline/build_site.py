"""Write site/data/algorithms.json from the entries, the records and the link checks.

    PYTHONPATH=. python tools/timeline/build_site.py

The version and the names come from the nupyml that Python imports.

An entry is verified when a record of a public bibliography has the same title,
the same author and the same year (one year of difference is allowed, because a
conference and its proceedings can differ). The year of an entry is the year of
the first public version of its source, preprints included.
"""
import difflib
import json
import re

from entries import FAMILIES, HERE, read_entries, read_helpers
from inventory import HOW, problems, public_names
from verify import RECORDS, key, norm, same_person, surname

from nupyml.version import VERSION_STR

PAGE_DATA = HERE.parent.parent / "site" / "data" / "algorithms.json"

ORDER = ["read", "reference", "acl", "crossref", "datacite", "repec", "page", "zbmath", "semanticscholar", "openalex", "arxiv", "openlibrary",
         "wikipedia"]
CHECKED_WITH = {"read": "the text of the source", "reference": "a text that cites the source",
                "acl": "ACL Anthology", "crossref": "Crossref", "datacite": "DataCite", "repec": "RePEc",
                "page": "the publisher's page", "zbmath": "zbMATH Open", "semanticscholar": "Semantic Scholar",
                "openalex": "OpenAlex", "arxiv": "arXiv", "openlibrary": "Open Library",
                "wikipedia": "the reference list of the Wikipedia article"}


def links_of(claim, records):
    """Return the links of a source: DOI, arXiv, ACL Anthology and other pages."""
    links = {}
    ids = claim["ids"]
    if ids.get("arxiv"):
        links["arxiv"] = "https://arxiv.org/abs/" + ids["arxiv"]
    if ids.get("acl"):
        links["acl"] = f"https://aclanthology.org/{ids['acl']}/"
    if ids.get("url"):
        links["other"] = ids["url"]
    for record in records:
        doi = record.get("doi", "")
        if doi and "arxiv" not in doi.lower():
            links.setdefault("doi", "https://doi.org/" + doi)
        page = record.get("url", "")
        if "arxiv.org/abs/" in page:
            links.setdefault("arxiv", re.sub(r"^http:", "https:", re.sub(r"v\d+$", "", page)))
        elif page and "doi.org" not in page and record["via"] != "wikipedia":
            links.setdefault("other", page)
    if "doi" in links and "other" in links and not ids.get("url"):
        del links["other"]
    return links


def import_lines(names, public):
    """Return one import line for each package."""
    packages = {}
    for name in names:
        package, attribute = re.fullmatch(r"from (\S+) import (\S+)", public[name]).groups()
        packages.setdefault(package, []).append(attribute)
    return [f"from {package} import {', '.join(attributes)}" for package, attributes in packages.items()]


def tidy_title(claimed, found):
    """Return the title of the record, or the typed one when only case, spaces or a few letters differ."""
    found = re.sub(r"^[IVXLC]+\.\s*[-—]*\s*(?=\w)", "", found.rstrip(".")).replace("\u2010", "-")
    found = re.sub(r"\.\s+Transl\. from .*", "", found)  # a remark of zbMATH
    a, b = norm(claimed).replace(" ", ""), norm(found).replace(" ", "")
    return claimed if difflib.SequenceMatcher(None, a, b).ratio() >= 0.95 or len(b) < 0.6 * len(a) else found


def written(author):
    """Return "Xiaojin Zhu" for the typed "Zhu, Xiaojin", and a typed surname as it is."""
    return " ".join(reversed(author.split(", ")))


def tidy_authors(claimed, found):
    """Return the names of the record with the typed surnames, which are the correct ones."""
    found = [name for name in found if name != "Individual"]  # Google Patents names a patent without a company so
    if len(found) != len(claimed) or any("¶" in name for name in found):
        return [written(c) for c in claimed]
    names = []
    for typed, name in zip(claimed, found):
        last, comma, first = name.partition(", ")
        name = f"{first} {last}" if comma and not first.startswith("Jr") else name
        name = name.replace("\u2010", "-")
        name = name.title() if name.isupper() and len(name) > 5 else name
        if not same_person(typed, name):  # the two lists have another order
            typed = next((c for c in claimed if same_person(c, name)), name)
        if ", " in typed:
            name = written(typed)
        else:
            words = name.split()
            covered = [k for k in range(1, len(words) + 1) if surname(typed).endswith(norm(" ".join(words[-k:])))]
            name = " ".join([*words[:len(words) - max(covered)], typed]) if covered else name
        names.append(name)
    return names


ARCHIVES = re.compile(r"\((?:\w+ of|University|[\w ]+ University|University [\w ]+)[\w ]*\)$|^(zbMATH Open|HAL|Lirias|E-Periodica)$"
                      r"|eBooks$")


def tidy_venue(name):
    if ARCHIVES.search(name):  # OpenAlex gives the archive that holds a copy, not the journal
        return ""
    if name == "neural information processing systems":
        return "Advances in Neural Information Processing Systems"
    return re.sub(r"\s*\((?:IEEE )?Cat\. No\.[^)]*\)", "", name).replace("Procedings", "Proceedings")


def tidy_pages(pages):
    """Return a page or a range of pages, and nothing for a page count such as "XIV, 552 p."."""
    pages = re.sub(r"\s*vol\.\s*\d+$", "", pages, flags=re.I)
    page = r"(?:[IVXLC]+-)?[A-Za-z]?\d[\d.]*"
    return pages if re.fullmatch(rf"{page}(?:\s*[-–]\s*{page})?", pages) else ""


LATE_OR_LOOSE = ("semanticscholar", "openalex", "openlibrary")  # their years are often a year off


def citation(claim, records):
    agreeing = [r for r in records if abs(r["year"] - claim["year"]) <= 1]
    preprints = [r for r in records if r["via"] == "arxiv" and r["year"] <= claim["year"]]
    exact = norm(claim["title"]).replace(" ", "")
    agreeing.sort(key=lambda r: (ORDER.index(r["via"]), norm(r["title"]).replace(" ", "") != exact,
                                 abs(r["year"] - claim["year"])))
    kept = agreeing + [p for p in preprints if p not in agreeing]
    best = next((r for r in agreeing if r["via"] != "wikipedia"), None) or (preprints or [None])[0]
    in_acl = any(r["via"] == "acl" for r in kept)  # Crossref has a wrong year for some papers of the Anthology
    dated = [r for r in kept if r["via"] not in LATE_OR_LOOSE and not (in_acl and r["via"] == "crossref")]
    cited = {
        "year": min([claim["year"], *(r.get("online", r["year"]) for r in dated)]),
        "authors": tidy_authors(claim["authors"], best["authors"]) if best
        else [written(c) for c in claim["authors"]],
        "title": tidy_title(claim["title"], best["title"]) if best else claim["title"],
        "venue": "", "volume": "", "issue": "", "pages": "", "publisher": "",
        "published": best["year"] if best and best["via"] not in LATE_OR_LOOSE else claim["year"],
        "type": best["type"] if best else "",
        "links": links_of(claim, kept or records),
        "verified": bool(kept),
        "checked_with": list(dict.fromkeys(CHECKED_WITH[r["via"]] for r in kept)),
    }
    if best:
        for field in ("venue", "volume", "issue", "pages", "publisher"):
            cited[field] = best.get(field) or ""
        if best["via"] == "arxiv" and best.get("journal_ref"):
            cited["venue"] = "arXiv; " + best["journal_ref"]
        cited["venue"] = tidy_venue(cited["venue"])
        cited["pages"] = tidy_pages(cited["pages"])
    return {k: v for k, v in cited.items() if v != ""}


def build():
    """Return the data of the page. Raise ``SystemExit`` when an entry is missing or wrong."""
    public, entries, helpers = public_names(), read_entries(), read_helpers()
    found = problems(public, entries, helpers)
    if found:
        raise SystemExit("\n".join([*found, HOW]))
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    checks = json.loads((HERE / "links.json").read_text(encoding="utf-8"))
    algorithms = []
    for entry in entries:
        cited = citation(entry["source"], records.get(key(entry["source"]), []))
        wiki = entry["wiki"] and "https://en.wikipedia.org/wiki/" + entry["wiki"].replace(" ", "_")
        if wiki:
            cited["links"]["wikipedia"] = checks.get(wiki, {}).get("final", wiki)
        also = [citation(c, records.get(key(c), [])) for c in entry["also"]]
        for source in (cited, *also):
            source["links"] = {k: u for k, u in source["links"].items() if checks.get(u, {}).get("state") != "broken"}
        algorithms.append({
            "id": norm(entry["name"]).replace(" ", "-"), "name": entry["name"], "family": entry["family"],
            "names": entry["names"], "imports": import_lines(entry["names"], public),
            "summary": entry["summary"], "note": entry["note"], "older": entry["source"]["older"], **cited, "also": also,
        })
    algorithms.sort(key=lambda a: (a["year"], a["name"].lower()))
    return {
        "nupyml_version": VERSION_STR, "families": FAMILIES,
        "counts": {"names": len(public), "names_in_entries": sum(len(e["names"]) for e in entries),
                   "names_in_helpers": len(helpers), "algorithms": len(algorithms),
                   "verified": sum(a["verified"] for a in algorithms),
                   "older": sum(a["older"] for a in algorithms)},
        "helpers": helpers, "algorithms": algorithms,
    }


def main():
    data = build()
    PAGE_DATA.parent.mkdir(exist_ok=True)
    PAGE_DATA.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"nupyml {data['nupyml_version']}: {json.dumps(data['counts'])}")
    for a in data["algorithms"]:
        if not a["verified"]:
            print(f"source not confirmed: {a['year']} {a['id']}")


if __name__ == "__main__":
    main()
