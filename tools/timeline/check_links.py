"""Check each link of site/data/algorithms.json and write links.json.

    PYTHONPATH=. python tools/timeline/check_links.py [--all] [--wikipedia]

A DOI is checked at doi.org without following it to the publisher, because
publishers refuse scripts. A Wikipedia page must exist and must not be a
disambiguation page. Other links must answer 200; a refusal of scripts (202, 401,
403, 429) is written as "refused", not as broken. ``--all`` checks again the
links that have a result.
"""
import argparse
import json
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from build_site import PAGE_DATA
from entries import HERE, read_entries
from verify import fetch

RESULT = HERE / "links.json"


def check_doi(url):
    doi = url.removeprefix("https://doi.org/")
    status, text = fetch("https://doi.org/api/handles/" + urllib.parse.quote(doi) + "?type=URL")
    known = status == 200 and json.loads(text)["responseCode"] == 1
    return {"status": status, "state": "ok" if known else "broken" if status == 404 else "unknown"}


def check_page(url):
    status, _ = fetch(url)
    state = "ok" if status == 200 else "refused" if status in (202, 401, 403, 429) else "unknown" if status == 0 else "broken"
    return {"status": status, "state": state}


def check(url):
    return check_doi(url) if url.startswith("https://doi.org/") else check_page(url)


def check_wikipedia(urls):
    """Check up to 50 pages in one request."""
    titles = {urllib.parse.unquote(u.rsplit("/wiki/", 1)[1]).replace("_", " "): u for u in urls}
    query = urllib.parse.urlencode({"action": "query", "prop": "pageprops", "ppprop": "disambiguation",
                                    "redirects": 1, "format": "json", "formatversion": 2,
                                    "titles": "|".join(titles)})
    status, text = fetch(f"https://en.wikipedia.org/w/api.php?{query}")
    if status != 200:
        return {u: {"status": status, "state": "unknown"} for u in urls}
    answer = json.loads(text)["query"]
    moved = {m["from"]: m["to"] for part in ("normalized", "redirects") for m in answer.get(part, [])}
    pages = {p["title"]: p for p in answer["pages"]}
    result = {}
    for title, url in titles.items():
        while title in moved:
            title = moved[title]
        page = pages.get(title, {"missing": True})
        state = "broken" if page.get("missing") else "broken" if "pageprops" in page else "ok"
        result[url] = {"status": 404 if page.get("missing") else 200, "state": state,
                       "final": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")}
        if "pageprops" in page:
            result[url]["reason"] = "disambiguation page"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--wikipedia", action="store_true", help="check only the Wikipedia pages")
    args = parser.parse_args()
    known = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() else {}
    wiki = {"https://en.wikipedia.org/wiki/" + e["wiki"].replace(" ", "_") for e in read_entries() if e["wiki"]}
    urls = set()
    if not args.wikipedia:
        for a in json.loads(PAGE_DATA.read_text(encoding="utf-8"))["algorithms"]:
            for source in (a, *a["also"]):
                urls.update(u for k, u in source["links"].items() if k != "wikipedia")
        known = {u: r for u, r in known.items() if u in urls | wiki or r["state"] == "broken"}
    todo = lambda group: sorted(u for u in group if args.all or known.get(u, {}).get("state") not in ("ok", "refused", "broken"))
    pages = todo(wiki)
    for start in range(0, len(pages), 50):
        known.update(check_wikipedia(pages[start:start + 50]))
    rest = todo(urls)
    with ThreadPoolExecutor(6) as pool:
        for url, result in zip(rest, pool.map(check, rest)):
            known[url] = result
            if result["state"] != "ok":
                print(result, url, flush=True)
    RESULT.write_text(json.dumps(known, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    count = Counter(known[u]["state"] for u in wiki | urls)
    print(f"links: {len(wiki | urls)}, " + ", ".join(f"{k}: {v}" for k, v in sorted(count.items())))
    for url in sorted(wiki | urls):
        if known[url]["state"] == "broken":
            print("broken:", url, known[url].get("reason", known[url]["status"]))


if __name__ == "__main__":
    main()
