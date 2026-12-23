"""Look up each source in public bibliographies and store the matching records.

    python tools/timeline/verify.py [--retry] [--only TEXT]

Known ids go to the arXiv API, Crossref, DataCite, the ACL Anthology and the page of the
source (``citation_*`` tags). The search then asks the NeurIPS proceedings,
zbMATH Open, Semantic Scholar, Crossref, OpenAlex, Open Library and last the
reference list of the Wikipedia article, until one record agrees. A record is
kept only when its title matches, its first author is the first author of the
claim and the claim names each of its authors. The records go to
records.json, so a second run asks only for the sources that are new.
``--retry`` asks again for the sources with no record of the claimed year. A
record with ``"via": "read"`` was typed after a reading of the source, and one
with ``"via": "reference"`` after a reading of a text that cites the source.
"""
import argparse
import difflib
import html
import json
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from entries import HERE, read_entries

RECORDS = HERE / "records.json"
AGENT = {"User-Agent": "algorithm-timeline/1.0 (static page builder)"}
DELAY = {"api.crossref.org": 1.1, "export.arxiv.org": 3.2, "api.openalex.org": 0.5,
         "openlibrary.org": 1.1, "api.semanticscholar.org": 3.0, "api.zbmath.org": 1.0,
         "en.wikipedia.org": 0.5, "doi.org": 0.3}
_last = {}
_busy = defaultdict(threading.Lock)
_proceedings = {}


def fetch(url, tries=6):
    """Return ``(status, text)``. One request at a time for each host, with a wait between them."""
    host = urllib.parse.urlsplit(url).netloc
    with _busy[host]:
        return _fetch(url, host, tries)


def _fetch(url, host, tries):
    for attempt in range(tries):
        wait = _last.get(host, 0) + DELAY.get(host, 1.0) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=150) as r:
                return r.status, r.read(3_000_000).decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                return error.code, ""
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (attempt + 1))
        finally:
            _last[host] = time.monotonic()
    return 0, ""


def norm(text):
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    text = text.replace("ø", "o").replace("Ø", "O").replace("ł", "l").replace("ß", "ss").replace("²", "2")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


FOLLOW_UP = re.compile(r"\b(correction|corrigendum|erratum|addendum|rejoinder|reply|response to|discussion|"
                       r"retrospective|revisited|complex valued)\b")


def same_title(a, b):
    a, b = (re.sub(r" with (comments|discussion)\b.*", "", norm(t)) for t in (a, b))
    if not a or not b or bool(FOLLOW_UP.search(a)) != bool(FOLLOW_UP.search(b)):
        return False
    if a == b or a.replace(" ", "") == b.replace(" ", ""):
        return True
    short, long_ = sorted((a, b), key=len)
    if len(short.split()) >= 4 and long_.startswith(short):
        return True
    if len(short.split()) >= 5 and short in long_:
        return True
    return re.findall(r"\d+", a) == re.findall(r"\d+", b) and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9


def surname(author):
    return norm(author.split(",")[0])


def same_person(claimed, found):
    """Compare a typed surname with the full name of a record. Two transliterations of a name can differ."""
    words, found = surname(claimed).split(), norm(found)
    return " ".join(words) in found or any(
        a[0] == b[0] and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8
        for a in words for b in found.split() if len(a) > 3)


def same_authors(claimed, found):
    """The first author is the same, and the record names no person that the claim does not name.

    A book review has the title and the author of the book, but its reviewer comes first.
    """
    found = [f for f in found if f != "Individual"]  # Google Patents names a patent without a company so
    return bool(found) and same_person(claimed[0], found[0]) and all(
        any(same_person(c, f) for c in claimed) for f in found)


BY_HAND = {"read", "reference"}
NOT_THE_WORK = {"book-review", "erratum", "retraction", "peer-review", "supplementary-materials"}


def is_the_work(record):
    """Refuse a review, an erratum and an abstract in the supplement of a journal (pages S10-S11)."""
    first, *last = re.findall(r"\bS(\d+)", record.get("pages") or "") or [None]
    is_abstract = first is not None and int((last or [first])[0]) - int(first) <= 1
    return record.get("type") not in NOT_THE_WORK and not is_abstract


def crossref_record(item):
    printed, issued = (item.get(k, {}).get("date-parts", [[None]])[0][0] for k in ("published-print", "issued"))
    if not (printed or issued):  # IEEE proceedings: the date of the conference, or the year inside the DOI
        in_doi = re.search(r"^10\.1109/[a-z]+\.((?:19|20)\d\d)\.", item["DOI"].lower())
        held = (item.get("event") or {}).get("start", {}).get("date-parts", [[None]])[0][0]
        issued = held or (int(in_doi[1]) if in_doi else None)
    title = (item.get("title") or [""])[0]
    subtitle = (item.get("subtitle") or [""])[0]
    if subtitle and norm(subtitle) not in norm(title):
        title = f"{title}: {subtitle}"
    record = {
        "via": "crossref", "doi": item["DOI"], "title": clean(title),
        "authors": [clean(" ".join(filter(None, (a.get("given"), a.get("family") or a.get("name")))))
                    for a in item.get("author") or item.get("editor") or []],
        "year": printed or issued,
        "venue": clean((item.get("container-title") or [""])[0]),
        "volume": item.get("volume", ""), "issue": item.get("issue", ""), "pages": item.get("page", ""),
        "publisher": item.get("publisher", ""), "type": item.get("type", ""),
    }
    if issued and printed and issued < printed:
        record["online"] = issued
    return record


def clean(text):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", text or "")).split())


def by_dois(dois):
    """Return ``{DOI: record}`` from Crossref, for up to 50 DOIs in one request."""
    found = {}
    for start in range(0, len(dois), 50):
        query = urllib.parse.urlencode({"filter": ",".join("doi:" + d for d in dois[start:start + 50]), "rows": 60})
        status, text = fetch(f"https://api.crossref.org/works?{query}", tries=12)
        if status == 200:
            found.update((i["DOI"].lower(), crossref_record(i)) for i in json.loads(text)["message"]["items"])
    return found


def by_datacite(claim):
    status, text = fetch(f"https://api.datacite.org/dois/{claim['ids']['doi']}", tries=2)
    if status != 200:
        return []
    item = json.loads(text)["data"]["attributes"]
    return [{"via": "datacite", "doi": item["doi"], "title": clean(item["titles"][0]["title"]),
             "authors": [" ".join(reversed(a["name"].split(", "))) for a in item["creators"]],
             "year": item["publicationYear"], "venue": clean((item.get("container") or {}).get("title")),
             "publisher": item["publisher"], "type": item["types"].get("schemaOrg", "")}]


def by_crossref(claim):
    query = urllib.parse.urlencode({
        "query.bibliographic": f"{claim['title']} {' '.join(claim['authors'][:2])}", "rows": 6,
        "select": "DOI,title,subtitle,author,editor,issued,published-print,published-online,"
                  "container-title,volume,issue,page,publisher,type,event"})
    status, text = fetch(f"https://api.crossref.org/works?{query}")
    if status != 200:
        return []
    return [crossref_record(i) for i in json.loads(text)["message"]["items"]]


def by_arxiv(ids):
    """Return ``{arXiv id: record}`` for up to 50 ids in one request."""
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    status, text = fetch("https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(ids))
    found = {}
    if status != 200:
        return found
    for entry in ET.fromstring(text).findall("a:entry", ns):
        aid = re.sub(r"v\d+$", "", entry.findtext("a:id", "", ns).split("/abs/")[-1])
        found[aid] = {
            "via": "arxiv", "arxiv": aid, "title": clean(entry.findtext("a:title", "", ns)),
            "authors": [clean(n.text) for n in entry.findall("a:author/a:name", ns)],
            "year": int(entry.findtext("a:published", "0", ns)[:4]), "venue": "arXiv",
            "journal_ref": clean(entry.findtext("x:journal_ref", "", ns)), "type": "preprint",
        }
    return found


def by_acl(claim):
    status, text = fetch(f"https://aclanthology.org/{claim['ids']['acl']}.bib")
    if status != 200:
        return []
    field = lambda k: clean(re.sub(r"[{}]", "", (re.search(rf'\b{k} = ["{{](.*?)["}}],?\n', text, re.S) or [0, ""])[1]))
    authors = [" ".join(reversed(a.split(", "))) for a in re.split(r"\s+and\s+", field("author"))]
    return [{"via": "acl", "acl": claim["ids"]["acl"], "title": field("title"), "authors": authors,
             "year": int(field("year")), "venue": field("booktitle") or field("journal"),
             "pages": field("pages").replace("--", "-"), "publisher": field("publisher"),
             "doi": field("doi"), "type": "proceedings-article"}]


def by_page(claim):
    status, text = fetch(claim["ids"]["url"])
    tags = {}
    for tag in re.findall(r"<meta\b[^>]*>", text):
        name = re.search(r'name=["\']?(?:citation_|DC\.)(\w+)', tag)
        content = re.search(r'content="([^"]*)"', tag) or re.search(r"content='([^']*)'", tag)
        if name and content:
            tags.setdefault({"contributor": "author"}.get(name[1], name[1]), []).append(clean(content[1]))
    if status != 200 or "title" not in tags:
        return []
    date = (tags.get("publication_date") or tags.get("date") or ["0"])[-1]
    return [{"via": "page", "url": claim["ids"]["url"], "title": tags["title"][0],
             "authors": [" ".join(reversed(a.split(", "))) for a in tags.get("author", [])],
             "year": int(re.search(r"\d{4}", date + " 0000")[0]),
             "venue": (tags.get("journal_title") or tags.get("conference_title") or [""])[0],
             "volume": tags.get("volume", [""])[0], "issue": tags.get("issue", [""])[0],
             "pages": "-".join(filter(None, (tags.get("firstpage", [""])[0], tags.get("lastpage", [""])[0]))),
             "type": "article"}]


def by_neurips(claim):
    """Find the title in the list of the NeurIPS proceedings, from the year before to the year after."""
    records = []
    for year in range(max(claim["year"] - 1, 1987), claim["year"] + 2):
        if year not in _proceedings:
            status, text = fetch(f"https://papers.nips.cc/paper_files/paper/{year}", tries=2)
            _proceedings[year] = re.findall(r'<a[^>]+href="(/paper_files/paper/[^"]+)"[^>]*>(.*?)</a>', text, re.S)
        for path, title in _proceedings[year]:
            if same_title(claim["title"], clean(title)):
                records += by_page({"ids": {"url": "https://papers.nips.cc" + path}})
    return records


def by_zbmath(claim):
    title = re.sub(r"[^\w\s-]", " ", claim["title"].split("?")[0])
    query = urllib.parse.urlencode({"search_string": f'ti:"{" ".join(title.split())}"', "results_per_page": 5})
    status, text = fetch(f"https://api.zbmath.org/v1/document/_search?{query}", tries=2)
    if status != 200:
        return []
    records = []
    for item in json.loads(text)["result"] or []:
        series = (item["source"]["series"] or [{}])[0]
        book = (item["source"]["book"] or [{}])[0]
        year = re.search(r"\d{4}", str(item.get("year") or ""))
        doi = next((l["identifier"] for l in item.get("links") or [] if l["type"] == "doi"), "")
        title = ": ".join(filter(None, (item["title"]["title"], item["title"].get("subtitle"))))
        records.append({
            "via": "zbmath", "url": item["zbmath_url"], "doi": doi, "title": clean(title),
            "authors": [" ".join(reversed(a["name"].split(", "))) for a in item["contributors"]["authors"]],
            "year": int(year[0]) if year else None, "venue": clean(series.get("title")),
            "volume": series.get("volume") or "", "issue": series.get("issue") or "",
            "pages": item["source"].get("pages") or "", "publisher": clean(book.get("publisher")),
            "type": "article" if series else "book"})
    return records


def by_semanticscholar(claim):
    query = urllib.parse.urlencode({"query": claim["title"], "fields": "title,year,authors,venue,journal,externalIds,url"})
    status, text = fetch(f"https://api.semanticscholar.org/graph/v1/paper/search/match?{query}", tries=8)
    if status != 200:
        return []
    return [{"via": "semanticscholar", "url": p["url"], "doi": p["externalIds"].get("DOI", ""),
             "title": clean(p["title"]), "authors": [a["name"] for a in p["authors"]], "year": p["year"],
             "venue": clean(p["venue"]), "volume": (p.get("journal") or {}).get("volume") or "",
             "pages": " ".join(((p.get("journal") or {}).get("pages") or "").split()),
             "type": "article"} for p in json.loads(text)["data"]]


def by_openalex(claim):
    title = re.sub(r"[^\w\s-]", " ", claim["title"])
    query = urllib.parse.urlencode({"filter": f"title.search:{' '.join(title.split()[:14])}", "per-page": 10,
                                    "sort": "cited_by_count:desc"})
    status, text = fetch(f"https://api.openalex.org/works?{query}", tries=1)
    if status != 200:
        return []
    records = []
    for work in json.loads(text)["results"]:
        place = work.get("primary_location") or {}
        page = place.get("landing_page_url") or ""
        biblio = work.get("biblio") or {}
        records.append({
            "via": "openalex", "openalex": work["id"].rsplit("/", 1)[-1], "title": clean(work.get("title")),
            "authors": [clean(a["raw_author_name"] or a["author"]["display_name"]) for a in work["authorships"]],
            "year": work.get("publication_year"), "venue": clean((place.get("source") or {}).get("display_name")),
            "doi": (work.get("doi") or "").replace("https://doi.org/", ""), "url": page,
            "volume": biblio.get("volume") or "", "issue": biblio.get("issue") or "",
            "pages": "-".join(dict.fromkeys(filter(None, (biblio.get("first_page"), biblio.get("last_page"))))),
            "type": work.get("type", "")})
    return records


def by_openlibrary(claim):
    query = urllib.parse.urlencode({"title": claim["title"].split(":")[0], "author": claim["authors"][0], "limit": 5,
                                    "fields": "key,title,subtitle,author_name,first_publish_year,publisher"})
    status, text = fetch(f"https://openlibrary.org/search.json?{query}", tries=2)
    if status != 200:
        return []
    return [{"via": "openlibrary", "openlibrary": d["key"], "url": "https://openlibrary.org" + d["key"],
             "title": clean(d["title"] + (": " + d["subtitle"] if d.get("subtitle") else "")),
             "authors": d.get("author_name", []), "year": d.get("first_publish_year"), "venue": "",
             "type": "book"} for d in json.loads(text)["docs"]]


def by_wikipedia(claim, page):
    """Find the claim in one reference of the article: title, author and year."""
    query = urllib.parse.urlencode({"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main",
                                    "redirects": 1, "format": "json", "formatversion": 2, "titles": page})
    status, text = fetch(f"https://en.wikipedia.org/w/api.php?{query}")
    if status != 200:
        return []
    pages = json.loads(text)["query"]["pages"]
    if "revisions" not in pages[0]:
        return []
    wikitext = pages[0]["revisions"][0]["slots"]["main"]["content"]
    pieces = re.findall(r"\{\{\s*(?:cite|citation)\b.*?\}\}(?=\s|<|\.|$|\*|,|\{|\))", wikitext, re.S | re.I)
    pieces += re.findall(r"^\s*[*#].*$", wikitext, re.M) + re.findall(r"<ref[^>/]*>.*?</ref>", wikitext, re.S)
    words = {w for w in norm(claim["title"]).split() if len(w) > 3}
    for piece in pieces:
        flat = norm(re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", piece))
        shared = len(words & set(flat.split())) / max(len(words), 1)
        if (shared >= 0.7 and len(flat) < 700 and str(claim["year"]) in flat.split()
                and any(surname(a) in flat for a in claim["authors"][:2])):
            return [{"via": "wikipedia", "url": "https://en.wikipedia.org/wiki/" + pages[0]["title"].replace(" ", "_"),
                     "title": claim["title"], "authors": claim["authors"], "year": claim["year"], "venue": "",
                     "type": "reference"}]
    return []


def matches(claim, records):
    kept = []
    for record in records:
        if (record["title"] and record["year"] and same_title(claim["title"], record["title"])
                and same_authors(claim["authors"], record["authors"]) and is_the_work(record)):
            kept.append(record)
    kept.sort(key=lambda r: abs(r["year"] - claim["year"]))
    return kept[:3]


def year_agrees(claim, records):
    return any(abs(r["year"] - claim["year"]) <= 1 for r in records)


def key(claim):
    return f"{norm(claim['title'])[:90]}|{surname(claim['authors'][0])}|{claim['year']}"


def look_up(claim, wikis, known, crossref_first):
    ids = claim["ids"]
    records = matches(claim, [known[i] for i in (ids.get("arxiv"), ids.get("doi", "").lower()) if i in known])
    if "doi" in ids and ids["doi"].lower() not in known:
        records += matches(claim, by_datacite(claim))
    if "acl" in ids:
        records += matches(claim, by_acl(claim))
    if "url" in ids:
        records += matches(claim, by_page(claim))
    search = [by_crossref, by_semanticscholar] if crossref_first else [by_semanticscholar, by_crossref]
    for source in (by_neurips, by_zbmath, *search, by_openalex, by_openlibrary):
        if not year_agrees(claim, records):
            records += matches(claim, source(claim))
    for wiki in dict.fromkeys([ids["wiki"].replace("_", " "), *wikis] if "wiki" in ids else wikis):
        if not year_agrees(claim, records):
            records += by_wikipedia(claim, wiki)
    return records


def add_crossref_details(claims, store):
    """Fetch the Crossref record of each DOI that another bibliography gave."""
    wanted = {}
    for k, records in store.items():
        dois = {r["doi"].lower() for r in records if r.get("doi") and r["via"] != "crossref"}
        if dois and not any(r["via"] == "crossref" for r in records):
            wanted[k] = dois
    found = by_dois(sorted(set().union(*wanted.values())))
    for k, dois in wanted.items():
        store[k] += matches(claims[k][0], [found[d] for d in dois if d in found])


def save(store):
    RECORDS.write_text(json.dumps(store, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                       encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    store = json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.exists() else {}
    claims = {}
    for entry in read_entries():
        for claim in [entry["source"], *entry["also"]]:
            item = claims.setdefault(key(claim), (claim, []))
            item[0]["ids"].update(claim["ids"])
            if entry["wiki"]:
                item[1].append(entry["wiki"])
    store = {k: [r for r in v if r["via"] in BY_HAND or matches(claims[k][0], [r])]
             for k, v in store.items() if k in claims}
    store = {k: v for k, v in store.items() if v}
    todo = [k for k in claims if args.only in k and
            (k not in store or (args.retry and not year_agrees(claims[k][0], store[k])))]
    print(f"sources: {len(claims)}, to look up: {len(todo)}", flush=True)

    ids = [claims[k][0]["ids"]["arxiv"] for k in todo if "arxiv" in claims[k][0]["ids"]]
    known = {}
    for start in range(0, len(ids), 50):
        known.update(by_arxiv(ids[start:start + 50]))
    known.update(by_dois([claims[k][0]["ids"]["doi"].lower() for k in todo if "doi" in claims[k][0]["ids"]]))
    with ThreadPoolExecutor(6) as pool:
        jobs = {pool.submit(look_up, *claims[k], known, n % 2): k for n, k in enumerate(todo)}
        for n, job in enumerate(as_completed(jobs), 1):
            k = jobs[job]
            store[k] = records = job.result()
            state = "ok" if year_agrees(claims[k][0], records) else "YEAR" if records else "NONE"
            print(f"{n}/{len(todo)} {state} {k} {[(r['via'], r['year']) for r in records]}", flush=True)
            if n % 10 == 0:
                save(store)
    add_crossref_details(claims, store)
    save(store)
    good = sum(year_agrees(claims[k][0], v) for k, v in store.items())
    print(f"sources in: {len(claims)}, confirmed: {good}, not confirmed: {len(claims) - good}")


if __name__ == "__main__":
    main()
