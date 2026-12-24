"""Read the hand-written files entries/<family>.txt and helpers.txt.

An entry is one line with nine fields, separated by ``|``:

    names | plain name | year | authors | title | Wikipedia page | ids | summary | note

``names`` are nupyml names such as ``cluster.KMeans``. A name without a dot
takes the package of the name before it. ``authors`` are the surnames of all
authors, separated by ``;``. Write ``Zhu, Xiaojin`` when a bibliography has a
wrong given name. A year such as ``1981?`` tells that an older source can exist,
and the page then shows a warning. ``ids`` are ``doi:``, ``arxiv:``, ``acl:`` or ``url:`` values.
A line that starts with ``+`` adds another source to the entry above it, with
the fields year, authors, title and ids. A note states only what a source of the
entry confirms.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

FAMILIES = {
    "linear": "Linear models and regression",
    "classify": "Classifiers, kernels and few-label learning",
    "trees": "Trees and ensembles",
    "clusters": "Clustering",
    "reduce": "Dimension reduction",
    "prepare": "Data preparation",
    "evaluate": "Evaluation and explanation",
    "optimize": "Optimization and evolution",
    "probability": "Probability models and inference",
    "statistics": "Statistics and causality",
    "time": "Time series and signals",
    "anomaly": "Anomalies and drift",
    "text": "Text and language",
    "graphs": "Graphs",
    "retrieval": "Search and recommendation",
    "vision": "Images",
    "rl": "Reinforcement learning",
    "networks": "Neural networks",
    "generative": "Generative and self-supervised networks",
    "losses": "Losses",
    "training": "Training of networks",
}


def split_names(text):
    names, package = [], None
    for token in text.split():
        if "." in token:
            package = token.split(".")[0]
            names.append(token)
        else:
            names.append(f"{package}.{token}")
    return names


def source(year, authors, title, ids):
    return {
        "year": int(year.rstrip("?")) if year.rstrip("?").isdigit() else None,
        "older": year.endswith("?"),
        "authors": [a.strip() for a in authors.split(";") if a.strip()],
        "title": title.strip(),
        "ids": dict(i.split(":", 1) for i in ids.split()),
    }


def read_entries():
    entries = []
    for family in FAMILIES:
        for n, line in enumerate((HERE / "entries" / f"{family}.txt").read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            fields = [f.strip() for f in line.split("|")]
            where = f"{family}.txt:{n}"
            if line.startswith("+"):
                if len(fields) not in (3, 4):
                    raise ValueError(f"{where}: {len(fields)} fields, 4 expected")
                year, authors, title, ids = (fields + [""])[:4]
                entries[-1]["also"].append(source(year.lstrip("+ ").strip(), authors, title, ids))
                continue
            if len(fields) == 8:
                fields.append("")
            if len(fields) != 9:
                raise ValueError(f"{where}: {len(fields)} fields, 9 expected")
            names, name, year, authors, title, wiki, ids, summary, note = fields
            entries.append({
                "where": where, "names": split_names(names), "name": name, "family": family,
                "source": source(year, authors, title, ids),
                "wiki": "" if wiki.endswith("#-") else wiki,
                "summary": summary, "note": note, "also": [],
            })
    return entries


def read_helpers():
    helpers = {}
    for line in (HERE / "helpers.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            reason, names = line.split(" | ")
            for name in split_names(names):
                if name in helpers:
                    raise ValueError(f"helpers.txt: {name} is listed twice; run tools/regenerate.py, "
                                     "which joins two lines of one reason")
                helpers[name] = reason
    return helpers
