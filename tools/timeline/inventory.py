"""Compare the public names of nupyml with the timeline entries.

    PYTHONPATH=. python tools/timeline/inventory.py

Prints the counts and each problem. The exit code is 1 when there is a problem.
"""
import importlib
import inspect
import pkgutil
from collections import Counter

from entries import FAMILIES, read_entries, read_helpers

import nupyml
from nupyml.registry import public_classes

HOW = """\
Each public name of nupyml has one place in the timeline.
An algorithm: add a line to tools/timeline/entries/<family>.txt, with its source:

    package.Name | Plain name | year | Surname; Surname | Title of the source | Wikipedia page | doi:... arxiv:... | What it does, in one sentence. |

The Wikipedia page and the ids can be empty. Then look up the source: python tools/timeline/verify.py
A name that is not an algorithm: add it to a line of tools/timeline/helpers.txt
Families: """ + ", ".join(FAMILIES)


def public_names():
    """Return ``{"<subpackage>.<name>": import line}`` for each public class and function.

    The classes are those of ``nupyml.registry.public_classes``. The functions
    come from the same ``__all__`` lists.
    """
    found, home = {}, {}
    for info in pkgutil.iter_modules(nupyml.__path__):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"nupyml.{info.name}")
        for attr in module.__dict__.get("__all__", ()):
            value = getattr(module, attr)
            if not (inspect.isclass(value) or inspect.isfunction(value)):
                continue
            owner = value.__module__.split(".")[1]
            name = f"{owner}.{value.__name__}"
            if name not in found or owner == info.name:
                found[name] = f"from nupyml.{info.name} import {attr}"
                home[name] = value
    classes = sorted(n for n, v in home.items() if inspect.isclass(v))
    if classes != [n for n, _ in public_classes()]:
        raise ValueError("the classes differ from nupyml.registry.public_classes()")
    return dict(sorted(found.items()))


def problems(public, entries, helpers):
    """Return one line of text for each defect of the entries."""
    used = Counter([n for e in entries for n in e["names"]] + list(helpers))
    found = [f"no timeline entry: {n}" for n in public if n not in used]
    found += [f"not a public name of nupyml: {n}" for n in sorted(used) if n not in public]
    found += [f"used {c} times: {n}" for n, c in sorted(used.items()) if c > 1]
    plain = Counter(e["name"] for e in entries)
    found += [f"{c} entries have the plain name {n!r}" for n, c in plain.items() if c > 1]
    for entry in entries:
        titles = Counter((s["title"], s["year"]) for s in (entry["source"], *entry["also"]))
        found += [f"{entry['where']}: the source {t!r} is there {c} times" for (t, _), c in titles.items() if c > 1]
        for source in (entry["source"], *entry["also"]):
            missing = [f for f in ("year", "authors", "title") if not source[f]]
            if missing:
                found.append(f"{entry['where']}: a source of {entry['name']!r} has no {' and no '.join(missing)}")
    return found


def main():
    public, entries, helpers = public_names(), read_entries(), read_helpers()
    print(f"public names: {len(public)}, in entries: {sum(len(e['names']) for e in entries)}, "
          f"in helpers: {len(helpers)}, algorithms: {len(entries)}")
    found = problems(public, entries, helpers)
    print(*found, sep="\n", end="\n" if found else "")
    if found:
        print(HOW)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
