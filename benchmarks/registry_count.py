"""Count the public classes of nupyml without the registry, and compare.

PEP 8, section "Public and Internal Interfaces", says when a name is internal:
it, or a namespace that holds it (package, module or class), starts with an
underscore, or it is imported, except in a package ``__init__`` that exposes its
submodules. That each other name is public is the rule of this project.

This script finds the public classes in two ways that do not read
``__all__``:

* each module-level class whose module path and name have no part that
  starts with an underscore;
* each class that a public package namespace holds under a public name.

It prints the two counts and writes ``benchmarks/results/registry_count.json``,
which also holds the number of classes in each group of the registry.

Run: ``python benchmarks/registry_count.py``
"""
import importlib
import inspect
import json
import pkgutil
import sys
from pathlib import Path

import nupyml
from nupyml.registry import all_estimators, all_modules, public_classes

RESULTS = Path(__file__).parent / "results" / "registry_count.json"


def _is_public(dotted):
    return not any(part.startswith("_") for part in dotted.split("."))


def _modules():
    """Yield each public module. A private one can need an optional package."""
    yield nupyml, True
    for info in pkgutil.walk_packages(nupyml.__path__, "nupyml."):
        if _is_public(info.name):
            yield importlib.import_module(info.name), info.ispkg


def _label(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def independent_public_classes():
    """Return ``{label: cls}`` for every public class, found without ``__all__``."""
    found = {}
    for module, is_package in _modules():
        for name, value in vars(module).items():
            if not inspect.isclass(value) or name.startswith("_"):
                continue
            defined_here = value.__module__ == module.__name__
            exposed = is_package and value.__module__.startswith("nupyml.")
            if defined_here or exposed:
                found[_label(value)] = value
    return found


def compare():
    """Return the comparison of the registry with the independent count."""
    registry = {_label(cls): cls for _, cls in public_classes()}
    public = independent_public_classes()
    estimators = {name for name, _ in all_estimators()}
    modules = {name for name, _ in all_modules()}
    return {
        "registry_count": len(registry),
        "public_class_count": len(public),
        "estimator_count": len(estimators),
        "module_count": len(modules),
        "estimator_and_module_count": len(estimators & modules),
        "other_count": sum(name not in estimators | modules for name, _ in public_classes()),
        "equal": set(registry) == set(public),
        "public_not_in_registry": sorted(set(public) - set(registry)),
        "registry_not_public": sorted(set(registry) - set(public)),
    }


def main():
    result = compare()
    print(f"registry count: {result['registry_count']}")
    print(f"public class count: {result['public_class_count']}")
    print(f"equal: {result['equal']}")
    for key in ("public_not_in_registry", "registry_not_public"):
        for label in result[key]:
            print(f"{key}: {label}")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=1) + "\n")
    return 0 if result["equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
