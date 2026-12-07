"""A list of every public class, found through the ``__all__`` of each subpackage."""
import importlib
import inspect
import pkgutil

import nupyml

__all__ = ["public_classes", "all_estimators", "all_modules"]


def public_classes():
    """Return a sorted list of ``(name, cls)`` for every public class.

    ``name`` is ``"<subpackage>.<ClassName>"``. A class that several
    subpackages export is listed once, under the subpackage that defines it.
    Two different classes with one name raise ``ValueError``.
    """
    found = {}
    for info in pkgutil.iter_modules(nupyml.__path__):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"nupyml.{info.name}")
        for attr in module.__dict__.get("__all__", ()):
            cls = getattr(module, attr)
            if not inspect.isclass(cls):
                continue
            owner = cls.__module__.split(".")[1]
            name = f"{owner}.{cls.__name__}"
            if found.setdefault(name, cls) is not cls:
                raise ValueError(f"two public classes have the name {name}")
    return sorted(found.items())


def all_estimators():
    """Return the public classes that subclass ``BaseEstimator``."""
    from nupyml.base import BaseEstimator
    return [(n, c) for n, c in public_classes()
            if issubclass(c, BaseEstimator) and c is not BaseEstimator]


def all_modules():
    """Return the public classes that subclass ``nupyml.nn.Module``."""
    from nupyml.nn import Module
    return [(n, c) for n, c in public_classes() if issubclass(c, Module) and c is not Module]
