import json
from pathlib import Path

import pytest

from nupyml.base import BaseEstimator
from nupyml.nn import Module
from nupyml.registry import all_estimators, all_modules, public_classes
from nupyml.utils.estimator_checks import check_estimator

from registry_cases import ARGUMENTS, NO_BASE, NO_CONSTRUCTOR

XFAIL = json.loads((Path(__file__).parent / "conformance_xfail.json").read_text())

N_CLASSES = 808
N_ESTIMATORS = 520
N_MODULES = 166
N_OTHER = 122


def test_every_public_class_is_in_one_group():
    classes = public_classes()
    assert len(classes) == N_CLASSES
    assert len(all_estimators()) == N_ESTIMATORS
    assert len(all_modules()) == N_MODULES
    others = [c for _, c in classes
              if not issubclass(c, (BaseEstimator, Module))]
    assert len(others) == N_OTHER
    assert N_ESTIMATORS + N_MODULES + N_OTHER == N_CLASSES


def test_names_are_unique_and_sorted():
    names = [n for n, _ in public_classes()]
    assert names == sorted(set(names))


def test_class_is_listed_under_the_subpackage_that_defines_it():
    for name, cls in public_classes():
        assert name == f"{cls.__module__.split('.')[1]}.{cls.__name__}"


def test_no_base_matches_the_registry():
    computed = sorted(n for n, c in public_classes()
                      if hasattr(c, "fit") and not issubclass(c, BaseEstimator))
    assert NO_BASE == computed


def test_no_constructor_names_are_estimators():
    names = {n for n, _ in all_estimators()}
    assert set(NO_CONSTRUCTOR) <= names
    assert set(ARGUMENTS) <= names
    assert not set(ARGUMENTS) & set(NO_CONSTRUCTOR)


def test_conformance_xfail_names_are_constructible_estimators():
    names = {n for n, _ in all_estimators()} - set(NO_CONSTRUCTOR)
    assert set(XFAIL) <= names


@pytest.mark.parametrize("name,cls",
                         [(n, c) for n, c in all_estimators() if n in NO_CONSTRUCTOR],
                         ids=lambda v: v if isinstance(v, str) else "")
def test_no_constructor_estimators_need_an_argument(name, cls):
    with pytest.raises(TypeError):
        cls()


def _cases():
    cases = []
    for name, cls in all_estimators():
        if name in NO_CONSTRUCTOR:
            continue
        marks = []
        entry = XFAIL.get(name)
        if entry is None:
            pass
        elif entry["check"] == "timeout":
            marks.append(pytest.mark.skip(reason=f"timeout: {entry['error']}"))
        else:
            marks.append(pytest.mark.xfail(
                strict=True, reason=f"{entry['check']}: {entry['error']}"))
        cases.append(pytest.param(name, cls, id=name, marks=marks))
    return cases


@pytest.mark.parametrize("name,cls", _cases())
def test_estimator_conformance(name, cls):
    estimator = cls(**ARGUMENTS.get(name, {}))
    assert len(check_estimator(estimator)) >= 10
