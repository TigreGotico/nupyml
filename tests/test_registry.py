import json
from pathlib import Path

import pytest

from nupyml.base import BaseEstimator
from nupyml.registry import all_estimators, all_modules, public_classes
from nupyml.utils.estimator_checks import _fit, _make_data, check_estimator

from registry_cases import ARGUMENTS, NO_BASE

XFAIL = json.loads((Path(__file__).parent / "conformance_xfail.json").read_text())

N_CLASSES = 808
N_ESTIMATORS = 519
N_MODULES = 165
N_OTHER = 124


def test_every_public_class_is_in_one_group():
    classes = public_classes()
    assert len(classes) == N_CLASSES
    assert len(all_estimators()) == N_ESTIMATORS
    assert len(all_modules()) == N_MODULES
    grouped = {n for n, _ in all_estimators()} | {n for n, _ in all_modules()}
    assert len([n for n, _ in classes if n not in grouped]) == N_OTHER
    assert N_ESTIMATORS + N_MODULES + N_OTHER == N_CLASSES


def test_a_second_class_with_one_name_is_an_error(monkeypatch):
    import nupyml.cluster as cluster

    second = type("KMeans", (), {"__module__": "nupyml.cluster.x"})
    monkeypatch.setattr(cluster, "SecondKMeans", second, raising=False)
    monkeypatch.setattr(cluster, "__all__", [*cluster.__all__, "SecondKMeans"])
    with pytest.raises(ValueError, match="cluster.KMeans"):
        public_classes()


def test_a_class_that_two_subpackages_export_is_listed_once_under_its_owner(monkeypatch):
    import nupyml.cluster as cluster
    import nupyml.mixture as mixture

    shared = [name for name in cluster.__all__ if isinstance(getattr(cluster, name), type)][:5]
    assert len(shared) == 5
    for name in shared:
        monkeypatch.setattr(mixture, name, getattr(cluster, name), raising=False)
    monkeypatch.setattr(mixture, "__all__", [*mixture.__all__, *shared])
    names = [n for n, _ in public_classes()]
    assert names == sorted(names)
    for name in shared:
        assert names.count(f"cluster.{name}") == 1
        assert f"mixture.{name}" not in names


def test_the_base_classes_are_in_no_group():
    from nupyml.nn import Module

    assert BaseEstimator not in [c for _, c in all_estimators()]
    assert Module not in [c for _, c in all_modules()]


def test_no_base_matches_the_registry():
    computed = sorted(n for n, c in public_classes()
                      if hasattr(c, "fit") and not issubclass(c, BaseEstimator))
    assert NO_BASE == computed


def test_argument_names_are_estimators():
    assert set(ARGUMENTS) <= {n for n, _ in all_estimators()}


def test_conformance_xfail_names_are_estimators():
    assert set(XFAIL) <= {n for n, _ in all_estimators()}


def _cases():
    cases = []
    for name, cls in all_estimators():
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


@pytest.mark.xfail(strict=True, reason="roadmap 1.3 part 2: the classes of NO_BASE")
def test_each_public_class_with_fit_is_an_estimator():
    assert [n for n, c in public_classes()
            if hasattr(c, "fit") and not issubclass(c, BaseEstimator)] == []


@pytest.mark.xfail(strict=True, reason="nupyml#56")
@pytest.mark.parametrize("name", ["embed.metapath2vec", "inference.ABC"])
def test_the_check_data_gives_a_fit_that_does_work(name):
    """metapath2vec starts a walk at each of the 15 nodes of type "a" of the
    check graph (the even nodes); ABC accepts the 20 samples it asks for."""
    cls = dict(all_estimators())[name]
    estimator = cls(**ARGUMENTS[name], random_state=0)
    X, y = _make_data(estimator)
    _fit(estimator, X, y)
    if name == "embed.metapath2vec":
        assert {str(node) for node in range(0, 30, 2)} <= set(estimator.model_.vocab_)
    else:
        assert estimator.posterior_samples_.shape == (20, 1)


@pytest.mark.xfail(strict=True, reason="nupyml#45")
@pytest.mark.parametrize("name,entry", [
    ("pgm.MarkovRandomField", {"check": "check_fit_returns_self", "error": "TypeError: x"}),
    ("linear_model.Ridge", {"check": "check_fit_returns_self", "error": "TypeError: x"}),
])
def test_a_listed_outcome_that_differs_fails_the_conformance_test(monkeypatch, name, entry):
    """MarkovRandomField fails another check than this entry, and Ridge passes."""
    monkeypatch.setitem(XFAIL, name, entry)
    with pytest.raises(AssertionError):
        test_estimator_conformance(name, dict(all_estimators())[name])
