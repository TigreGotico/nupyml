"""The checks of ``tools/loom``. loom-exporter and coremltools are replaced by stubs."""
import importlib.util
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from nupyml.sequence import HashedLinearTagger

torch = pytest.importorskip("torch")

TOOLS = Path(__file__).resolve().parent.parent / "tools" / "loom"


@dataclass(kw_only=True)
class StubConfig:
    output_path: str = ""

    def export(self):
        return self.output_path


def load_script(monkeypatch, has_trace=True):
    stubs = {name: ModuleType(name) for name in
             ("coremltools", "loom_exporter", "loom_exporter.multi_phase_export")}
    stubs["loom_exporter.multi_phase_export"].BaseMultiPhaseModelExportConfig = StubConfig
    stubs["loom_exporter.multi_phase_export"].ExportPhase = object
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    if has_trace:
        monkeypatch.setattr(torch.jit, "trace", object(), raising=False)
    else:
        monkeypatch.delattr(torch.jit, "trace", raising=False)
    spec = importlib.util.spec_from_file_location("export_tagger", TOOLS / "export_tagger.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.xfail(strict=True, reason="review of #79, finding 4")
def test_a_torch_with_no_jit_trace_is_refused_at_the_start(monkeypatch):
    with pytest.raises(SystemExit, match=r'torch<2\.16'):
        load_script(monkeypatch, has_trace=False)


def tagger_with_bias(bias):
    ids = [np.array([[0, 1], [2, 3]])]
    tagger = HashedLinearTagger(n_features=8).fit(ids, [np.array([0, 1])])
    tagger.weights_ = np.zeros((8, 2))
    tagger.weights_[0, 0] = 32767.0  # the scale is 1
    tagger.bias_ = np.array([0.0, bias])
    return tagger


@pytest.mark.xfail(strict=True, reason="review of #79, finding 3")
@pytest.mark.parametrize("sign", [1, -1])
def test_a_sum_that_can_reach_2_to_the_24_is_refused(monkeypatch, tmp_path, sign):
    script = load_script(monkeypatch)
    n_slots = 5
    first_refused = 2 ** 24 - n_slots * 32767
    with pytest.raises(ValueError, match=r"2\^24"):
        script.export(tagger_with_bias(sign * first_refused), ["a", "b"], n_slots, tmp_path / "f")
    script.export(tagger_with_bias(sign * (first_refused - 1)), ["a", "b"], n_slots, tmp_path / "f")


@pytest.mark.skipif(shutil.which("lua") is None, reason="needs the lua program")
@pytest.mark.xfail(strict=True, reason="review of #79, low: empty sentence")
def test_the_driver_names_an_empty_sentence():
    code = f"local features, n_features = {{}}, 8\n{(TOOLS / 'zero_row.lua').read_text()}"
    run = subprocess.run(["lua", "-"], input=code, capture_output=True, text=True)
    assert run.returncode != 0
    assert "no token" in run.stderr
