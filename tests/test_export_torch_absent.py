"""What ``nupyml.export`` does with no torch. These tests run with torch installed or not."""
import subprocess
import sys

import pytest

from nupyml import nn
from nupyml.export import to_torch


def test_import_of_export_does_not_import_torch():
    code = "import sys, nupyml.export; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.xfail(strict=True, reason="review of #79, finding 5")
def test_without_torch_the_error_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes "import torch" raise
    with pytest.raises(ImportError, match=r"nupyml\[loom\]"):
        to_torch(nn.Linear(2, 2))
