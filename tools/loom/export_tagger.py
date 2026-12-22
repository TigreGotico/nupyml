"""Export a linear tagger to one loom GGUF.

usage: export_tagger.py TAGGER LABELS.json N_SLOTS OUT.gguf

TAGGER is a file of ``nupyml.persistence.save``. N_SLOTS is the number of ids of
a token. LABELS.json is the list of the
label names in label order. The graph ``tag`` is the exact torch twin, with F32
weights: feature ids ``(1, T, n_slots)`` to scores ``(1, T, n_labels)``. The
host calls the driver with the ids flat, row by row, and ``-1`` for an empty
slot. A tagger with a chain puts
its integer chain values in ``loom.crf.*``, and the host decodes.

Needs ``nupyml[loom]`` and a loom-exporter checkout on PYTHONPATH.
"""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import coremltools as ct
import numpy as np
import torch

if not hasattr(torch.jit, "trace"):
    sys.exit("loom-exporter needs torch.jit.trace, which torch 2.16 removed. "
             'Install an older torch: uv pip install "torch<2.16"')

import loom_exporter  # noqa: F401  registers the compiler backend
from loom_exporter.multi_phase_export import BaseMultiPhaseModelExportConfig, ExportPhase

from nupyml.export import to_linear_table, to_torch
from nupyml.export.linear_table import INT16_MAX
from nupyml.persistence import load

MAX_TOKENS = 4096


class FlatGather(torch.nn.Module):
    """The sum of ``TableTagger`` for ids that are all in the table.

    The index of the gather is flat: loom-py-rt 1.0.0 stops on a 3-D index.
    ``zero_row.lua`` maps the ids before the call.
    """

    def __init__(self, twin):
        super().__init__()
        self.twin = twin

    def forward(self, features):
        rows = self.twin.table(features.reshape(-1))
        rows = rows.reshape(1, -1, features.shape[2], rows.shape[1])
        return rows.sum(dim=2) + self.twin.bias


@dataclass(kw_only=True)
class TaggerExportConfig(BaseMultiPhaseModelExportConfig):
    architecture: Optional[str] = "nupyml-linear-tagger"
    driver_script_path: Path = Path(__file__).resolve().parent
    tagger: object = None
    labels: list = field(default_factory=list)
    n_slots: int = 0

    def export_architecture(self):
        return self.architecture

    def backend_kwargs(self):
        return dict(quantize_gathered=True)

    def contract(self):
        keys = {"task": "token-classification", "output.kind": "class", "labels": self.labels}
        row = to_linear_table(self.tagger)[1]
        if "transitions" in row:
            keys["crf.transitions"] = [v for line in row["transitions"] for v in line]
            keys["crf.start"] = row["start"]
            keys["crf.end"] = row["end"]
        return keys

    def phases(self):
        twin = to_torch(self.tagger, exact=True)
        example = torch.randint(0, twin.n_features, (1, 7, self.n_slots), dtype=torch.int32)
        return [ExportPhase(
            name="tag", wrapper=FlatGather(twin).eval(), dummy_inputs=(example,),
            mil_inputs=[ct.TensorType(name="features", dtype=np.int32,
                                      shape=(1, ct.RangeDim(1, MAX_TOKENS), self.n_slots))])]

    def driver_components(self):
        from loom_exporter.driver_components import (CALLER, DriverInputs, DriverReturn,
                                                     ExportConstants, LuaFragment,
                                                     SubgraphCallComponent)
        from loom_exporter.driver_ir import BinOp, Len, Lit, Var
        n = BinOp("floordiv", Len(Var("features")), Lit(self.n_slots))
        return [
            DriverInputs(bindings=(("features", CALLER),), n_tokens=n),
            ExportConstants(values={"n_features": self.tagger.n_features_}),
            LuaFragment(self.driver_script_path / "zero_row.lua",
                        reads=("features", "n_features"), defines=("ids",)),
            SubgraphCallComponent(topology="tag", outputs=("logits",), length=n,
                                  inputs={"features": Var("ids")}),
            DriverReturn(values=("logits",)),
        ]


def export(tagger, labels, n_slots, path):
    if len(labels) != tagger.n_labels_:
        raise ValueError(f"the tagger has {tagger.n_labels_} labels, not {len(labels)}")
    bias = to_linear_table(tagger)[1]["bias"]
    if max(map(abs, bias)) + n_slots * INT16_MAX >= 2 ** 24:
        raise ValueError(f"a sum of {n_slots} rows and the bias can reach 2^24, "
                         "and float32 does not hold it")
    return TaggerExportConfig(tagger=tagger, labels=labels, n_slots=n_slots,
                              output_path=str(path)).export()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: export_tagger.py TAGGER LABELS.json N_SLOTS OUT.gguf")
    export(load(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3]),
           sys.argv[4])
