"""Exercise the exported notebook control flow without network or GPUs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from polytranscribe.diagnose_full import read_json, write_json


def cells():
    path = Path(__file__).parents[1] / "kaggle" / "piloto_bajo_agudo.ipynb"
    code = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code"]
    for cell in code:
        compile(cell, str(path), "exec")
    return code


def test_checkpoint_attachment(tmp_path):
    setup, source, _, _, _ = cells()
    assert "66855558db97564414013cd0679ec14a693dbebd" in setup
    ns = dict(INPUTS=tmp_path)
    exec(source[source.index("def attached"):source.index("PREVIOUS =")], ns)
    slug = "mia-slakh-reanudacion-731"
    file = "runs_five/shared_gated.pt"
    with pytest.raises(FileNotFoundError):
        ns["attached"](slug, file)
    parent = tmp_path / "notebooks" / "kajachuan" / slug / "output"
    (parent / file).parent.mkdir(parents=True)
    (parent / file).touch()
    assert ns["attached"](slug, file) == parent


@pytest.mark.parametrize("workers", [1, 2])
def test_kaggle_pilot(tmp_path, workers):
    _, source, audits, training, summary = cells()
    proc = Mock()
    ns = dict(sys=sys, ENV={}, subprocess=proc, workers=workers, PREVIOUS=tmp_path / "previous",
              OUTPUT=tmp_path, CACHE=tmp_path / "work", SLAKH=tmp_path / "slakh",
              ThreadPoolExecutor=ThreadPoolExecutor, read_json=read_json, write_json=write_json,
              REV="test")
    exec(source[source.index("def stage"):], ns)
    for split, n in (("train", 256), ("val", 270)):
        write_json(tmp_path / f"octaves_{split}.json",
                   dict(tracks=list(range(n)), test=None, summary={}, split=split))
    exec(audits, ns)
    exec(training, ns)
    jobs = {}
    for call in proc.run.call_args_list:
        args, = call.args
        assert call.kwargs["check"] and str(tmp_path / "previous") in args
        split = args[3] == "polytranscribe.prepare_bass_pilot"
        assert ("--slakh" in args) == split
        name = args[args.index("--split" if split else "--variant") + 1]
        jobs[name] = call.kwargs["env"]["CUDA_VISIBLE_DEVICES"]
    assert jobs == dict(train="0", val=str(1 % workers), shared_plain="0", shared_gated=str(1 % workers))
    panel = dict(reviewed=dict(high={}, overall=dict(f1=.6)), historical=dict(overall=dict(f1=.5)),
                 negatives={})
    for variant, epoch in (("shared_plain", 9), ("shared_gated", 12)):
        report = dict(complete=True, variant=variant, parent_epoch=epoch, parent_version=388183090,
                      test=None, history=[{}]*3, selected_epoch=0, candidate_epoch=1)
        for key in ("baseline", "selected", "candidate"):
            for tail in ("", "_stress", "_isolated"):
                report[key + tail] = panel
            if key != "baseline":
                (tmp_path / key).mkdir(exist_ok=True)
                (tmp_path / key / f"{variant}.pt").touch()
        write_json(tmp_path / f"{variant}.json", report)
    exec(summary, ns)
    result = read_json(tmp_path / "summary.json")
    assert result["complete"] and result["test"] is None
    assert set(result["models"]) == {"shared_plain", "shared_gated"}
    assert result["models"]["shared_gated"]["selected_epoch"] == 0
    (tmp_path / "selected" / "shared_plain.pt").unlink()
    with pytest.raises(FileNotFoundError):
        exec(summary, ns)
