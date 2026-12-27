"""Run the exported Kaggle cells with synthetic reports and no network or GPU."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from polytranscribe import diagnose_full, mix_bass
from polytranscribe.diagnose_full import read_json, write_json


def code_cells():
    file = Path(__file__).parents[1] / "kaggle/piloto_bajo_mezcla.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(file.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    for cell in cells:
        compile(cell, str(file), "exec")
    return cells


@pytest.mark.parametrize("gpu_count", [1, 2])
def test_kaggle_mix_notebook(tmp_path, monkeypatch, gpu_count):
    setup, inputs, prep, training, summary = code_cells()
    assert "2d9a205d92b3c64e92d8012ae6358474ac82744e" in setup
    assert "tests/test_mix_bass.py" in setup
    sources = tmp_path / "input"
    (sources / "slakh2100/slakh2100_flac_redux/validation").mkdir(parents=True)
    root = sources / "notebooks/kajachuan/mia-slakh-reanudacion-731/runs_five"
    root.mkdir(parents=True)
    output = tmp_path / "mix_bass"
    output.mkdir()
    monkeypatch.setattr(diagnose_full, "inputs", lambda *args: dict(bass=range(270)))
    groups = dict(main=range(270), stress=range(10), extended=range(43), controls=range(48),
                  isolated=range(13))
    monkeypatch.setattr(mix_bass, "check_plan", lambda path: ({}, groups))
    for split in ("train", "val"):
        write_json(output/f"{split}.json", dict(summary=dict(main=dict(high=351), stress=dict(high=101))))
    def panel(count):
        return dict(reviewed=dict(overall=dict(f1=.7), high={}, high_onset={}), mono={}, poly={},
                    historical=dict(overall=dict(f1=.71)), negatives={}, by_track=list(range(count)))

    for v, ep, score in [("shared_gated", 12, .3775351751841588), ("shared_plain", 9, .3751266822848251)]:
        (root/f"{v}.pt").touch()
        (root/f"diagnostico_{v}.json").touch()
        write_json(root/f"{v}.json", dict(best_epoch=ep, validation_macro_note_f1=score, test=None))
        diag = {k: panel(len(g)) for k, g in groups.items() if k != "main"}
        arm = dict(candidate=panel(270), diagnostics=dict(**diag, without_mix=panel(270)),
                   history=[{}]*3, epoch=2, cut=.8)
        write_json(output/f"{v}.json", dict(variant=v, complete=True, parent_version=388183090,
                   parent_epoch=ep, test=None, baseline=panel(270), baseline_diagnostics=diag,
                   arms={"0": arm, "-12": arm}, selected_epoch=0, selected_shift=None,
                   selected_cut=None, selected=panel(270), selected_diagnostics=diag))
        for folder in ("selected", "shift_0", "shift_-12"):
            (output/folder).mkdir(exist_ok=True)
            (output/folder/f"{v}.pt").touch()

    proc = Mock()
    ns = dict(ENV={}, WORK=tmp_path, REPO=Path(__file__).parents[1], REV="test",
              torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: gpu_count)))
    exec(setup[:setup.index("REV =")], ns)
    ns["subprocess"] = proc
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kwargs: str(tmp_path / "cache"))
    exec(inputs.replace("Path('/kaggle/input')", "WORK/'input'"), ns)
    exec(prep, ns)
    exec(training, ns)
    jobs = {}
    for call in proc.run.call_args_list[1:]:
        args, = call.args
        assert call.kwargs["check"] and str(root.parent) in args
        name = args[args.index("--split" if "--split" in args else "--variant")+1]
        assert args[3] == ("polytranscribe.prepare_mix_bass" if name in ("train","val")
                           else "polytranscribe.mix_bass")
        jobs[name] = call.kwargs["env"]["CUDA_VISIBLE_DEVICES"]
    assert jobs == dict(train="0", val=str(1 % gpu_count), shared_plain="0", shared_gated=str(1 % gpu_count))
    exec(summary, ns)
    data = read_json(output/"summary.json")
    assert data["complete"] and data["test"] is None and len(data["models"]) == 2
    assert data["models"]["shared_plain"]["parent_epoch"] == 9
    (output/"shift_-12/shared_gated.pt").unlink()
    with pytest.raises(FileNotFoundError):
        exec(summary, ns)
