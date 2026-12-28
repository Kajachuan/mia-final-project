"""Exercise the pilot notebook on mock Kaggle mounts without downloading any data."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from polytranscribe import diagnose_full, mix_bass
from polytranscribe.diagnose_full import read_json, write_json
from polytranscribe.train_multitrack_bass import split_songs


@pytest.mark.parametrize("devices", [1, 2])
def test_pilot_notebook(tmp_path, devices, monkeypatch):
    repo = Path(__file__).parents[1]
    file = repo/"kaggle/piloto_bajo_multipista.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(file.read_text(encoding="utf8"))["cells"]
             if c["cell_type"] == "code"]
    for cell in cells:
        compile(cell, str(file), "exec")
    setup, inputs, prep, training, summary = cells
    assert "e083d544f7f693b67c4bd66004a0e009052aef62" in setup
    assert "tests/test_multitrack_bass.py" in setup
    src = tmp_path/"input"
    (src/"slakh2100/slakh2100_flac_redux/validation").mkdir(parents=True)
    root = src/"notebooks/kajachuan/mia-slakh-reanudacion-731/runs_five"
    root.mkdir(parents=True)
    out = tmp_path/"multitrack_bass"
    out.mkdir()
    for split in ("train", "val"):
        write_json(out/f"{split}.json", dict(summary=dict(main=dict(high=351), stress=dict(high=101))))
    monkeypatch.setattr(diagnose_full, "inputs", lambda *a: dict(bass=range(270)))
    groups = {k: [k+"_clip"] for k in ("main", "stress", "extended", "controls")}
    tr = {f"train_Track{i}": dict(song=f"train_Track{i}", high=i%2, clean_target=bool(i%2))
          for i in range(20)}
    plan = Mock(return_value=(tr, groups))
    monkeypatch.setattr(mix_bass, "check_plan", plan)
    panels = {k: dict(by_track={k+"_clip": {}}, attack_05={}, negatives=dict(fp=0),
                      reviewed=dict(high=dict(tp=0), overall=dict(f1=.7))) for k in groups}
    for v, epoch, score in [("shared_gated", 12, .3775351751841588), ("shared_plain", 9, .3751266822848251)]:
        (root/f"{v}.pt").touch()
        (root/f"diagnostico_{v}.json").touch()
        write_json(root/f"{v}.json", dict(best_epoch=epoch, validation_macro_note_f1=score, test=None))
        write_json(out/f"{v}.json", dict(complete=True, variant=v, parent_epoch=epoch, best={},
                   parent_version=388183090, test=None, folds=split_songs(tr), candidate_epoch=2,
                   selected_epoch=0, baseline=panels, candidate=panels, clean_targets=8))
        for folder in ("selected", "candidate"):
            (out/folder).mkdir(exist_ok=True)
            (out/folder/f"{v}.pt").touch()
    ns = dict(ENV={}, WORK=tmp_path, TEMP=tmp_path, REPO=repo, REV="test",
              torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: devices)))
    exec(setup[:setup.index("REV =")], ns)
    ns["subprocess"] = proc = Mock()
    exec(inputs.replace("Path('/kaggle/input')", "WORK/'input'"), ns)
    exec(prep, ns)
    plan.assert_called_once_with(out, multitrack=True)
    exec(training, ns)
    jobs = {}
    for call in proc.run.call_args_list[1:]:
        args, = call.args
        assert call.kwargs["check"] and str(root.parent) in args
        if "--split" in args:
            assert "--multitrack" in args and "--slakh" in args
            job = args[args.index("--split")+1]
        else:
            assert "polytranscribe.train_multitrack_bass" in args
            job = args[args.index("--variant")+1]
        jobs[job] = int(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"])
    assert jobs == dict(train=0, val=1%devices, shared_plain=0, shared_gated=1%devices)
    exec(summary, ns)
    result = read_json(out/"summary.json")
    assert result["complete"] and result["test"] is None
    assert set(result["models"]) == {"shared_plain", "shared_gated"}
