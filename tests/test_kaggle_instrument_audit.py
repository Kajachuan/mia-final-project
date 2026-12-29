"""Check the exported Kaggle workflow without external sessions or downloads."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from polytranscribe import audit_instruments, diagnose_full


@pytest.mark.parametrize("devices", [1, 2])
def test_joint_notebook(tmp_path, monkeypatch, devices):
    repo = Path(__file__).parents[1]
    path = repo / "kaggle/auditoria_guitarra_piano.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    for cell in cells:
        compile(cell, str(path), "exec")
    setup, mounts, run, report = cells
    assert "7243ffb5a1a9fae59baee97c8335b23015b32b63" in setup
    assert "tests/test_instrument_audit.py" in setup
    src = tmp_path / "input"
    slakh = src / "datasets/alonhaviv/slakh2100/slakh2100_flac_redux"
    (slakh/"validation").mkdir(parents=True)
    root = src/"notebooks/kajachuan/mia-slakh-reanudacion-731/runs_five"
    root.mkdir(parents=True)
    for v, epoch, score in [("shared_gated", 12, .3775351751841588), ("shared_plain", 9, .3751266822848251)]:
        (root/f"{v}.pt").touch()
        (root/f"diagnostico_{v}.json").touch()
        diagnose_full.write_json(root/f"{v}.json", dict(best_epoch=epoch, validation_macro_note_f1=score,
                                                      test=None))
    monkeypatch.setattr(diagnose_full, "inputs", lambda *args: {"guitar": range(270)})
    row = dict(onsets=dict(f1=.45), strata=dict(all=dict(bad_end_rate=.55, missed_found_in_other=1)))
    output = dict(complete=True, clips=270, test=None, reproduced=True,
                  models={"shared_plain": {"guitar": {"all": {"refined": row}}}})
    done = Mock(return_value=output)
    monkeypatch.setattr(audit_instruments, "finish", done)
    ns = dict(ENV={}, WORK=tmp_path, REPO=repo, TEMP=tmp_path, REV="test",
              torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: devices)))
    exec(setup[:setup.index("REV =")], ns)
    ns["subprocess"] = proc = Mock()
    exec(mounts.replace("Path('/kaggle/input')", "WORK/'input'"), ns)
    exec(run, ns)
    workers = set()
    for call in proc.run.call_args_list[1:]:
        args, = call.args
        assert "polytranscribe.audit_instruments" in args and call.kwargs["check"]
        assert str(root.parent) in args and str(slakh) in args
        assert args[args.index("--workers")+1] == str(devices)
        shard = args[args.index("--shard")+1]
        assert call.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == shard
        workers.add(int(shard))
    assert workers == set(range(devices)) and proc.run.call_count == devices+1
    exec(report, ns)
    done.assert_called_once_with(root.parent, slakh, tmp_path/"results", tmp_path/"instrument_audit", "test")
    output["clips"] = 269
    with pytest.raises(RuntimeError):
        exec(report, ns)
