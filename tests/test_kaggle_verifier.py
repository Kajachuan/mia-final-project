"""Execute the exported notebook orchestration without using Kaggle resources."""
import json
from pathlib import Path
import re
from unittest.mock import Mock

import pytest

from polytranscribe import verifier_pilot as pilot, verifier_report


def test_notebook_freezes_plan_and_uses_two_devices_in_order(tmp_path, monkeypatch):
    repo = Path(__file__).parents[1]
    path = repo / "kaggle/piloto_verificador_conjunto.ipynb"
    nb = json.loads(path.read_text(encoding="utf8"))
    setup, mounts, run, final = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    compile(setup, str(path), "exec")
    assert re.search(r"REV = '[0-9a-f]{40}'", setup)
    assert "torch.cuda.device_count() != 2" in setup
    assert "tests/test_joint_verifier.py" in setup and "6010b1a8928c24c74a1fdc89b3b3343a388342e4" in setup
    inputs = tmp_path / "input"
    slakh = inputs / "datasets/alonhaviv/slakh2100/slakh2100_flac_redux"
    (slakh / "validation").mkdir(parents=True)
    previous = inputs / "notebooks/kajachuan/mia-slakh-reanudacion-731"
    runs = previous / "runs_five"
    runs.mkdir(parents=True)
    (runs / "shared_gated.pt").touch()
    offsets = inputs / "notebooks/kajachuan/mia-piloto-finales-de-guitarra-y-piano/offset_pilot"
    offsets.mkdir(parents=True)
    (offsets/"guitar.pt").touch()
    joint = inputs / "notebooks/kajachuan/mia-detector-conjunto-de-guitarra-y-piano/joint_pilot"
    joint.mkdir(parents=True)
    (joint/"joint.pt").touch()
    report = runs / "shared_gated.json"
    pilot.write_json(report, dict(best_epoch=12, validation_macro_note_f1=.3775351751841588, test=None))
    make = Mock(return_value={"fit": range(420), "development": range(80), "validation": range(270)})
    done = Mock(return_value=dict(complete=True, clips=270, test=None, instruments={}, cuts={}, development_feasible={}, reproduced=True, differences=[]))
    monkeypatch.setattr(pilot, "setup", make)
    monkeypatch.setattr(verifier_report, "finish", done)
    ns = dict(ENV={}, WORK=tmp_path, TEMP=tmp_path, REPO=repo, REV="revision")
    exec(setup[:setup.index("REV =")], ns)
    ns["subprocess"] = proc = Mock()
    mounts = mounts.replace("Path('/kaggle/input')", "WORK/'input'")
    exec(mounts, ns)
    make.assert_called_once_with(previous, offsets, joint, slakh, tmp_path/"verifier_pilot", "revision")
    exec(run, ns)
    stages = []
    for call in proc.run.call_args_list[1:]:
        args, = call.args
        assert "polytranscribe.verifier_pilot" in args and call.kwargs["check"]
        assert str(joint) in args and str(offsets) in args and str(previous) in args and str(slakh) in args
        gpu = args[args.index("--shard")+1]
        assert call.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == gpu
        stages.append((args[args.index("--stage")+1], gpu))
    assert len(stages) == 6
    for i, stage in enumerate(("prepare", "fit", "validate")):
        assert set(stages[2*i:2*i+2]) == {(stage, "0"), (stage, "1")}
    exec(final, ns)
    done.assert_called_once_with(tmp_path/"frames", tmp_path/"verifier_pilot", joint)
    pilot.write_json(report, dict(best_epoch=9, validation_macro_note_f1=.3775351751841588, test=None))
    with pytest.raises(ValueError, match="incompatible"):
        exec(mounts, ns)
