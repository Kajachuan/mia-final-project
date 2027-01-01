"""Execute the exported notebook orchestration without using Kaggle resources."""
import json
from pathlib import Path
import re
from unittest.mock import Mock

import pytest

from polytranscribe import sustain_pilot as pilot


def test_notebook_freezes_plan_and_uses_two_devices_in_order(tmp_path, monkeypatch):
    repo = Path(__file__).parents[1]
    path = repo / "kaggle/piloto_duracion_conjunta.ipynb"
    nb = json.loads(path.read_text(encoding="utf8"))
    setup, mounts, run, final = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    compile(setup, str(path), "exec")
    assert re.search(r"REV = '[0-9a-f]{40}'", setup)
    assert "torch.cuda.device_count() != 2" in setup
    assert "tests/test_sustain_pilot.py" in setup and "b3a0358924452a5340bae923872a91184eca9739" in setup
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
    verifier = inputs / "notebooks/kajachuan/mia-verificador-conjunto-de-guitarra-y-piano/verifier_pilot"
    verifier.mkdir(parents=True)
    (verifier/"verified.pt").touch()
    unison = inputs / "notebooks/kajachuan/mia-unisonos-y-repeticiones-de-guitarra-y-piano/unison_pilot"
    unison.mkdir(parents=True)
    (unison/"decisions.json").touch()
    report = runs / "shared_gated.json"
    pilot.write_json(report, dict(best_epoch=12, validation_macro_note_f1=.3775351751841588, test=None))
    make = Mock(return_value={"development": range(80), "validation": range(270)})
    done = Mock(side_effect=[dict(complete=True, clips=n, test=None, instruments={}, checks={},
                                  panel=label, reproduced=True, differences=[])
                             for n,label in ((270,"validation"),(80,"transfer"))])
    monkeypatch.setattr(pilot, "setup", make)
    monkeypatch.setattr(pilot, "finish", done)
    frozen = Mock(return_value={})
    monkeypatch.setattr(pilot, "freeze", frozen)
    ns = dict(ENV={}, WORK=tmp_path, TEMP=tmp_path, REPO=repo, REV="revision")
    exec(setup[:setup.index("REV =")], ns)
    ns["subprocess"] = proc = Mock()
    mounts = mounts.replace("Path('/kaggle/input')", "WORK/'input'")
    exec(mounts, ns)
    make.assert_called_once_with(previous, offsets, joint, verifier, unison, slakh, tmp_path/"sustain_pilot", "revision")
    exec(run, ns)
    exec(final, ns)
    stages = []
    for call in proc.run.call_args_list[1:]:
        args, = call.args
        assert "polytranscribe.sustain_pilot" in args and call.kwargs["check"]
        assert str(verifier) in args and str(joint) in args and str(offsets) in args and str(previous) in args and str(slakh) in args
        gpu = args[args.index("--shard")+1]
        assert call.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == gpu
        stages.append((args[args.index("--stage")+1], gpu))
    assert len(stages) == 8
    for i, stage in enumerate(("prepare", "calibrate", "validate", "transfer")):
        assert set(stages[2*i:2*i+2]) == {(stage, "0"), (stage, "1")}
    frozen.assert_called_once_with(tmp_path/"sustain_pilot")
    assert run.index("freeze(OUTPUT)") < run.index("run_stage('validate')")
    assert done.call_count == 2
    done.assert_any_call(tmp_path/"frames", tmp_path/"sustain_pilot", unison)
    done.assert_called_with(tmp_path/"frames", tmp_path/"sustain_pilot", unison, transfer=True)
    pilot.write_json(report, dict(best_epoch=9, validation_macro_note_f1=.3775351751841588, test=None))
    with pytest.raises(ValueError, match="incompatible"):
        exec(mounts, ns)
