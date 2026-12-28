"""Exercise the exported notebook with synthetic Kaggle mounts on CPU."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from polytranscribe import diagnose_full, mix_bass, train_bass_verifier as pilot
from polytranscribe.diagnose_full import read_json, write_json


@pytest.mark.parametrize("gpu_count", [1, 2])
@pytest.mark.parametrize("instruments", [False, True])
def test_notebook(tmp_path, monkeypatch, gpu_count, instruments):
    repo = Path(__file__).parents[1]
    pilot_name = "instrumentos" if instruments else "verificador"
    file = repo/f"kaggle/piloto_bajo_{pilot_name}.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(file.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    for cell in cells:
        compile(cell, str(file), "exec")
    setup, inputs, prep, training, summary = cells
    if instruments:
        assert "624a0e41adac726c43501d71f9c9ec80e4b8f648" in setup
        assert "tests/test_bass_instruments.py" in setup
    else:
        assert "385d4b1f5dd7704c8a2651b61029138a5884f9d2" in setup
    assert "tests/test_bass_verifier.py" in setup
    src = tmp_path/"input"
    (src/"slakh2100/slakh2100_flac_redux/validation").mkdir(parents=True)
    root = src/"notebooks/kajachuan/mia-slakh-reanudacion-731/runs_five"
    root.mkdir(parents=True)
    mix = src/"notebooks/kajachuan/mia-bajo-agudo-piloto-2-mezcla/mix_bass"
    mix.mkdir(parents=True)
    write_json(mix/"summary.json", dict(complete=True, revision=pilot.REVISION, test=None))
    output = tmp_path/("bass_instruments" if instruments else "verify_bass")
    output.mkdir()
    cache = tmp_path/"cache"
    cache.mkdir()
    for split in ("train","val"):
        write_json(output/f"{split}.json", dict(summary=dict(main=dict(high=351), stress=dict(high=101)),
                   instrument_maps=list(pilot.INSTRUMENTS), tracks={split:{}}))
        for stem in pilot.INSTRUMENTS:
            (cache/f"{split}_{stem}.npy").touch()
    monkeypatch.setattr(diagnose_full, "inputs", lambda *a: dict(bass=range(270)))
    monkeypatch.setattr(diagnose_full.Frozen, "load", Mock())
    head = Mock()
    monkeypatch.setattr(pilot, "attach", head)
    groups = {k:[k+"_clip"] for k in ("main","stress","extended","controls","isolated")}
    tr = {f"train_Track{i}": dict(song=f"train_Track{i}", high=i%2) for i in range(20)}
    monkeypatch.setattr(mix_bass, "check_plan", lambda *a: (tr,groups))
    panels = {k:dict(by_track={k+"_clip":{}},reviewed=dict(high=dict(tp=0,fp=3),overall=dict(f1=.7)))
              for k in groups}
    for v, ep, score in [("shared_gated",12,.3775351751841588),("shared_plain",9,.3751266822848251)]:
        (root/f"{v}.pt").touch()
        (root/f"diagnostico_{v}.json").touch()
        write_json(root/f"{v}.json",dict(best_epoch=ep,validation_macro_note_f1=score,test=None))
        write_json(mix/f"{v}.json",dict(arms={"0":{},"-12":{}}))
        write_json(output/f"{v}.json",dict(complete=True,variant=v,parent_epoch=ep,proposal_cut=.5,
            verifier_version=pilot.INSTRUMENT_VERSION if instruments else pilot.VERSION,
            control_fit={},control_calibration=[],control_threshold=.4,without_instruments=panels,
            parent_version=388183090,proposal_version=389077358,test=None,threshold=.8,
            calibration=[],fit={},folds=pilot.split_songs(tr),proposal_audit={"0":{},"-12":{}},
            selected="baseline",baseline=panels,proposed=panels,verified=panels,
            verified_audit={k:dict(fp=3) for k in groups}))
        for name in ("selected","candidate"):
            (output/name).mkdir(exist_ok=True)
            (output/name/f"{v}.pt").touch()
    proc = Mock()
    ns = dict(ENV={}, WORK=tmp_path, REPO=repo, REV="test",
              torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: gpu_count),device=str))
    exec(setup[:setup.index("REV =")],ns)
    ns["subprocess"] = proc
    monkeypatch.setattr("tempfile.mkdtemp",lambda **kw:str(tmp_path/"cache"))
    exec(inputs.replace("Path('/kaggle/input')","WORK/'input'"),ns)
    assert head.call_count == 4
    exec(prep,ns)
    exec(training,ns)
    jobs = {}
    for call in proc.run.call_args_list[1:]:
        args, = call.args
        assert call.kwargs["check"] and str(root.parent) in args and "--slakh" in args
        assert ("--instruments" in args) == instruments
        if "--variant" in args:
            assert args[3] == "polytranscribe.train_bass_verifier" and str(mix) in args
        name = args[args.index("--split" if "--split" in args else "--variant")+1]
        jobs[name] = call.kwargs["env"]["CUDA_VISIBLE_DEVICES"]
    assert jobs == dict(train="0",val=str(1%gpu_count),shared_plain="0",shared_gated=str(1%gpu_count))
    exec(summary,ns)
    result = read_json(output/"summary.json")
    assert result["complete"] and result["test"] is None and len(result["models"]) == 2
    if instruments:
        assert result["verifier_version"] == pilot.INSTRUMENT_VERSION
        for record in result["models"].values():
            assert set(record["without_instruments"]) == set(groups)
        (cache/"val_guitar.npy").unlink()
        with pytest.raises(FileNotFoundError, match="guitar"):
            exec(prep,ns)
    (output/"candidate/shared_gated.pt").unlink()
    with pytest.raises(FileNotFoundError):
        exec(summary,ns)
