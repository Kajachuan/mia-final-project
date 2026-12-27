from pathlib import Path
import re

import pytest

from polytranscribe.diagnose_full import read_json, write_json


def notebook_cells():
    path = Path(__file__).resolve().parents[1] / "kaggle/diagnostico_slakh_completo.ipynb"
    cells = ["".join(c["source"]) for c in read_json(path)["cells"] if c["cell_type"] == "code"]
    for c in cells:
        compile(c, str(path), "exec")
    return cells


def test_input_resolution_and_sealed_jobs(tmp_path):
    setup, source, jobs, summary = notebook_cells()
    assert re.search(r"^REV = '[0-9a-f]{40}'$", setup, re.M)
    ns = {"INPUTS": tmp_path}
    exec(source[source.index("def attached"):source.index("PREVIOUS =")], ns)
    find = ns["attached"]
    with pytest.raises(FileNotFoundError):
        find("full", "runs_five/shared_gated.pt")
    for root in (tmp_path / "notebooks/kajachuan/full", tmp_path / "second/2"):
        (root / "runs_five").mkdir(parents=True)
        (root / "runs_five/shared_gated.pt").touch()
        assert find("full" if root.name == "full" else "second", "runs_five/shared_gated.pt") == root
    assert "polytranscribe.diagnose_full" in jobs and "polytranscribe.train" not in jobs
    assert "bass_voice" in jobs and "instruments" in jobs


def test_report_checks_reference_totals(tmp_path):
    script = notebook_cells()[-1]
    epochs = {"shared_plain": 9, "shared_gated": 12}
    common = dict(test=None, epochs=epochs)

    def panel(n):
        return {k: dict(high=dict(tp=0, fp=0, fn=n), overall=dict(f1=.7), high_onset=dict(f1=0))
                for k in ("baseline", "half_speed", "guarded")}

    low = dict(original_reference=panel(403), reviewed_reference=panel(351),
               paired_estimated=panel(351), paired_isolated=dict(baseline=panel(351)["baseline"]),
               negative_clips=258, negative_fp=dict.fromkeys(panel(0), 0), paired_clips=13,
               activation=dict.fromkeys(("baseline", "half_speed", "isolated"), dict(high=351)))
    voice = dict(instrumental=dict(clips=270), expanded={str(x): dict(
        mixes=32, after=dict(f1=.4), blocked=0) for x in (0, -6, -12, -18)})
    instruments = dict(clips=270, si_sdr_db=dict(median_paired_delta=.2),
                       scores={arm: dict.fromkeys(epochs, dict(f1=.2))
                               for arm in ("baseline", "refined")})
    write_json(tmp_path / "bass.json", dict(**common, clips=270, source_audit={}, levels={},
                                             results=dict.fromkeys(epochs, low)))
    extra = dict(**common, results=dict.fromkeys(epochs, panel(101)), crops=list(range(10)),
                 reviewed_results=dict.fromkeys(epochs, panel(90)))
    write_json(tmp_path / "bass_stress.json", extra)
    write_json(tmp_path / "vocals.json", dict(**common, unique_recordings=4, mixes=144,
                                               results=dict.fromkeys(epochs, voice)))
    write_json(tmp_path / "instruments.json", dict(**common, guitar=instruments, piano=instruments))
    ns = dict(OUTPUT=tmp_path, REV="fixture", read_json=read_json, write_json=write_json)
    exec(script, ns)
    report = read_json(tmp_path / "summary.json")
    assert report["complete"] and report["test"] is None
    assert report["models"]["shared_gated"]["bass"]["aislada"]["baseline"]["high"]["fn"] == 351
    extra["results"]["shared_plain"]["guarded"]["high"]["fn"] = 50
    write_json(tmp_path / "bass_stress.json", extra)
    with pytest.raises(ValueError):
        exec(script, ns)
