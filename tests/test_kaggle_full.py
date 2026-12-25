import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from polytranscribe.prepare_mixtures import make_spec


@pytest.fixture
def code():
    base = Path(__file__).resolve().parents[1] / "kaggle"
    programs = {}
    for name in ("diagnostico_plain_500x20", "entrenamiento_slakh_completo"):
        notebook = base / f"{name}.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        programs = {i: "".join(c["source"]) for i, c in enumerate(cells) if c["cell_type"] == "code"}
        for cell in programs.values():
            compile(cell, str(notebook), "exec")
    assert re.search(r"^REV = '[0-9a-f]{40}'$", programs[1], re.MULTILINE)
    return programs


def settings(code):
    return code[4][code[4].index("MAX_SLAKH_TRACKS = "):code[4].index("WORK = ")]


def test_preparation_uses_only_matching_instrumental_cache(tmp_path, code):
    root = tmp_path / "slakh"
    inputs = tmp_path / "input"
    baseline = inputs / "small"
    vocal = baseline / "aux/vocadito"
    vocal.mkdir(parents=True)
    (vocal / "vocadito_metadata.csv").touch()
    cache = inputs / "medium/mixed_cache"
    cache.mkdir(parents=True)
    (cache.parent / "runs_five").mkdir()
    report = {"validation_macro_note_f1": 0.37686524233319485}
    (cache.parent/"runs_five/shared_plain.json").write_text(json.dumps(report))
    commands = []
    for seconds in (20, 10):
        spec = make_spec(root, 500, seconds, combined=True)
        (cache/"mix_spec.json").write_text(json.dumps(spec))
        ns = dict(WORK=tmp_path, Path=Path, SLAKH_ROOT=root, VOCADITO_ROOT=None,
                  BASELINE_OUTPUT=baseline, previous=None, STARTED=time.monotonic(),
                  json=json, time=time, sys=sys, inputs=inputs,
                  subprocess=SimpleNamespace(run=lambda cmd, check: commands.append(cmd)))
        exec(settings(code), ns)
        exec(code[6].replace("Path('/kaggle/input')", "inputs"), ns)
        cmd = commands[-1]
        assert cmd[cmd.index("--max-slakh-tracks")+1] == "0"
        assert "--combined" in cmd and "--resume-root" not in cmd
        assert ("--slakh-cache" in cmd) == (seconds == 20)
        assert not ns["DATA_READY"]


@pytest.mark.parametrize("gpus", [1, 2])
def test_full_jobs_and_resume(tmp_path, code, monkeypatch, gpus):
    calls = {}
    checks = {}

    def fake_run(command, check, env):
        def flag(key):
            return command[command.index(key)+1]
        gpu = env["CUDA_VISIBLE_DEVICES"]
        if command[2] == "polytranscribe.validate_five":
            name = Path(flag("--checkpoint")).stem
            assert Path(flag("--output")).name == f"diagnostico_{name}.json"
            checks[name] = gpu
            return
        name = flag("--variant")
        assert name not in calls
        calls[name] = gpu
        assert check and "--validation-only" in command
        assert flag("--epochs") == "20" and flag("--min-epochs") == "15"
        assert flag("--patience") == "5" and flag("--checkpoint-every") == "100"
        if name.startswith("shared"):
            assert flag("--steps-per-stem") == "2256"
            assert "--calibrate" in command and "--combined" in command
        output = Path(flag("--output"))
        (output/f"{name}_status.json").write_text(json.dumps(dict(status="complete")))

    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    ns = dict(DATA_READY=True, CHECKED=True, STARTED=time.monotonic(), RUNS=tmp_path,
              AUX_CACHE=tmp_path, CACHES=dict(guitar=tmp_path, drums=tmp_path),
              os=os, sys=sys, json=json, time=time, STEPS_PER_STEM=2256,
              subprocess=SimpleNamespace(run=fake_run))
    exec(settings(code), ns)
    exec(code[10], ns)
    assert calls.pop("advanced") in {str(i) for i in range(gpus)}
    assert calls == {"shared_plain": "0", "shared_gated": str(gpus-1)}
    ns.update(reports=dict.fromkeys(ns["JOBS"]), VOCADITO_ROOT=tmp_path, SLAKH_ROOT=tmp_path,
              MIXED_CACHE=tmp_path)
    exec(code[13].split("for variant in diagnosed:")[0], ns)
    assert checks == calls
    ns["compatible_resume"] = lambda path, variant: True
    assert ns["run_job"]("shared_plain", 0)
    (tmp_path/"shared_plain_status.json").write_text('{"status":"paused"}')
    ns["subprocess"] = SimpleNamespace(run=lambda cmd, **kw: checks.update(resume=cmd))
    assert not ns["run_job"]("shared_plain", 0)
    assert checks["resume"][-2:] == ["--resume", str(tmp_path/"shared_plain_last.pt")]
    ns["deadline"] = time.monotonic()
    assert not ns["run_job"]("shared_gated", 0)
