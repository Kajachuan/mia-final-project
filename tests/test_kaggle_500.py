import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("gpus", [1, 2])
@pytest.mark.parametrize("combined", [False, True])
def test_job_commands_and_device_assignment(tmp_path, monkeypatch, gpus, combined):
    filename = "entrenamiento_combinado_500x20.ipynb" if combined else "entrenamiento_500x20.ipynb"
    notebook = Path(__file__).resolve().parents[1] / "kaggle" / filename
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for cell in code:
        compile(cell, str(notebook), "exec")
    prepare = next(s for s in code if "polytranscribe.prepare_mixtures" in s)
    assert ("'--combined'" in prepare) == combined
    assert ("combined=True" in prepare) == combined
    assert ("combined=True" in next(s for s in code if "def compatible_resume" in s)) == combined
    settings = next(s for s in code if "MAX_SLAKH_TRACKS = " in s)
    settings = settings[settings.index("MAX_SLAKH_TRACKS = "):settings.index("WORK = ")]
    job = next(s for s in code if "def run_job(" in s)
    commands = {}

    def fake_run(command, check, env):
        def flag(key):
            return command[command.index(key)+1]
        name = flag("--variant")
        commands[name] = env["CUDA_VISIBLE_DEVICES"]
        assert check and "--validation-only" in command
        assert flag("--epochs") == "20" and flag("--patience") == ("5" if combined else "0")
        assert ("--combined" in command) == (combined and name.startswith("shared"))
        if name.startswith("shared"):
            assert flag("--steps-per-stem") == "700" and "--calibrate" in command
        status = Path(flag("--output")) / f"{name}_status.json"
        status.write_text(json.dumps(dict(status="complete")))

    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    ns = dict(DATA_READY=True, CHECKED=True, STARTED=time.monotonic(), RUNS=tmp_path,
              previous=None, AUX_CACHE=tmp_path, CACHES=dict(guitar=tmp_path, drums=tmp_path),
              os=os, sys=sys, json=json, time=time, subprocess=SimpleNamespace(run=fake_run))
    exec(settings, ns)
    assert ns["MAX_SLAKH_TRACKS"] == 500
    exec(job, ns)
    assert commands == {"shared_plain": str(gpus-1), "shared_gated": "0", "advanced": "0"}
