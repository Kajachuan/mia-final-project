"""Check the pinned read-only Kaggle audit and its two independent shards."""
import json
from pathlib import Path
import re
from types import SimpleNamespace


def test_audit_notebook(tmp_path):
    path = Path(__file__).parents[1] / "kaggle/auditoria_bajo_polifonia.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 4
    for cell in code:
        compile(cell, str(path), "exec")
    assert re.search(r"REV = '[0-9a-f]{40}'", code[0])
    assert "mia-bajo-agudo-piloto-4-guitarra-y-piano" in code[1]
    assert "mia-slakh-reanudacion-731" in code[1]
    assert "pilot_reproduced" in code[3] and "3708" in code[3]
    calls = []
    def launch(args, check, env):
        assert check and args[3] == "polytranscribe.audit_bass_polyphony"
        assert args[args.index("--index")+1] == env["CUDA_VISIBLE_DEVICES"]
        calls.append(env["CUDA_VISIBLE_DEVICES"])

    from concurrent.futures import ThreadPoolExecutor
    scope = dict(ThreadPoolExecutor=ThreadPoolExecutor, subprocess=SimpleNamespace(run=launch),
                 sys=SimpleNamespace(executable="python"), JOBS=list(range(394)), ENV={},
                 PREVIOUS=tmp_path, SLAKH=tmp_path, FOUR=tmp_path, CACHE=tmp_path, workers=2)
    exec(code[2], scope)
    assert sorted(calls) == ["0", "1"]
