import json

import numpy as np
import soundfile as sf
import torch
import yaml

from polytranscribe import prepare_five, prepare_mixtures, validate_five
from polytranscribe.features import FEATURE_VERSION
from polytranscribe.model import build_transcriber
from polytranscribe.infer import write_midi
from polytranscribe.stems import config_for_stem


def test_mixture_cache_uses_demucs_estimates_and_can_resume(tmp_path, monkeypatch):
    slakh = tmp_path / "slakh"
    for split in ("train", "validation", "test"):
        track = slakh / split / f"Track_{split}"
        (track / "MIDI").mkdir(parents=True)
        (track / "stems").mkdir()
        sf.write(track / "mix.wav", np.full(6615, 0.1, dtype=np.float32), 22050)
        metadata = {"midi_dir": "MIDI", "stems": {}}
        for index, (stem, pitch) in enumerate(
                (("Guitar", 40), ("Bass", 36), ("Piano", 60), ("Drums", 36)), 1):
            source = f"S{index:02d}"
            sf.write(track / "stems" / f"{source}.wav", np.full(6615, .1, np.float32), 22050)
            write_midi([(0.05, 0.20, pitch)], track / "MIDI" / f"{source}.mid")
            metadata["stems"][source] = {"inst_class": stem, "is_drum": stem == "Drums"}
        (track / "metadata.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    vocals = tmp_path / "vocadito"
    vocals.mkdir()
    for index in range(1, 41):
        name = f"vocadito_{index}"
        sf.write(vocals / f"{name}.wav", np.full(4410, 0.1, dtype=np.float32), 22050)
        (vocals / f"{name}_notesA1.csv").write_text("0.05,440.0,0.1\n", encoding="utf-8")
    calls = []

    class FakeSeparator:
        samplerate = 22050

        def eval(self):
            return self

    def fake_separate(model, waveform, rate, device):
        calls.append((len(waveform), rate))
        source = torch.from_numpy(waveform.T.copy())
        return {stem: source for stem in ("vocals", "drums", "bass", "other", "guitar", "piano")}

    def fake_pitch(audio, cfg, device):
        return np.zeros((10, cfg.pitches, 32), dtype=np.float16)

    def fake_drums(audio, cfg, device):
        return np.zeros((1, cfg.n_mels, 32), dtype=np.float16)

    monkeypatch.setattr(prepare_mixtures, "separate_waveform", fake_separate)
    monkeypatch.setattr(prepare_five, "pitch_features", fake_pitch)
    monkeypatch.setattr(prepare_five, "drum_features", fake_drums)
    output = tmp_path / "mixed"
    prepare_mixtures.prepare(slakh, vocals, output, 0, 0.3,
                             separator=FakeSeparator(), device=torch.device("cpu"))
    assert len(calls) == 43  # three Slakh mixes and 40 vocal plus accompaniment mixes
    for stem in ("vocals", "bass", "guitar", "piano", "drums"):
        manifest = json.loads((output / stem / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["input_domain"] == "demucs_estimate_from_mix"
        assert all(manifest["counts"][split] > 0 for split in ("train", "val", "test"))
    with np.load(output / "guitar" / "train_Track_train.npz") as archive:
        assert archive["x"].shape[0] == 10
        assert archive["events"][0, 2] == config_for_stem("guitar").midi_min
    with np.load(output / "vocals" / "train_vocadito_1.npz") as archive:
        assert archive["events"][0, 2] == 69
    info = json.loads((output / "vocals" / "manifest.json").read_text())
    assert info["counts"] == {"train": 33, "val": 5, "test": 5}
    assert not info["vocal_evidence"]["train_vocadito_1"]["instrumental"]
    assert info["vocal_evidence"]["val_Track_validation"]["instrumental"]
    with np.load(output / "vocals" / "train_Track_train.npz") as archive:
        assert not archive["y"].any() and not archive["onset"].any()
        assert archive["events"].shape == (0, 3) and "vocal_db" in archive
    continued = tmp_path / "continued"
    prepare_mixtures.prepare(slakh, vocals, continued, 0, 0.3, resume_root=output,
                             separator=FakeSeparator(), device=torch.device("cpu"))
    assert len(calls) == 43
    assert json.loads((continued / "vocals" / "manifest.json").read_text()) == info
    assert (continued / "piano" / "test_Track_test.npz").is_file()
    paused = tmp_path / "paused"
    prepare_mixtures.prepare(slakh, vocals, paused, 0, 0.3,
                             separator=FakeSeparator(), device=torch.device("cpu"),
                             max_runtime_minutes=1e-9)
    assert json.loads((paused / "mix_status.json").read_text())["status"] == "paused"
    prepare_mixtures.prepare(slakh, vocals, paused, 0, 0.3, resume_root=output,
                             separator=FakeSeparator(), device=torch.device("cpu"))
    assert json.loads((paused / "mix_status.json").read_text())["status"] == "complete"

    mixed = tmp_path / "combined"
    monkeypatch.setattr(prepare_five, "pitch_features", lambda *a: fake_pitch(*a) + 1)
    prepare_mixtures.prepare(slakh, vocals, mixed, 500, .3, separator=FakeSeparator(),
                             device=torch.device("cpu"), combined=True)
    assert not prepare_mixtures.compatible_spec(mixed, prepare_mixtures.make_spec(slakh, 500, .3))
    for stem in ("guitar", "piano"):
        manifest = json.loads((mixed / stem / "manifest.json").read_text())
        assert manifest["isolated_train"] == ["train_Track_train"]
        assert [p.name for p in (mixed/stem/"isolated").iterdir()] == ["train_Track_train.npz"]
    assert not (mixed/"bass"/"isolated").exists()
    full = tmp_path / "full"
    before = len(calls)
    prepare_mixtures.prepare(slakh, vocals, full, 0, .3, separator=FakeSeparator(),
                             device=torch.device("cpu"), combined=True, slakh_cache=mixed)
    assert len(calls) == before + 40  # Recompute vocal mixtures, reuse only Slakh.
    assert (full/"guitar"/"isolated"/"train_Track_train.npz").is_file()
    assert prepare_mixtures.compatible_spec(full, prepare_mixtures.make_spec(slakh, 0, .3,
                                                                          combined=True))
    monkeypatch.setattr(prepare_five, "pitch_features", fake_pitch)

    # Exercise the diagnostics with the same cache, including old checkpoint defaults.
    monkeypatch.setattr(validate_five, "pitch_features", fake_pitch)
    monkeypatch.setattr(validate_five, "separate_waveform", fake_separate)
    monkeypatch.setattr(validate_five, "get_model", lambda name: FakeSeparator())
    stems = ("guitar", "piano", "bass", "vocals")
    model = build_transcriber("pitched", "shared_gated", 43)
    weights = dict(variant="shared_gated", stem="shared", epoch=1, model=model.state_dict(),
                   configs={s: config_for_stem(s).to_dict() for s in stems},
                   thresholds=dict.fromkeys(stems, .65), feature_version=FEATURE_VERSION)
    checkpoint = tmp_path / "shared_gated.pt"
    torch.save(weights, checkpoint)
    report = validate_five.run(slakh, vocals, output, checkpoint, tmp_path / "compare.json", True)
    assert report["test"] is None
    for stem in ("guitar", "piano", "bass"):
        assert report["paired"][stem]["tracks"] == ["Track_validation"]
        assert report["paired"][stem]["demucs"] == report["paired"][stem]["isolated"]
    assert set(report["quiet_voice_db"]) == {"-6", "-12"}
    assert len(report["quiet_voice_db"]["-12"]["files"]) == 4
    weights["decoders"] = {s: {} for s in stems}
    torch.save(weights, checkpoint)
    report = validate_five.run(slakh, vocals, output, checkpoint, tmp_path / "final.json")
    assert report["bass_stress"]["f1"] is None
