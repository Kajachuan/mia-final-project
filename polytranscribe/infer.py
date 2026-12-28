"""Transcribe one separated stem with its instrument-specific checkpoint."""

import argparse
from dataclasses import replace
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import torch

from .config import Config
from .bass_verifier import INSTRUMENTS, INSTRUMENT_VERSION, predict_instrument, verify
from .features import (CONTEXT_STEMS, FEATURE_VERSION, bass_views, drum_features, load_audio,
                       multitrack_views, pitch_features)
from .metrics import decode_drums, decode_notes, paper_voicing_gate
from .model import (MixBassAdapter, MultitrackBassAdapter, UpperBassAdapter, build_transcriber,
                    predict_in_chunks, recover_high_bass)
from .stems import TARGET_STEMS
from .vocals import reject_vocals, relative_db


@lru_cache(maxsize=6)
def load_model(checkpoint_path: str, modified_ns: int, device_name: str):
    """Reuse shared weights across the four pitched stems during inference."""
    device = torch.device(device_name)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = saved["configs"]["guitar"] if saved.get("stem") == "shared" else saved["config"]
    cfg = Config(**config)
    model = build_transcriber(saved.get("task", "pitched"), saved["variant"], cfg.pitches).to(device)
    if saved.get("stem") == "shared":
        model.pitch_offsets = {s: c["midi_min"] for s, c in saved["configs"].items()}
    if "bass_verifier" in saved and saved.get("bass_adapter") != MixBassAdapter.VERSION:
        raise ValueError("A bass verifier requires a mixture adapter")
    if "bass_adapter" in saved:
        adapters = {a.VERSION: a for a in (UpperBassAdapter, MixBassAdapter, MultitrackBassAdapter)}
        kind = adapters.get(saved["bass_adapter"])
        if kind is None or not getattr(model, "shared", False):
            raise ValueError("Unsupported bass adapter checkpoint")
        if kind is MixBassAdapter and (saved.get("acoustic_shift") not in (0, -12)
                                       or not 0 < saved.get("upper_threshold", 0) < 1):
            raise ValueError("Incomplete mixed bass calibration")
        if kind is MultitrackBassAdapter and (saved.get("acoustic_shift") != -12
                or not 0 < saved.get("upper_threshold", 0) < 1
                or not 0 < saved.get("upper_attack_threshold", 0) < 1):
            raise ValueError("Incomplete multitrack calibration")
        model.bass_adapter = kind().to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    return saved, model


def write_midi(events: list[tuple[float, float, int]], path: Path,
               stem: str = "guitar") -> None:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    programs = {"vocals": 53, "bass": 33, "guitar": 24, "piano": 0}
    channel = 9 if stem == "drums" else 0
    if stem in programs:
        track.append(mido.Message("program_change", program=programs[stem],
                                  channel=channel, time=0))
    ordered = []
    for start, end, pitch in events:
        ordered.append((round(start * 960), 1, pitch))
        ordered.append((round(end * 960), 0, pitch))
    previous = 0
    for tick, kind, pitch in sorted(ordered):
        track.append(mido.Message("note_on" if kind else "note_off", note=pitch,
                                  velocity=80 if kind else 0, channel=channel, time=tick - previous))
        previous = tick
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(path)


def midi_events(path: Path) -> list[tuple[float, float, int]]:
    """Read note events in seconds, including tempo changes."""
    active = defaultdict(deque)
    events = []
    current = 0.0
    for message in mido.MidiFile(path):
        current += message.time
        key = (getattr(message, "channel", 0), getattr(message, "note", -1))
        if message.type == "note_on" and message.velocity > 0:
            active[key].append(current)
        elif message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
            if active[key]:
                start = active[key].popleft()
                if current > start:
                    events.append((start, current, int(message.note)))
    return sorted(events)


def write_multitrack_midi(events_by_stem: dict[str, list[tuple[float, float, int]]],
                          path: Path) -> None:
    """Combine the five estimated stems without collapsing their instrument identities."""
    programs = {"vocals": 53, "bass": 33, "guitar": 24, "piano": 0}
    channels = {"vocals": 0, "bass": 1, "guitar": 2, "piano": 3, "drums": 9}
    midi = mido.MidiFile(ticks_per_beat=480)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    midi.tracks.append(tempo)
    for stem in TARGET_STEMS:
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=stem, time=0))
        channel = channels[stem]
        if stem != "drums":
            track.append(mido.Message("program_change", channel=channel,
                                      program=programs[stem], time=0))
        ordered = []
        for start, end, pitch in events_by_stem[stem]:
            ordered.append((round(start * 960), 1, pitch))
            ordered.append((round(end * 960), 0, pitch))
        previous = 0
        for tick, kind, pitch in sorted(ordered):
            track.append(mido.Message("note_on" if kind else "note_off",
                                      note=pitch, velocity=80 if kind else 0,
                                      channel=channel, time=tick - previous))
            previous = tick
        midi.tracks.append(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(path)


def merge_upper_bass(base, candidates, onset, cfg, onset_threshold):
    """Add only independently attacked high notes from the restored separation."""
    if cfg.midi_max < 68:
        raise ValueError("Bass rescue requires an upper-register checkpoint")
    merged = list(base)
    for start, end, pitch in candidates:
        if pitch < 68:
            continue
        # Never overwrite a native note or double its first two octaves.
        if any(pitch - p in (0, 12, 24) and a < end and start < b for a, b, p in base):
            continue
        frame = round(start / cfg.frame_seconds)
        radius = int(.05 / cfg.frame_seconds)
        attack = onset[pitch - cfg.midi_min, max(0, frame-radius):frame+radius+1]
        if attack.size and attack.max() >= onset_threshold:
            merged.append((start, end, pitch))
    return sorted(merged)


def decode_mix_bass(note, attack, cfg, threshold, decoder, upper_threshold):
    """Preserve native decoding below MIDI 68, including the original release rules."""
    i = MixBassAdapter.FIRST - cfg.midi_min
    lower = decode_notes(note[:i], attack[:i], cfg, threshold=threshold, **decoder)
    upper = decode_notes(note[i:], attack[i:], replace(cfg, midi_min=MixBassAdapter.FIRST),
                         threshold=upper_threshold, onset_threshold=.5,
                         min_duration=decoder.get("min_duration", .07))
    return sorted(lower + upper)


def attack_peaks(row, threshold):
    """One peak per contiguous attack, including regions that touch an excerpt edge."""
    edges = np.diff(np.r_[False, row >= threshold, False].astype(int))
    return [int(a + np.argmax(row[a:b])) for a, b in np.flatnonzero(edges).reshape(-1, 2)]


def decode_upper(note, attack, cfg, activity_cut, attack_cut):
    """Decode MIDI 68+ from attack peaks backed by sustained activity, per pitch."""
    hop = cfg.frame_seconds
    minimum = max(1, round(.06 / hop))
    lag = round(.045 / hop)
    gap = round(.035 / hop)
    events = []
    for i in np.flatnonzero((attack >= attack_cut).any(1)):
        level = note[i]
        strong = level >= activity_cut
        support = level >= .6 * activity_cut
        # Fill short gaps, then find the next release after each attack.
        gaps = np.flatnonzero(np.diff(np.r_[True, support, True].astype(int))).reshape(-1, 2)
        for a, b in gaps:
            if a > 0 and b < len(level) and b-a <= gap:
                support[a:b] = True
        releases = np.flatnonzero(np.r_[~support, True])
        starts = []
        for peak in attack_peaks(attack[i], attack_cut):
            if starts and peak - starts[-1][0] < minimum:
                continue
            above = np.flatnonzero(strong[peak:peak+lag+1])
            if not len(above):
                continue
            first = peak + int(above[0])
            end = int(releases[np.searchsorted(releases, first)])
            if end - first >= minimum:
                starts.append((peak, end))
        for j, (start, end) in enumerate(starts):
            if j+1 < len(starts):
                end = min(end, starts[j+1][0])
            events.append((start*hop, end*hop, int(i)+MultitrackBassAdapter.FIRST))
    return sorted(events)


def decode_multitrack(note, attack, cfg, threshold, decoder, activity_cut, attack_cut):
    first = MultitrackBassAdapter.FIRST - cfg.midi_min
    lower = decode_notes(note[:first], attack[:first], cfg, threshold=threshold, **decoder)
    return sorted(lower + decode_upper(note[first:], attack[first:], cfg, activity_cut, attack_cut))


def transcribe_stem(audio_path: Path, checkpoint: Path, midi_path: Path,
                    stem: str | None = None, *, mixture: Path | None = None,
                    high_bass: bool = False, rescue_audio: Path | None = None,
                    instrument_predictions=None, instrument_audio=None) -> int:
    """Apply a pitched or percussion model to its corresponding stem."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved, model = load_model(str(checkpoint.resolve()), checkpoint.stat().st_mtime_ns,
                              device.type)
    if saved.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Checkpoint uses an outdated feature schema; retrain the model")
    shared = saved.get("stem") == "shared"
    if shared:
        if stem not in saved["configs"]:
            raise ValueError("A shared checkpoint requires a supported --stem")
        cfg = Config(**saved["configs"][stem])
        threshold = saved["thresholds"][stem]
    else:
        if stem is not None and stem != saved.get("stem", "guitar"):
            raise ValueError(f"Checkpoint does not belong to {stem}")
        stem = saved.get("stem", "guitar")
        cfg = Config(**saved["config"])
        threshold = saved["threshold"]
    task = saved.get("task", "pitched")
    multi = stem == "bass" and saved.get("bass_adapter") == MultitrackBassAdapter.VERSION
    mixed = multi or (stem == "bass" and saved.get("bass_adapter") == MixBassAdapter.VERSION)
    contextual = mixed and saved.get("bass_verifier", {}).get("version") == INSTRUMENT_VERSION
    if mixed and (mixture is None or high_bass or rescue_audio is not None):
        raise ValueError("This bass adapter requires the original mixture and native separation")
    if multi and (not instrument_audio or any(not instrument_audio.get(s) for s in CONTEXT_STEMS)):
        raise ValueError("This bass adapter requires aligned guitar, piano and other estimates")
    if contextual and instrument_predictions is None:
        if instrument_audio is None or any(not instrument_audio.get(s) for s in INSTRUMENTS):
            raise ValueError("This verifier requires aligned guitar and piano stems")
        instrument_predictions = {}
        for name in INSTRUMENTS:
            other = Config(**saved["configs"][name])
            maps = pitch_features(load_audio(instrument_audio[name], other), other, device)
            instrument_predictions[name] = predict_instrument(
                model, maps, device, name, other, saved["thresholds"][name])
    if high_bass and rescue_audio is not None:
        raise ValueError("Choose only one bass experiment")
    if (high_bass or rescue_audio is not None) and (not shared or stem != "bass"):
        raise ValueError("High bass recovery requires a shared bass checkpoint")
    if stem == "vocals" and mixture is not None and "vocal_floor_db" in saved:
        db = relative_db(sf.read(audio_path, dtype="float32")[0],
                         sf.read(mixture, dtype="float32")[0])
        if reject_vocals(db, saved["vocal_floor_db"]):
            write_midi([], midi_path, stem=stem)
            return 0
    with torch.no_grad():
        audio = load_audio(audio_path, cfg)
        features = drum_features(audio, cfg, device) if task == "drums" else pitch_features(audio, cfg, device)
        x = torch.from_numpy(features.astype("float32"))[None]
        if multi:
            context = {s: load_audio(instrument_audio[s], cfg) for s in CONTEXT_STEMS}
            maps = multitrack_views(audio, load_audio(mixture, cfg), context, cfg, device, features)
            x = torch.from_numpy(maps)[None].float()
        elif mixed:
            views = bass_views(audio, load_audio(mixture, cfg), cfg, device, saved["acoustic_shift"])
            x = torch.cat((x, torch.from_numpy(views)[None].float()), dim=1)
        note, onset = predict_in_chunks(model, x, device, stem=stem if shared else None)
        if high_bass:
            note, onset = recover_high_bass(model, x, device, cfg, note, onset)
        note_prob = note[0].cpu().numpy()
        if saved.get("gate_mode") == "paper_fixed":
            if task == "drums":
                raise ValueError("The harmonic voicing gate is not defined for drums")
            note_prob = paper_voicing_gate(note_prob, x[0].numpy())
        decoder = saved.get("decoders", {}).get(stem, {})
        if stem in INSTRUMENTS and instrument_predictions is not None:
            instrument_predictions[stem] = (note_prob, onset[0].sigmoid().cpu().numpy(), cfg, threshold)
        if task == "drums":
            events = decode_drums(note_prob, cfg, threshold=threshold)
        elif multi:
            events = decode_multitrack(note_prob, onset[0].sigmoid().numpy(), cfg, threshold,
                                       decoder, saved["upper_threshold"], saved["upper_attack_threshold"])
        elif mixed:
            attacks = onset[0].sigmoid().numpy()
            events = decode_mix_bass(note_prob, attacks, cfg, threshold, decoder, saved["upper_threshold"])
            if "bass_verifier" in saved:
                events = verify(events, x[0].numpy(), note_prob, attacks, cfg,
                                saved["bass_verifier"], instrument_predictions)
        else:
            events = decode_notes(note_prob, onset[0].sigmoid().cpu().numpy(),
                                  cfg, threshold=threshold, **decoder)
        if rescue_audio is not None:
            alternate = load_audio(rescue_audio, cfg)
            if abs(len(audio) - len(alternate)) > 1:
                raise ValueError("Unaligned bass estimates")
            x_alt = torch.from_numpy(pitch_features(alternate, cfg, device)[None]).float()
            notes, attacks = predict_in_chunks(model, x_alt, device, stem="bass")
            onset_alt = attacks[0].sigmoid().numpy()
            decoder = saved.get("decoders", {}).get(stem, {})
            candidates = decode_notes(notes[0].numpy(), onset_alt, cfg, threshold=threshold, **decoder)
            events = merge_upper_bass(events, candidates, onset_alt, cfg,
                                      decoder.get("onset_threshold", .5))
    write_midi(events, midi_path, stem=stem)
    return len(events)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--midi", type=Path, required=True)
    parser.add_argument("--stem", choices=TARGET_STEMS,
                        help="Required for a shared pitched checkpoint")
    parser.add_argument("--mixture", type=Path, help="Original mix for vocal checks or mixed bass")
    parser.add_argument("--high-bass", action="store_true")
    for stem in CONTEXT_STEMS:
        parser.add_argument("--"+stem, type=Path, help=f"Aligned {stem} estimate for bass")
    args = parser.parse_args()
    count = transcribe_stem(args.audio, args.checkpoint, args.midi, args.stem,
                            mixture=args.mixture, high_bass=args.high_bass,
                            instrument_audio={s: getattr(args, s) for s in CONTEXT_STEMS})
    print(f"Wrote {count} notes to {args.midi}")


if __name__ == "__main__":
    main()
