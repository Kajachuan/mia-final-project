"""Validation-only acoustic audit of the frozen fourth Slakh bass pilot."""
import argparse
import copy
import csv
from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from demucs.pretrained import get_model

from .bass_false_positives import companions, tags
from .bass_pilot import PARENTS
from .bass_polyphony import measure, mono, overlap
from .bass_verifier import (CONTEXT_WIDTH, FIRST, INSTRUMENTS, INSTRUMENT_VERSION,
                            Verifier, add_instruments, features, predict_instrument)
from .diagnose_full import Frozen, read_json, write_json
from .features import FEATURE_VERSION
from .infer import decode_mix_bass, midi_events
from .metrics import matched_notes
from .mix_bass import tensor
from .model import MixBassAdapter, predict_in_chunks
from .prepare_mix_bass import SOURCE, prepare_one
from .prepare_mixtures import bass_source_status, clip_events
from .separate import MODEL
from .slakh import source_dir
from .sources import isolated
from .train_bass_verifier import PILOT

FOURTH = 389578890
REVISION = "624a0e41adac726c43501d71f9c9ec80e4b8f648"
FOCUS = ("Track01659", "Track01703", "Track01793", "Track01647", "Track01746")
PANELS = {"main": (270, 351), "extended": (66, 1402), "stress": (10, 101), "controls": (48, 0)}
STAGES = ("original", "isolated", "active", "attack", "onset", "proposed", "verified")
TABLES = ("notes", "sources", "bands", "stages", "proposals", "false_bands", "checks")


def plan(fourth):
    info = read_json(fourth / "summary.json")
    val = read_json(fourth / "val.json")
    if (not info["complete"] or info["test"] is not None or info["revision"] != REVISION
            or info["verifier_version"] != INSTRUMENT_VERSION or info["parent_version"] != SOURCE
            or info["proposal_version"] != PILOT or val["split"] != "val"
            or val["test"] is not None or val["source_version"] != SOURCE
            or val["feature_version"] != FEATURE_VERSION or val["instrument_maps"] != list(INSTRUMENTS)):
        raise ValueError("Expected pilot 4 validation outputs")
    tracks = val["tracks"]
    for key, r in tracks.items():
        group = r["group"]
        if (not re.fullmatch(r"val_Track[0-9]+", r["song"]) or group not in PANELS
                or (key != r["song"] if group == "main" else not re.fullmatch(f"val_{group}_[0-9]+", key))
                or r["start"] < 0 or r["frames"] <= 0 or r["rate"] <= 0):
            raise ValueError("Invalid validation crop")
    for group, expected in PANELS.items():
        rows = [r for r in tracks.values() if r["group"] == group]
        if (len(rows), sum(r["high"] for r in rows)) != expected:
            raise ValueError(f"Wrong validation panel {group}")
    priority = ["val_" + k for k in FOCUS]
    if not set(priority) <= tracks.keys():
        raise ValueError("Missing priority tracks")
    return [(k, tracks[k]) for k in priority + sorted(tracks.keys() - set(priority),
                                                     key=lambda k: (-tracks[k]["high"], k))]


def load_pair(previous, fourth, variant, device):
    base = Frozen.load(previous, variant, torch.device("cpu"))
    report = read_json(fourth / f"{variant}.json")
    saved = torch.load(fourth / "candidate" / f"{variant}.pt", map_location="cpu", weights_only=True)
    payload = saved["bass_verifier"]
    if (report["test"] is not None or not report["complete"] or report["variant"] != variant
            or report["parent_epoch"] != PARENTS[variant] or saved["epoch"] != PARENTS[variant]
            or saved["parent_version"] != SOURCE or saved["proposal_version"] != PILOT
            or saved["bass_adapter"] != MixBassAdapter.VERSION or saved["acoustic_shift"] != -12
            or saved["upper_threshold"] != report["proposal_cut"]
            or payload["version"] != INSTRUMENT_VERSION or payload["threshold"] != report["threshold"]
            or any(base.saved[k] != saved[k] for k in
                   ("variant", "epoch", "configs", "decoders", "thresholds", "feature_version"))
            or any(not torch.equal(saved["model"][k], v) for k, v in base.model.state_dict().items())):
        raise ValueError("Pilot 4 checkpoint mismatch")
    model = copy.deepcopy(base.model)
    model.bass_adapter = MixBassAdapter()
    model.load_state_dict(saved["model"])
    verifier = Verifier(CONTEXT_WIDTH)
    verifier.load_state_dict(payload["state"])
    base.model.to(device).requires_grad_(False)
    base.device = device
    return (base, model.eval().to(device).requires_grad_(False), verifier.eval(),
            saved["upper_threshold"], payload["threshold"], report)


def rendered(track, row):
    """Keep each source and its own event list, even if the merged target is a unison."""
    meta = yaml.safe_load((track / "metadata.yaml").read_text(encoding="utf-8"))
    folder = source_dir(track, meta.get("midi_dir", "MIDI"))
    rate, pos, size = row["rate"], row["start"], row["frames"]
    for key, state in bass_source_status(track, meta).items():
        if state in ("percussion", "not_rendered"):
            continue
        source = meta["stems"][key]
        events = clip_events(midi_events(folder / f"{key}.mid"), pos / rate, size / rate)
        signal = isolated(track, dict(meta, stems={key: source}), "bass", pos, size, rate)
        yield (key, source.get("plugin_name", ""), events, signal, state)


def acoustic(track, row, bank, refs, tables):
    clean = np.zeros(row["frames"], dtype=np.float32)
    complete = True
    for source, patch, events, signal, state in rendered(track, row):
        if signal is not None:
            clean += signal
            channels = {"source": mono(signal, row["rate"]), **bank}
        elif state == "missing" or events:
            complete = False
        for i, (a, b, p) in enumerate(events):
            if not FIRST <= p <= 88:
                continue
            matches = [j for j, (l, r, q) in enumerate(refs) if p == q and a < r and b > l]
            if len(matches) != 1:
                raise ValueError("Source note does not map to one reviewed event")
            event = (max(0., a), b, p)
            concurrent = overlap(event, events)
            identity = dict(source=source, source_index=i, reference=matches[0])
            status, bands = (measure(channels, event, events) if signal is not None
                             else (state if state == "missing" else "silent_or_unaligned", []))
            tables["sources"].append(dict(**identity, patch=patch, start=event[0], stop=b, pitch=p,
                                          truncated=a < 0, others=" ".join(map(str, concurrent)),
                                          poly=bool(concurrent), status=status))
            for band in bands:
                tables["bands"].append(dict(**identity, **band))
    if {s["reference"] for s in tables["sources"]} != set(range(len(refs))):
        raise ValueError("Unaccounted high references")
    if complete and np.any(clean):
        bank["clean"] = mono(clean, row["rate"])
    return complete


def trace(refs, props, scores, cut, note, attack, cfg, upper):
    """Use separate one-to-one assignments at each stage, including after filtering."""
    if len(scores) != len(props):
        raise ValueError("Missing verifier scores")
    retained = [i for i, value in enumerate(scores) if value >= cut]
    final = [props[i] for i in retained]
    before = {int(r): int(j) for r, j in matched_notes(props, refs)}
    after = {int(r): retained[j] for r, j in matched_notes(final, refs)}
    onsets = dict(matched_notes(props, refs, offset_ratio=None))
    rows = []
    for j, (a, b, p) in enumerate(refs):
        k = p - cfg.midi_min
        step = cfg.frame_seconds
        left, right = int(np.ceil(a / step)), int(np.ceil(b / step))
        peak = float(note[k, left:right].max(initial=0.))
        hit = float(attack[k, max(0, int(np.ceil((a-.05)/step))):int((a+.05)/step)+1].max(initial=0.))
        loss = ("kept" if j in after else "filter" if j in before else "end_or_assignment"
                if j in onsets else "below_threshold" if peak < upper else "timing_or_decode")
        rows.append(dict(reference=j, active=peak >= upper, max_note=peak, max_attack=hit,
                         attack=hit >= .5, onset=j in onsets, proposed=j in before,
                         verified=j in after, outcome=loss, proposal=before.get(j)))
    return rows, {i: j for j, i in before.items()}, {i: j for j, i in after.items()}


def high(events):
    return [e for e in events if e[2] >= FIRST]


def companions_at(predictions, event):
    a, b, p = event
    result = {}
    for stem, (notes, _, cfg, _) in predictions.items():
        for distance in (0, 12):
            i = p - distance - cfg.midi_min
            left, right = round(a / cfg.frame_seconds), round(b / cfg.frame_seconds)
            result[f"{stem}_minus{distance}"] = (float(notes[i, left:right].max(initial=0))
                                                  if 0 <= i < cfg.pitches else None)
    return result

@torch.no_grad()
def diagnose(pair, variant, work, key, row, ref, bank, other, tables):
    base, model, verifier, upper, cut, report = pair
    cfg = base.cfg("bass")
    refs = high(ref)
    original = high(base.decode("bass", tensor(work, key, None)[None]))
    native = dict(matched_notes(original, refs))
    isolated_hits = None
    if row["paired"]:
        clean = high(base.decode("bass", tensor(work, key + "_clean", None)[None]))
        isolated_hits = dict(matched_notes(clean, refs))
    maps = tensor(work, key, -12)
    n, a = predict_in_chunks(model, maps[None], base.device, stem="bass")
    note, attack = n[0].numpy(), a[0].sigmoid().numpy()
    events = decode_mix_bass(note, attack, cfg, base.saved["thresholds"]["bass"],
                             base.saved["decoders"]["bass"], upper)
    props = high(events)
    predictions = {}
    if props:
        for stem in INSTRUMENTS:
            predictions[stem] = predict_instrument(model, np.load(work / f"{key}_{stem}.npy"),
                                                  base.device, stem, base.cfg(stem),
                                                  base.saved["thresholds"][stem])
        x = features(events, maps.numpy(), note, attack, cfg)
        x = add_instruments(x, events, predictions, cfg, note.shape[1])
        scores = verifier(x).sigmoid().tolist()
    else:
        scores = []
    rows, raw, final = trace(refs, props, scores, cut, note, attack, cfg, upper)
    for j, item in enumerate(rows):
        tables["stages"].append(dict(variant=variant, original=j in native,
                                     isolated=None if isolated_hits is None else j in isolated_hits,
                                     upper=upper, **item))
    for i, (e, score) in enumerate(zip(props, scores, strict=True)):
        keep = score >= cut
        false_alarm = keep and i not in final
        tables["proposals"].append(dict(variant=variant, proposal=i, start=e[0], stop=e[1], pitch=e[2],
                                        score=score, cutoff=cut, kept=keep, false_alarm=false_alarm,
                                        raw_reference=raw.get(i), final_reference=final.get(i),
                                        tags=" ".join(sorted(tags(e, ref, other))) if i not in raw or false_alarm else "",
                                        **companions_at(predictions, e)))
        if false_alarm:
            # Without a confirmed target, report levels only, never an inferred octave.
            _, bands = measure(bank, e)
            for band in bands:
                tables["false_bands"].append(dict(variant=variant, proposal=i, shift=band["shift"],
                                                  **{k: v for k, v in band.items() if k.endswith("_db")
                                                     and k != "prominence_db"}))
    for stage, tp, count in (("baseline", len(native), len(original)), ("proposed", len(raw), len(props)),
                             ("verified", len(final), sum(v >= cut for v in scores))):
        expected = report[stage][row["group"]]["by_track"][key]["high"]
        seen = dict(tp=tp, fp=count-tp, fn=len(refs)-tp)
        tables["checks"].append(dict(variant=variant, stage=stage, **seen, matched=seen == expected,
                                     expected_tp=expected["tp"], expected_fp=expected["fp"]))


def audit_clip(previous, slakh, separator, device, pairs, key, row, work):
    tables = {k: [] for k in TABLES}
    bank = {}

    def capture(audio, rate, stems, stem_rate):
        bank["mix"] = mono(audio.mean(axis=1), rate)
        for stem in ("bass", *INSTRUMENTS, "other"):
            bank[stem] = mono(stems[stem].detach().cpu().numpy().mean(axis=0), stem_rate)

    directory = slakh / "validation"
    check = prepare_one(directory, previous / "mixed_cache/bass", work, separator, device,
                        (key, row["group"], row["song"], row["start"]),
                        instruments=True, observe_audio=capture)
    if check != row:
        raise ValueError(f"Pilot 4 crop mismatch {key}")
    with np.load(work / f"{key}.npz") as data:
        ref = [(a, b, int(p)) for a, b, p in data["events"].tolist()]
    refs = high(ref)
    complete = acoustic(directory / row["song"][4:], row, bank, refs, tables)
    for j, event in enumerate(refs):
        tables["notes"].append(dict(reference=j, start=event[0], stop=event[1], pitch=event[2],
                                    poly=bool(overlap(event, ref))))
    other = {k: clip_events(notes, row["start"]/row["rate"], row["frames"]/row["rate"])
             for k, notes in companions(slakh, row["song"]).items()}
    for variant, pair in pairs.items():
        diagnose(pair, variant, work, key, row, ref, bank, other, tables)
    return dict(clip=key, song=row["song"], panel=row["group"], offset=row["start"]/row["rate"],
                complete_sources=complete, tables=tables)


def worker(previous, slakh, fourth, output, index, workers):
    if workers not in (1, 2) or not 0 <= index < workers:
        raise ValueError("Invalid shard")
    jobs = plan(fourth)[index::workers]
    device = torch.device("cuda")
    pairs = {v: load_pair(previous, fourth, v, device) for v in PARENTS}
    separator = get_model(MODEL).eval()
    print("Audit shard", index, len(jobs), "clips", torch.cuda.get_device_name(), flush=True)
    for i, (key, row) in enumerate(jobs, 1):
        with TemporaryDirectory(prefix="audit-clip-") as tmp:
            result = audit_clip(previous, slakh, separator, device, pairs, key, row, Path(tmp))
        write_json(output / (key + ".json"), result)
        if i <= 3 or i % 10 == 0 or i == len(jobs):
            print("Audit", index, i, "/", len(jobs), key, "high", row["high"],
                  "status", dict(Counter(r["status"] for r in result["tables"]["sources"])),
                  "differences", sum(not q["matched"] for q in result["tables"]["checks"]), flush=True)


def summarize(jobs, cache, output, revision):
    output.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in TABLES}
    for key, row in jobs:
        result = read_json(cache / (key + ".json"))
        if (result["clip"] != key or result["panel"] != row["group"] or result["song"] != row["song"]
                or len(result["tables"]["notes"]) != row["high"]
                or len(result["tables"]["checks"]) != 3 * len(PARENTS)):
            raise ValueError(f"Incomplete audit {key}")
        prefix = {k: value for k, value in result.items() if k != "tables"}
        for t in TABLES:
            tables[t].extend({**prefix, **item} for item in result["tables"][t])
    for t, data in tables.items():
        fields = list(dict.fromkeys(k for row in data for k in row))
        with (output / (t + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    result = dict(complete=True, revision=revision, pilot=FOURTH, parent=SOURCE, test=None,
                  clips=len(jobs), counts={k: len(v) for k, v in tables.items()},
                  differences=[r for r in tables["checks"] if not r["matched"]], panels={})
    for name in (*PANELS, *FOCUS):
        def select(t):
            return [r for r in tables[t] if r["panel"] == name or r["clip"] == "val_" + name]
        src = select("sources")
        group = dict(high=len(select("notes")), poly=sum(r["poly"] for r in select("notes")),
                     sources=len(src), status=dict(Counter(s["status"] for s in src)),
                     poly_status=dict(Counter(s["status"] for s in src if s["poly"])), models={})
        supported = {(r["clip"], r["source"], r["source_index"], r["status"]) for r in src}
        bands = [r for r in select("bands") if (r["clip"], r["source"], r["source_index"],
                                                str(r["shift"])) in supported]
        group["supported"] = len(bands)
        group["median_db_vs_mix"] = {k: round(float(np.median([r[k+"_db"]-r["mix_db"]
                                                                 for r in bands])), 2)
                                     for k in ("bass", "guitar", "piano", "other")} if bands else {}
        for variant in PARENTS:
            stages = [r for r in select("stages") if r["variant"] == variant]
            if len(stages) != group["high"]:
                raise ValueError("Incomplete event trace")
            counts = {k: sum(bool(r[k]) for r in stages) for k in STAGES}
            counts["isolated_evaluated"] = sum(r["isolated"] is not None for r in stages)
            counts["outcomes"] = dict(Counter(r["outcome"] for r in stages))
            counts["fp"] = sum(r["false_alarm"] for r in select("proposals") if r["variant"] == variant)
            group["models"][variant] = counts
        result["panels"][name] = group
        print("Acoustic audit", name, group, flush=True)
    result["pilot_reproduced"] = not result["differences"]
    write_json(output / "summary.json", result)
    print("Audit complete", result["counts"], "pilot differences", len(result["differences"]), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "slakh", "fourth", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    worker(**vars(parser.parse_args()))
