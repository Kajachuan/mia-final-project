"""Reference-only diagnostics. Never feed these tags to the event classifier."""
from collections import Counter
from functools import lru_cache

import yaml

from .bass_verifier import FIRST
from .metrics import matched_notes
from .prepare_mixtures import clip_events, instrumental_events
from .slakh import source_dir


@lru_cache(maxsize=1024)
def companions(slakh, song):
    split, track = song.split("_")
    if split not in ("val", "train") or not track.startswith("Track") or not track[5:].isdigit():
        raise ValueError("Expected a train or validation song")
    path = slakh / ("validation" if split == "val" else "train") / track
    meta = yaml.safe_load((path / "metadata.yaml").read_text(encoding="utf-8"))
    folder = source_dir(path, meta.get("audio_dir", "stems"))
    rendered = {k: item for k, item in meta["stems"].items()
                if not item.get("is_drum") and any((folder / (k+ext)).is_file()
                                                   for ext in (".wav", ".flac"))}
    return {stem: instrumental_events(path, dict(meta, stems=rendered), stem)
            for stem in ("guitar", "piano")}


def labels(events, reference):
    proposals = [e for e in events if e[2] >= FIRST]
    truth = [e for e in reference if e[2] >= FIRST]
    hits = {j for _, j in matched_notes(proposals, truth)}
    return [int(j in hits) for j in range(len(proposals))]


def tags(event, reference, other):
    """Overlapping MIDI evidence, not estimates of causal attribution."""
    start, stop, pitch = event
    flags = set()
    for a, b, p in reference:
        if p == pitch and abs(a-start) <= .05:
            flags.add("duplicate" if abs(b-stop) <= max(.05, (b-a)*.2) else "offset")
        if a >= stop or b <= start:
            continue
        if p == pitch and abs(a-start) > .05:
            flags.add("timing")
        if abs(pitch-p) in (12, 24, 36):
            flags.add("octave")
        if pitch-p in (19, 28, 31, 34):
            flags.add("harmonic")
    for stem, notes in other.items():
        for a, b, p in notes:
            if a < stop and b > start and pitch-p in (0, 12):
                flags.add(stem if pitch == p else stem+"_at_minus12")
    return flags or {"unexplained"}


def audit(clips, metadata, slakh, scores=None, cut=None):
    counts, contexts, details = Counter(), Counter(), {}
    for key, clip in clips.items():
        events = clip.filtered(scores[key], cut) if scores is not None else clip.events
        high = [e for e in events if e[2] >= FIRST]
        false = [e for e, hit in zip(high, labels(events, clip.ref), strict=True) if not hit]
        if not false:
            continue
        row = metadata[key]
        other = {name: clip_events(notes, row["start"]/row["rate"], row["frames"]/row["rate"])
                 for name, notes in companions(slakh, row["song"]).items()}
        context = ("high" if any(p >= FIRST for _, _, p in clip.ref)
                   else "ordinary" if clip.ref else "no_bass")
        contexts[context] += len(false)
        signals = Counter()
        for event in false:
            signals.update(sorted(tags(event, clip.ref, other)))
        counts.update(signals)
        details[key] = dict(song=row["song"], fp=len(false), context=context, tags=dict(signals))
    return dict(fp=sum(contexts.values()), contexts=dict(contexts), overlapping_tags=dict(counts),
                by_clip=details)
