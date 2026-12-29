"""Validation-only guitar/piano event attribution. Never change reference notes."""
from collections import Counter, defaultdict, deque

import mido
import numpy as np

from .metrics import matched_notes
from .slakh import source_dir


STEMS = ("guitar", "piano")
TOL = .05
REPEAT = .5


def pedal_releases(track, meta, start, seconds):
    """CC64 state at key-up on the same source AND MIDI channel, in crop time."""
    directory = source_dir(track, meta.get("midi_dir", "MIDI"))
    states = defaultdict(set)
    for key, item in meta["stems"].items():
        if str(item.get("inst_class", "")).lower() != "piano" or item.get("is_drum"):
            continue
        path = directory / f"{key}.mid"
        if not path.is_file():
            continue
        clock = 0.
        down, active, releases = {}, defaultdict(deque), []
        for msg in mido.MidiFile(path):
            clock += msg.time
            if msg.type == "control_change" and msg.control == 64:
                down[msg.channel] = msg.value >= 64
            if msg.type not in ("note_on", "note_off"):
                continue
            queue = active[msg.channel, msg.note]
            if msg.type == "note_on" and msg.velocity:
                queue.append(clock)
            elif queue and queue.popleft() < clock and start < clock < start + seconds:
                releases.append((msg.note, clock-start, msg.channel, down.get(msg.channel, False)))
        for pitch, end, channel, pressed in releases:
            state = ("down" if pressed else "up") if channel in down else "unknown"
            states[(pitch, round(end, 4))].add(state)
    return states


def pitch_index(events):
    result = defaultdict(list)
    for a, b, pitch in events:
        result[pitch].append((a, b))
    return result


def near(a, b):
    return round(abs(a-b), 4) <= TOL


def tail_db(signal, rate, end, pitch):
    """Post-release vs pre-release energy near the fundamental. Not a pedal label."""
    hz = 440 * 2**((pitch-69)/12)
    size = round(.08*rate)
    stop = round(end*rate)
    gap = round(.04*rate)
    if stop < size or stop + gap + size > len(signal):
        return None
    pair = np.stack((signal[stop-size:stop], signal[stop+gap:stop+gap+size]))
    window = np.hanning(size)
    strength = np.abs((pair * window) @ np.exp(-2j*np.pi*hz*np.arange(size)/rate)) / window.sum()
    if strength[0] < 1e-6:
        return None
    return float(20*np.log10(max(strength[1], 1e-9)/strength[0]))


def strata(stem, refs, other, seconds, *, pedal=None, clean=None, rate=None):
    """Return overlapping descriptive strata for each reference, once for all arms."""
    other_index, own = pitch_index(other), pitch_index(refs)
    previous = {}
    result = []
    for a, b, pitch in refs:
        labels = []
        boundary = a <= 0 or b >= seconds-1e-5
        labels.append("boundary" if boundary else "interior")
        if a > 0:
            chord = {p for t, _, p in refs if t > 0 and near(t, a)}
            labels.append("attack_single" if len(chord) == 1 else
                          "attack_pair" if len(chord) == 2 else "attack_chord_3plus")
            if any(t <= a < u and p != pitch for t, u, p in refs):
                labels.append("polyphonic")
            else:
                labels.append("monophonic")
            repeated = pitch in previous and 0 < a - previous[pitch] <= REPEAT
            labels.append("repeat" if repeated else "not_repeat")
            if any(t > 0 and near(t, a) for t, _ in other_index[pitch]):
                labels.append("unison")
            elif any(t <= a < u for t, u in other_index[pitch]):
                labels.append("other_holds_pitch")
            else:
                labels.append("no_unison")
        previous[pitch] = a
        if not boundary:
            labels.append("short" if b-a < .15 else "medium" if b-a < .5 else "long")
            if stem == "piano":
                states = (pedal or {}).get((pitch, round(b, 4)), set())
                labels.append("pedal_" + (next(iter(states)) if len(states) == 1 else "unknown"))
            if clean is not None and b-a >= .08 and not any(
                    a < t < b+.12 for t, _ in own[pitch]):
                level = tail_db(clean, rate, b, pitch)
                if level is not None:
                    labels.append("tail_ge_minus12" if level >= -12 else "tail_lt_minus12")
        result.append(labels)
    return result


def matches(pred, ref):
    return dict(matched_notes(pred, ref, offset_ratio=None)), dict(matched_notes(pred, ref))


def attribution(pred, ref, other, onset, other_onset=None):
    """Partition unmatched onsets, reserving own pitch evidence before cross matches.

    A prediction in the wrong output can duplicate a hit in the correct output.
    Require a unique counterpart per match. Simultaneous unisons are never swaps.
    """
    own_index, other_index = pitch_index(ref), pitch_index(other)
    matched = set(onset.values())
    labels, free = {}, []
    for j, (a, _, p) in enumerate(pred):
        if j in matched:
            continue
        here = any(near(t, a) or t <= a < u for t, u in own_index[p])
        there = any(near(t, a) for t, _ in other_index[p])
        if here:
            labels[j] = "ambiguous" if there else "own_duplicate_or_held"
        elif a == 0:
            labels[j] = "boundary"
        else:
            free.append(j)
            labels[j] = "unexplained"
    eligible = [i for i, (t, _, p) in enumerate(other) if t > 0 and
                not any(near(a, t) or a <= t < b for a, b in own_index[p])]
    links = {}
    for i, j in matched_notes([pred[n] for n in free], [other[n] for n in eligible],
                              offset_ratio=None):
        i, j = eligible[i], free[j]
        labels[j] = ("other_only" if other_onset is None else
                     "other_duplicated" if i in other_onset else "other_missed")
        links[i] = j
    return Counter(labels.values()), links


def audit(pred, refs, tags):
    """Compare both directions, or a single clean source when its partner is missing."""
    pairs = {s: matches(events, refs[s]) for s, events in pred.items()}
    cross, links = {}, {}
    for s in pred:
        other = next(k for k in STEMS if k != s)
        cross[s], links[s] = attribution(pred[s], refs[s], refs[other], pairs[s][0],
                                         pairs[other][0] if other in pairs else None)
    result = {}
    for s, events in pred.items():
        other = next(k for k in STEMS if k != s)
        starts, full = pairs[s]
        matched_full = set(full.values())
        # Full and onset-only assignments can differ for adjacent repeated notes.
        # Attribute full FP separately with full one-to-one matching taking priority.
        remaining = [j for j in range(len(events)) if j not in matched_full]
        missed = [i for i in range(len(refs[s])) if i not in full]
        bad_ends = matched_notes([events[j] for j in remaining], [refs[s][i] for i in missed],
                                 offset_ratio=None)
        end_indices = {remaining[j] for _, j in bad_ends}
        fp, _ = attribution(events, refs[s], refs[other],
                            dict(enumerate(matched_full | end_indices)),
                            pairs[other][0] if other in pairs else None)
        fp["duration"] = len(end_indices)
        if sum(fp.values()) != len(events)-len(full) or sum(cross[s].values()) != len(events)-len(starts):
            raise ValueError("Incomplete false positive partition")
        ref_rows = []
        for i, (a, b, _) in enumerate(refs[s]):
            flags = dict(notes=1, correct=int(i in full), onset=int(i in starts),
                         missed_onset=int(i not in starts))
            if other in pred:
                flags["missed_found_in_other"] = int(i not in starts and i in links[other])
            if i in starts:
                t, u, _ = events[starts[i]]
                error = u-b
                tol = max(.05, .2*(b-a))
                flags.update(early=int(error < -tol), late=int(error > tol),
                             abs_onset_ms=abs(t-a)*1000, abs_end_ms=abs(error)*1000)
            ref_rows.append((tags[s][i], flags))
        result[s] = dict(notes=dict(tp=len(full), fp=len(events)-len(full), fn=len(refs[s])-len(full)),
                         onsets=dict(tp=len(starts), fp=len(events)-len(starts),
                                     fn=len(refs[s])-len(starts)),
                         false_notes=fp, false_onsets=cross[s], references=ref_rows)
    return result
