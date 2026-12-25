"""Train one stem-conditioned pitched transcriber on four balanced datasets."""

import argparse
import copy
import hashlib
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import Config
from .features import FEATURE_VERSION
from .model import AdvancedPitchTranscriber, build_transcriber
from .train import (CHECKPOINT_FORMAT, THRESHOLDS, WindowDataset, atomic_torch_save,
                    manifest_identity, predictions, should_stop, split_files, summarize,
                    training_loss)
from .vocals import fit_vocal_floor, reject_vocals


STEMS = AdvancedPitchTranscriber.STEMS


def load_data(caches: dict[str, Path], batch_size: int, window_frames: int,
              epochs: int, learning_rate: float):
    manifests, configs, splits, datasets = {}, {}, {}, {}
    for stem in STEMS:
        cache = caches[stem]
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("feature_version") != FEATURE_VERSION or manifest.get("stem") != stem:
            raise ValueError(f"Incompatible {stem} cache at {cache}")
        cfg = replace(Config(**manifest["config"]), batch_size=batch_size,
                      window_frames=window_frames, epochs=epochs,
                      learning_rate=learning_rate)
        files = split_files(cache, cfg)
        dataset = WindowDataset(files["train"], cfg)
        if not dataset:
            raise ValueError(f"No training windows for {stem}")
        manifests[stem], configs[stem], splits[stem], datasets[stem] = manifest, cfg, files, dataset
    return manifests, configs, splits, datasets


def shared_cache_identity(manifests: dict, batch_size: int, window_frames: int,
                          steps_per_stem: int, learning_rate: float, *, combined=False) -> str:
    fields = {"manifests": {stem: manifest_identity(manifests[stem]) for stem in STEMS},
              "sampling": "shuffled-vocal-pairs-v1",
              "vocal_evidence": manifests["vocals"].get("vocal_evidence"),
              "batch_size": batch_size, "window_frames": window_frames,
              "steps_per_stem": steps_per_stem, "learning_rate": learning_rate}
    if combined:
        fields["paired_half_v1"] = {s: manifests[s]["isolated_train"] for s in ("guitar", "piano")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()


def training_pairs(manifests, caches):
    """Map training inputs to their aligned alternatives without modifying splits."""
    pairs = {}
    for stem in ("guitar", "piano"):
        rows = manifests[stem].get("isolated_train", [])
        if not rows or len(set(rows)) != len(rows):
            raise ValueError(f"Missing or duplicate training pairs for {stem}")
        for name in rows:
            if (not name.startswith("train_") or Path(name).name != name or
                    manifests[stem]["file_splits"].get(name) != "train"):
                raise ValueError(f"Invalid training pair: {name}")
            path = caches[stem] / f"{name}.npz"
            pair = path.parent / "isolated" / path.name
            if not pair.is_file():
                raise FileNotFoundError(pair)
            pairs[path] = pair
    return pairs


def paired_schedule(schedule, datasets, pairs, seed, epoch):
    """Swap half of the eligible windows per instrument using an independent RNG."""
    batches, counts = [], {}
    eligible = {stem: [] for stem in ("guitar", "piano")}
    for step, (stem, indices) in enumerate(schedule):
        windows = [datasets[stem].windows[i] for i in indices]
        batches.append((stem, windows))
        if stem in eligible:
            eligible[stem].extend((step, j) for j, (path, _) in enumerate(windows) if path in pairs)
    for stem, positions in eligible.items():
        if len(positions) < 2:
            raise ValueError(f"Too few eligible windows for {stem} combined training")
        chosen = random.Random(f"{seed}/{epoch}/{stem}").sample(positions, len(positions) // 2)
        for step, j in chosen:
            windows = batches[step][1]
            path, start = windows[j]
            windows[j] = (pairs[path], start)
        total = sum(len(w) for s, w in batches if s == stem)
        counts[stem] = dict(eligible=len(positions), isolated=len(chosen), demucs=total-len(chosen))
    return batches, counts


def training_schedule(datasets: dict, steps_per_stem: int, batch_size: int,
                      seed: int, epoch: int, evidence: dict | None = None):
    """Fixed balanced order makes mid-epoch resume independent of loader state."""
    generator = torch.Generator().manual_seed(seed + epoch)

    def shuffled(pool):
        if not pool:
            raise ValueError("Empty training pool")
        while True:
            for i in torch.randperm(len(pool), generator=generator).tolist():
                yield pool[i]

    streams = {stem: shuffled(range(len(datasets[stem]))) for stem in STEMS}
    if evidence:
        pools = {False: [], True: []}
        for i, (path, _) in enumerate(datasets["vocals"].windows):
            pools[evidence[path.stem]["instrumental"]].append(i)
        singing, negatives = shuffled(pools[False]), shuffled(pools[True])

        def balanced():
            while True:
                yield next(singing)
                yield next(negatives)

        streams["vocals"] = balanced()
    for _ in range(steps_per_stem):
        for index in torch.randperm(len(STEMS), generator=generator).tolist():
            stem = STEMS[index]
            yield stem, [next(streams[stem]) for _ in range(batch_size)]


def score_stem(outputs, files, cfg, evidence=None, floor=None, threshold=None, decoder=None):
    """Use the same level check as inference. Keep singing and leakage scores separate."""
    singing, negatives, gated = [], [], []
    blocked = 0
    for output, path in zip(outputs, files, strict=True):
        if evidence:
            row = evidence[path.stem]
            if reject_vocals(row["db"], floor):
                output = (np.zeros_like(output[0]), *output[1:])
                blocked += int(not row["instrumental"])
            (negatives if row["instrumental"] else singing).append(output)
        gated.append(output)
    options = THRESHOLDS if threshold is None else (threshold,)
    chosen, scores = max(((t, summarize(gated, t, cfg, decoder=decoder)) for t in options),
                         key=lambda pair: (pair[1]["note"]["f1"], pair[1]["frame"]["f1"]))
    if evidence:
        false_notes = summarize(negatives, chosen, cfg, decoder=decoder)["note"]["fp"]
        minutes = sum(max(0, o[0].shape[-1] - 1) for o in negatives) * cfg.frame_seconds / 60
        scores["singing_note"] = summarize(singing, chosen, cfg, decoder=decoder)["note"]
        scores["instrumental"] = {
            "clips": len(negatives), "minutes": minutes, "false_notes": false_notes,
            "false_notes_per_minute": false_notes / minutes if minutes else None,
            "before_level_check": summarize([o for o, p in zip(outputs, files)
                                             if evidence[p.stem]["instrumental"]], chosen, cfg,
                                            decoder=decoder)["note"]["fp"]}
        scores["singing_clips_blocked"] = blocked
    return chosen, scores


def evaluate(model, splits, configs, device, evidence=None, floor=None, *,
             split="val", fixed=None, decoders=None):
    result, thresholds = {}, {}
    for stem in STEMS:
        files = splits[stem][split]
        outputs = predictions(model, files, device, stem=stem)
        threshold, scores = score_stem(outputs, files, configs[stem],
                                      evidence if stem == "vocals" else None, floor,
                                      fixed[stem] if fixed is not None else None,
                                      (decoders or {}).get(stem))
        result[stem] = scores
        thresholds[stem] = threshold
    macro = sum(result[stem]["note"]["f1"] for stem in STEMS) / len(STEMS)
    return macro, thresholds, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guitar-cache", type=Path, required=True)
    parser.add_argument("--aux-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("shared_plain", "shared_gated"), required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=0, help="0 trains all requested epochs")
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--combined", action="store_true",
                        help="Replace half the paired guitar and piano windows with aligned sources")
    parser.add_argument("--calibrate", action="store_true",
                        help="Tune note boundaries once on validation after epoch selection")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-frames", type=int, default=256)
    parser.add_argument("--steps-per-stem", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--max-runtime-minutes", type=float, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validation-only", action="store_true", help="Keep the test split sealed")
    args = parser.parse_args()
    if (args.epochs < 1 or not 0 <= args.min_epochs <= args.epochs or args.patience < 0
            or args.batch_size < 1 or args.window_frames < 16
            or args.steps_per_stem < 1 or args.learning_rate <= 0
            or args.checkpoint_every < 1 or args.max_runtime_minutes < 0):
        parser.error("Training sizes and learning rate must be positive")
    caches = {stem: args.guitar_cache if stem == "guitar" else args.aux_cache / stem
              for stem in STEMS}
    manifests, configs, splits, datasets = load_data(
        caches, args.batch_size, args.window_frames, args.epochs, args.learning_rate)
    pairs = training_pairs(manifests, caches) if args.combined else {}
    cache_identity = shared_cache_identity(manifests, args.batch_size, args.window_frames,
                                           args.steps_per_stem, args.learning_rate,
                                           combined=args.combined)
    seed = configs["guitar"].seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_transcriber("pitched", args.variant, configs["guitar"].pitches).to(device)
    model.pitch_offsets = {stem: cfg.midi_min for stem, cfg in configs.items()}
    evidence = manifests["vocals"].get("vocal_evidence")
    floor = fit_vocal_floor(evidence, manifests["vocals"]["file_splits"]) if evidence else None
    if evidence:
        print("Vocal level floor (dB relative to mix)", floor, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    onset_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.0, device=device), reduction="none")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / f"{args.variant}.pt"
    last_checkpoint = args.output / f"{args.variant}_last.pt"
    status_path = args.output / f"{args.variant}_status.json"
    start_epoch, start_step, loss_sum, loss_count = 1, 0, 0.0, 0
    best, best_checkpoint, history = -1.0, None, []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (saved.get("checkpoint_format") != CHECKPOINT_FORMAT
                or saved.get("feature_version") != FEATURE_VERSION
                or saved.get("cache_identity") != cache_identity
                or saved.get("variant") != args.variant):
            raise ValueError("Shared resume checkpoint differs from this model or dataset")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch, start_step = saved["epoch"], saved["next_step"]
        loss_sum, loss_count = saved["loss_sum"], saved["loss_count"]
        best, best_checkpoint, history = saved["best_f1"], saved["best_checkpoint"], saved["history"]
        random.setstate(saved["rng_python"])
        np.random.set_state(saved["rng_numpy"])
        torch.set_rng_state(saved["rng_torch"].cpu())
        if device.type == "cuda" and saved.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(saved["rng_cuda"])
        if best_checkpoint is not None:
            atomic_torch_save(best_checkpoint, checkpoint)
        print(f"Resuming {args.variant} at epoch {start_epoch}, step {start_step}", flush=True)

    def save_progress(epoch, next_step, running_loss, batches):
        atomic_torch_save({
            "checkpoint_format": CHECKPOINT_FORMAT, "feature_version": FEATURE_VERSION,
            "cache_identity": cache_identity, "variant": args.variant,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "next_step": next_step,
            "loss_sum": running_loss, "loss_count": batches,
            "best_f1": best, "best_checkpoint": best_checkpoint, "history": history,
            "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }, last_checkpoint)

    def write_status(state, epoch, next_step):
        status_path.write_text(json.dumps({"status": state, "epoch": epoch,
                                           "next_step": next_step,
                                           "checkpoint": str(last_checkpoint)}, indent=2),
                               encoding="utf-8")

    started = time.monotonic()
    if start_epoch > args.epochs and best_checkpoint is not None:
        save_progress(start_epoch, start_step, loss_sum, loss_count)
    for epoch in range(start_epoch, args.epochs + 1):
        if should_stop(history, args.patience, "val_macro_note_f1", args.min_epochs):
            save_progress(epoch, 0, 0.0, 0)
            break
        schedule = list(training_schedule(datasets, args.steps_per_stem,
                                          args.batch_size, seed, epoch, evidence))
        if args.combined:
            schedule, counts = paired_schedule(schedule, datasets, pairs, seed, epoch)
        first_step = start_step if epoch == start_epoch else 0
        if first_step > len(schedule):
            raise ValueError("Resume step exceeds the epoch schedule")
        model.train()
        running_loss = loss_sum if epoch == start_epoch else 0.0
        batches = loss_count if epoch == start_epoch else 0
        for step in range(first_step, len(schedule)):
            stem, indices = schedule[step]
            if args.combined:
                examples = [datasets[stem].load_window(*window) for window in indices]
            else:
                examples = [datasets[stem][i] for i in indices]
            x, y, onset, valid = (torch.stack([example[part] for example in examples]).to(device)
                                  for part in range(4))
            optimizer.zero_grad(set_to_none=True)
            note_prob, onset_logits = model(x, stem=stem)
            loss = training_loss(note_prob, onset_logits, y, onset, valid, onset_loss, "pitched")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach().cpu())
            batches += 1
            next_step = step + 1
            timed_out = (args.max_runtime_minutes > 0 and
                         (time.monotonic() - started) / 60 >= args.max_runtime_minutes)
            if next_step % args.checkpoint_every == 0 or timed_out:
                save_progress(epoch, next_step, running_loss, batches)
            if timed_out:
                write_status("paused", epoch, next_step)
                print(f"Paused at epoch {epoch}, step {next_step}", flush=True)
                return
        model.eval()
        macro, thresholds, validation = evaluate(model, splits, configs, device, evidence, floor)
        row = {"epoch": epoch, "loss": running_loss / max(1, batches),
               "val_macro_note_f1": macro,
               "val_note_f1_by_stem": {stem: validation[stem]["note"]["f1"] for stem in STEMS}}
        if args.combined:
            row["training_windows"] = counts
        if evidence:
            row["vocal_false_notes_per_minute"] = validation["vocals"]["instrumental"]["false_notes_per_minute"]
            row["singing_note_f1"] = validation["vocals"]["singing_note"]["f1"]
        history.append(row)
        print(json.dumps(row), flush=True)
        if macro > best:
            best = macro
            best_checkpoint = {"model": copy.deepcopy(model.state_dict()),
                               "feature_version": FEATURE_VERSION, "task": "pitched",
                               "variant": args.variant, "stem": "shared",
                               "configs": {stem: configs[stem].to_dict() for stem in STEMS},
                               "thresholds": thresholds, "cache_identity": cache_identity,
                               "epoch": epoch}
            if evidence:
                best_checkpoint["vocal_floor_db"] = floor
            atomic_torch_save(best_checkpoint, checkpoint)
        save_progress(epoch + 1, 0, 0.0, 0)
        write_status("in_progress", epoch + 1, 0)
    if best_checkpoint is None:
        raise ValueError("No completed epoch available")
    model.load_state_dict(best_checkpoint["model"])
    model.eval()
    calibration = None
    if args.calibrate:
        from .calibration import calibrate
        best_checkpoint, calibration = calibrate(model, best_checkpoint, splits, device, evidence)
        atomic_torch_save(best_checkpoint, checkpoint)
    chosen = dict(fixed=best_checkpoint["thresholds"], decoders=best_checkpoint.get("decoders"))
    final_f1, _, validation = evaluate(model, splits, configs, device, evidence, floor, **chosen)
    scores = None
    if not args.validation_only:
        _, _, scores = evaluate(model, splits, configs, device, evidence, floor,
                                split="test", **chosen)
    report = {"variant": args.variant, "best_epoch": best_checkpoint["epoch"],
              "validation_macro_note_f1": final_f1, "validation": validation,
              "selection_macro_note_f1": best, "calibration": calibration,
              "stopped_early": len(history) < args.epochs, "patience": args.patience,
              "combined": args.combined, "min_epochs": args.min_epochs,
              "decoders": best_checkpoint.get("decoders", {}),
              "test": scores, "history": history, "thresholds": best_checkpoint["thresholds"],
              "vocal_floor_db": floor}
    (args.output / f"{args.variant}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"variant": args.variant,
                      "test_note_f1": {s: v["note"]["f1"] for s, v in scores.items()} if scores else None},
                     indent=2), flush=True)
    write_status("complete", len(history) + 1, 0)


if __name__ == "__main__":
    main()
