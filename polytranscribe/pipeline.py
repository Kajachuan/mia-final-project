"""Separate a mixture once, then transcribe five instrument-specific stems."""

import argparse
import json
from pathlib import Path

import torch

from .infer import midi_events, transcribe_stem, write_multitrack_midi
from .separate import MODEL, separate
from .stems import TARGET_STEMS


SHARED_VARIANTS = ("shared_gated", "shared_plain")


def checkpoint_paths(models_root: Path, shared_variant: str | None = None) -> dict[str, Path]:
    if shared_variant is not None and shared_variant not in SHARED_VARIANTS:
        raise ValueError(f"Unknown shared variant: {shared_variant}")
    # Preserve the historical preference when both are present. An explicit
    # choice must never silently fall back to another network.
    variant = shared_variant or next((v for v in SHARED_VARIANTS
                                      if (models_root / f"{v}.pt").is_file()), None)
    shared = models_root / f"{variant}.pt" if variant else None
    paths = {stem: (models_root / "drums" / "advanced.pt" if stem == "drums" else
                    shared if shared else models_root / stem / "advanced_gated.pt")
             for stem in TARGET_STEMS}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing instrument checkpoints: {missing}")
    for stem, path in paths.items():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if path == shared:
            if (payload.get("stem") != "shared" or payload.get("variant") != variant
                    or stem not in payload.get("configs", {})
                    or stem not in payload.get("thresholds", {})):
                raise ValueError(f"Shared checkpoint cannot transcribe {stem}: {path}")
        elif payload.get("stem", "guitar") != stem:
            raise ValueError(f"Checkpoint {path} does not belong to {stem}")
        if (payload.get("task", "pitched") == "drums") != (stem == "drums"):
            raise ValueError(f"Checkpoint task does not match {stem}: {path}")
    return paths


def transcribe_mix(audio: Path, models_root: Path, output_dir: Path, *,
                   shared_variant: str | None = None) -> dict:
    """Demucs runs once; `other` is saved but never assigned musical notes."""
    models = checkpoint_paths(models_root, shared_variant)
    shared = models["guitar"] == models["vocals"]
    output_dir.mkdir(parents=True, exist_ok=True)
    stems = separate(audio, output_dir / "stems")
    note_counts = {}
    estimated = {}
    for stem in TARGET_STEMS:
        midi_path = output_dir / f"{stem}.mid"
        if stem != "drums" and shared:
            note_counts[stem] = transcribe_stem(stems[stem], models[stem], midi_path, stem,
                                               mixture=audio if stem == "vocals" else None)
        else:
            note_counts[stem] = transcribe_stem(stems[stem], models[stem], midi_path)
        estimated[stem] = midi_events(midi_path)
    midi_path = output_dir / "five_stems.mid"
    write_multitrack_midi(estimated, midi_path)
    result = {
        "input": str(audio.resolve()),
        "separator": MODEL,
        "stems": {name: str(path) for name, path in stems.items()},
        "transcribed_stems": list(TARGET_STEMS),
        "excluded_stem": "other",
        "shared_variant": models["guitar"].stem if shared else None,
        "checkpoints": {stem: str(path.resolve()) for stem, path in models.items()},
        "midi": str(midi_path.resolve()),
        "note_counts": note_counts,
    }
    (output_dir / "pipeline.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def transcribe_guitar_mix(audio: Path, checkpoint: Path, output_dir: Path) -> dict:
    """Retain the single-guitar ablation for comparison with five-stem MIDI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stems = separate(audio, output_dir / "stems")
    midi_path = output_dir / "guitar.mid"
    count = transcribe_stem(stems["guitar"], checkpoint, midi_path)
    result = {"input": str(audio.resolve()), "separator": MODEL,
              "stems": {name: str(path) for name, path in stems.items()},
              "transcribed_stems": ["guitar"], "excluded_stem": "other",
              "checkpoint": str(checkpoint.resolve()),
              "midi": str(midi_path.resolve()), "note_counts": {"guitar": count}}
    (output_dir / "pipeline.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="Music mixture to separate")
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--models-root", type=Path,
                        help="Directory with shared checkpoints and drums/advanced.pt")
    parser.add_argument("--shared-variant", choices=SHARED_VARIANTS,
                        help="Explicitly select the shared transcriber under --models-root")
    models.add_argument("--checkpoint", type=Path,
                        help="Legacy one-guitar ablation checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.shared_variant and not args.models_root:
        parser.error("--shared-variant requires --models-root")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = (transcribe_mix(args.audio, args.models_root, args.output_dir,
                             shared_variant=args.shared_variant)
              if args.models_root else transcribe_guitar_mix(args.audio, args.checkpoint, args.output_dir))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
