"""Path conventions shared by the Slakh readers."""

from pathlib import Path


def source_dir(track: Path, directory: str) -> Path:
    """Slakh redux uses TrackXXXXX/MIDI, BabySlakh can use just MIDI."""
    relative = Path(directory.replace("\\", "/"))
    if relative.parts[:1] == (track.name,):
        relative = Path(*relative.parts[1:])
    return track / relative


def track_dirs(root: Path) -> list[Path]:
    """On Kaggle, list the official splits without walking every stems/MIDI tree."""
    splits = [root / name for name in ("train", "validation", "test")]
    if all(folder.is_dir() for folder in splits):
        groups = [list(folder.glob("Track[0-9]*")) for folder in splits]
        if all(groups):
            return [track for group in groups for track in group if track.name[5:].isdigit()]
    return [path.parent for path in root.rglob("metadata.yaml") if "omitted" not in path.parts]
