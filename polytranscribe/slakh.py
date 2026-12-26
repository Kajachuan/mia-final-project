"""Path conventions shared by the Slakh readers."""

from pathlib import Path, PureWindowsPath


def source_dir(track: Path, directory: str) -> Path:
    """Resolve exported Slakh sources within the current track only."""
    normalized = directory.replace("\\", "/")
    relative = Path(normalized)
    if ".." in relative.parts:
        raise ValueError(f"Invalid source directory: {directory}")
    # Some redux exports retain a generator path, including an unrelated
    # track number. The distributed MIDI and stems belong to this track.
    canonical = {"midi": "MIDI", "stems": "stems"}.get(relative.name.lower())
    parent = relative.parent.name
    if canonical and parent.startswith("Track") and parent[5:].isdigit():
        return track / canonical
    if relative.anchor or PureWindowsPath(normalized).drive:
        raise ValueError(f"Unexpected external source directory: {directory}")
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
