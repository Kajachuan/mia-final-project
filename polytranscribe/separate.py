"""Demucs v4 source separation, matching the first stage of the reference paper."""

import argparse
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from demucs.apply import apply_model
from demucs.audio import convert_audio
from demucs.pretrained import get_model


STEMS = ("vocals", "drums", "bass", "other", "guitar", "piano")
MODEL = "htdemucs_6s"


def separate_waveform(model, waveform, sample_rate: int,
                      device: torch.device, *, refine_instruments=False,
                      return_baseline=False):
    """Separate an in-memory mixture with the same settings as file inference."""
    if waveform.shape[1] > 2:
        waveform = waveform.mean(axis=1, keepdims=True)
    mix = torch.from_numpy(waveform.T.copy())
    mix = convert_audio(mix, sample_rate, model.samplerate, model.audio_channels)
    reference = mix.mean(0)
    mean = reference.mean()
    std = reference.std().clamp_min(1e-8)
    normalized = ((mix - mean) / std)[None]

    def aligned_pass(offset, overlap):
        # Shift the window boundaries without rolling the end into the intro.
        padded = torch.nn.functional.pad(normalized, (offset, 0)) if offset else normalized
        with torch.no_grad():
            stems = apply_model(model, padded, device=device, shifts=0, split=True,
                                overlap=overlap)[0]
        return stems[..., offset:offset + mix.shape[-1]] * std + mean

    sources = aligned_pass(0, .25)
    result = dict(zip(model.sources, sources, strict=True))
    if set(result) != set(STEMS):
        raise ValueError(f"Unexpected htdemucs_6s sources: {sorted(result)}")
    if not refine_instruments:
        if return_baseline:
            raise ValueError("A paired comparison requires refinement")
        return result
    # Fixed delays make the comparison reproducible across checkpoints.
    refined = result.copy()
    for count, delay in enumerate((.19, .41), start=2):
        extra = aligned_pass(round(model.samplerate * delay), .5)
        for name in ("guitar", "piano"):
            refined[name] = torch.lerp(refined[name], extra[model.sources.index(name)], 1 / count)
    return (result, refined) if return_baseline else refined


def half_speed_bass(model, waveform, sample_rate, device):
    """Move the mixture down an octave *before* separation, then undo the shift."""
    slow = resample_poly(waveform, 2, 1, axis=0)
    estimate = separate_waveform(model, slow, sample_rate, device)["bass"]
    restored = resample_poly(estimate.detach().cpu().numpy(), 1, 2, axis=-1)
    return torch.from_numpy(restored.copy())


def separate(audio: Path, output_dir: Path, *, refine_instruments=False,
             rescue_bass=False) -> dict[str, Path]:
    """Run pretrained htdemucs_6s and return six stems; downloads weights on first use."""
    audio = audio.resolve()
    if not audio.is_file():
        raise FileNotFoundError(audio)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model = get_model(MODEL)
    model.eval()
    waveform, sample_rate = sf.read(audio, dtype="float32", always_2d=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sources = separate_waveform(model, waveform, sample_rate, device,
                                refine_instruments=refine_instruments)
    if rescue_bass:
        sources["bass_rescue"] = half_speed_bass(model, waveform, sample_rate, device)
    stem_dir = output_dir / (MODEL + ("_refined" if refine_instruments else "")) / audio.stem
    stem_dir.mkdir(parents=True, exist_ok=True)
    stems = {}
    for name, source in sources.items():
        path = stem_dir / f"{name}.wav"
        sf.write(path, source.T.cpu().numpy(), model.samplerate, subtype="FLOAT")
        stems[name] = path
    return stems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--refine-instruments", action="store_true")
    args = parser.parse_args()
    for name, path in separate(args.audio, args.output_dir,
                               refine_instruments=args.refine_instruments).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
