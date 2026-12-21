#!/usr/bin/env python3
"""Run pinned Wav2ARKit ONNX and emit calibrated OpenXR motion curves."""
from __future__ import annotations

import json
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from gnm_gaussian_avatar.audio import (
    ARKIT_52,
    OPENXR_68,
    calibrate_and_smooth_arkit,
    map_arkit_to_openxr,
)


MODEL = Path("models/wav2arkit/wav2arkit_cpu.onnx")
MODEL_REVISION = "48b7d27"


def read_pcm16_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
            raise ValueError("Expected mono signed 16-bit PCM WAV")
        rate = reader.getframerate()
        audio = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
    return audio.astype(np.float32) / 32768.0, rate


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/audio_demo/audio_curves.npz"))
    args = parser.parse_args()
    audio, sample_rate = read_pcm16_mono(args.audio)
    if sample_rate != 16_000:
        raise ValueError(f"Wav2ARKit requires 16 kHz input, got {sample_rate}")
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    raw = session.run(["blendshapes"], {"audio_waveform": audio[None]})[0][0]
    inference_seconds = time.perf_counter() - t0
    if raw.shape[1] != len(ARKIT_52):
        raise ValueError(f"Model returned {raw.shape}, expected 52 ARKit channels")
    smooth, calibration = calibrate_and_smooth_arkit(raw, audio, sample_rate=sample_rate)
    openxr, mapping = map_arkit_to_openxr(smooth, OPENXR_68)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    timestamps = np.arange(len(raw), dtype=np.float32) / 30.0
    np.savez_compressed(
        args.output, timestamps=timestamps, arkit_raw=raw.astype(np.float32),
        arkit_smoothed=smooth.astype(np.float32), openxr=openxr.astype(np.float32),
    )
    active = {
        name: float(np.max(openxr[:, i]))
        for i, name in enumerate(OPENXR_68) if np.max(openxr[:, i]) >= 0.01
    }
    report = {
        "audio": str(args.audio),
        "audio_duration_seconds": len(audio) / sample_rate,
        "audio_sample_rate_hz": sample_rate,
        "provider": session.get_providers(),
        "model": "Wav2ARKit ONNX; revision " + MODEL_REVISION,
        "model_license": "Apache-2.0 (model card)",
        "model_input_channels": 1,
        "model_output": {"frames": int(len(raw)), "frame_rate_hz": 30, "arkit_channels": int(raw.shape[1])},
        "inference_seconds": inference_seconds,
        "real_time_factor": inference_seconds / (len(audio) / sample_rate),
        "curve_file": str(args.output),
        "mapped_channel_count": len(ARKIT_52) - len(mapping["unmapped_arkit_channels"]),
        "unmapped_arkit_channels": mapping["unmapped_arkit_channels"],
        "unmapped_openxr_channels": mapping["unmapped_openxr_channels"],
        "active_openxr_channel_maxima": active,
        "calibration": calibration,
        "note": "Audio expression inference is learned; OpenXR mapping is explicit project calibration. Head pose is a separate GNM input.",
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
