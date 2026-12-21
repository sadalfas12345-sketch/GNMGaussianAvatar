#!/usr/bin/env python3
"""Prepend a brief GNM smile pose to the cached learned speech curves/audio."""
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

from gnm_gaussian_avatar.audio import OPENXR_68


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, default=Path("outputs/audio_demo/speech_16k.wav"))
    parser.add_argument("--curves", type=Path, default=Path("outputs/audio_demo/audio_curves.npz"))
    parser.add_argument("--output-prefix", type=Path, default=Path("outputs/audio_demo/smile_then_speech"))
    parser.add_argument("--smile-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.smile_seconds <= 0:
        raise ValueError("smile-seconds must be positive")
    source = np.load(args.curves)
    n = int(round(args.smile_seconds * 30))
    smile = np.zeros((n, len(OPENXR_68)), np.float32)
    smile[:, OPENXR_68.index("lip_corner_puller_l")] = 0.7
    smile[:, OPENXR_68.index("lip_corner_puller_r")] = 0.7
    openxr = np.concatenate((smile, source["openxr"].astype(np.float32)), axis=0)
    timestamps = np.arange(len(openxr), dtype=np.float32) / 30.0
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    curve_path = args.output_prefix.with_name(args.output_prefix.name + "_curves.npz")
    arkit = np.zeros((n, 52), np.float32)
    np.savez_compressed(curve_path, timestamps=timestamps, openxr=openxr,
        arkit_raw=np.concatenate((arkit, source["arkit_raw"]), axis=0),
        arkit_smoothed=np.concatenate((arkit, source["arkit_smoothed"]), axis=0))

    audio_path = args.output_prefix.with_suffix(".wav")
    with wave.open(str(args.audio), "rb") as reader:
        params = reader.getparams()
        if params.framerate != 16000 or params.nchannels != 1 or params.sampwidth != 2:
            raise ValueError(f"Expected mono 16kHz PCM16 WAV, got {params}")
        pcm = reader.readframes(params.nframes)
    silence_frames = int(round(args.smile_seconds * 16000))
    silence = b"\0\0" * silence_frames
    with wave.open(str(audio_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(silence + pcm)
    print(f"audio={audio_path}")
    print(f"curves={curve_path}")
    print(f"smile_duration_seconds={n / 30:.3f}")
    print(f"speech_motion_source=existing learned Wav2ARKit curves ({len(source['openxr'])} frames)")


if __name__ == "__main__":
    main()
