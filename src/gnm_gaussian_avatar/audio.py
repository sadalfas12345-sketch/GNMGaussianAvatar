"""ARKit audio-expression to GNM OpenXR channel calibration and mapping."""

from __future__ import annotations

import numpy as np

ARKIT_52 = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight", "tongueOut",
)

OPENXR_68 = (
    "brow_lowerer_l", "brow_lowerer_r", "cheek_puff_l", "cheek_puff_r",
    "cheek_raiser_l", "cheek_raiser_r", "cheek_suck_l", "cheek_suck_r",
    "chin_raiser_b", "chin_raiser_t", "dimpler_l", "dimpler_r",
    "eyes_closed_l", "eyes_closed_r", "eyes_look_down_l", "eyes_look_down_r",
    "eyes_look_left_l", "eyes_look_left_r", "eyes_look_right_l", "eyes_look_right_r",
    "eyes_look_up_l", "eyes_look_up_r", "inner_brow_raiser_l", "inner_brow_raiser_r",
    "jaw_drop", "jaw_sideways_left", "jaw_sideways_right", "jaw_thrust",
    "lid_tightener_l", "lid_tightener_r", "lip_corner_depressor_l", "lip_corner_depressor_r",
    "lip_corner_puller_l", "lip_corner_puller_r", "lip_funneler_lb", "lip_funneler_lt",
    "lip_funneler_rb", "lip_funneler_rt", "lip_pressor_l", "lip_pressor_r",
    "lip_pucker_l", "lip_pucker_r", "lip_stretcher_l", "lip_stretcher_r",
    "lip_suck_lb", "lip_suck_lt", "lip_suck_rb", "lip_suck_rt",
    "lip_tightener_l", "lip_tightener_r", "lips_toward", "lower_lip_depressor_l",
    "lower_lip_depressor_r", "mouth_left", "mouth_right", "nose_wrinkler_l",
    "nose_wrinkler_r", "outer_brow_raiser_l", "outer_brow_raiser_r", "upper_lid_raiser_l",
    "upper_lid_raiser_r", "upper_lip_raiser_l", "upper_lip_raiser_r", "tongue_out",
    "tongue_left", "tongue_right", "tongue_up", "tongue_down",
)

# Each output channel is sourced by a learned ARKit score. Symmetric ARKit
# controls are split evenly where OpenXR represents left and right separately.
ARKIT_TO_OPENXR: dict[str, tuple[tuple[str, float], ...]] = {
    "browDownLeft": (("brow_lowerer_l", 1.0),),
    "browDownRight": (("brow_lowerer_r", 1.0),),
    "browInnerUp": (("inner_brow_raiser_l", .5), ("inner_brow_raiser_r", .5)),
    "browOuterUpLeft": (("outer_brow_raiser_l", 1.0),),
    "browOuterUpRight": (("outer_brow_raiser_r", 1.0),),
    "cheekPuff": (("cheek_puff_l", .5), ("cheek_puff_r", .5)),
    "cheekSquintLeft": (("cheek_raiser_l", 1.0),),
    "cheekSquintRight": (("cheek_raiser_r", 1.0),),
    "eyeBlinkLeft": (("eyes_closed_l", 1.0),),
    "eyeBlinkRight": (("eyes_closed_r", 1.0),),
    "eyeLookDownLeft": (("eyes_look_down_l", 1.0),),
    "eyeLookDownRight": (("eyes_look_down_r", 1.0),),
    "eyeLookInLeft": (("eyes_look_right_l", 1.0),),
    "eyeLookInRight": (("eyes_look_left_r", 1.0),),
    "eyeLookOutLeft": (("eyes_look_left_l", 1.0),),
    "eyeLookOutRight": (("eyes_look_right_r", 1.0),),
    "eyeLookUpLeft": (("eyes_look_up_l", 1.0),),
    "eyeLookUpRight": (("eyes_look_up_r", 1.0),),
    "eyeSquintLeft": (("lid_tightener_l", 1.0),),
    "eyeSquintRight": (("lid_tightener_r", 1.0),),
    "eyeWideLeft": (("upper_lid_raiser_l", 1.0),),
    "eyeWideRight": (("upper_lid_raiser_r", 1.0),),
    "jawForward": (("jaw_thrust", 1.0),),
    "jawLeft": (("jaw_sideways_left", 1.0),),
    "jawOpen": (("jaw_drop", 1.0),),
    "jawRight": (("jaw_sideways_right", 1.0),),
    "mouthClose": (("lip_pressor_l", .5), ("lip_pressor_r", .5)),
    "mouthDimpleLeft": (("dimpler_l", 1.0),),
    "mouthDimpleRight": (("dimpler_r", 1.0),),
    "mouthFrownLeft": (("lip_corner_depressor_l", 1.0),),
    "mouthFrownRight": (("lip_corner_depressor_r", 1.0),),
    "mouthFunnel": (("lip_funneler_lt", .5), ("lip_funneler_lb", .5), ("lip_funneler_rt", .5), ("lip_funneler_rb", .5)),
    "mouthLeft": (("mouth_left", 1.0),),
    "mouthLowerDownLeft": (("lower_lip_depressor_l", 1.0),),
    "mouthLowerDownRight": (("lower_lip_depressor_r", 1.0),),
    "mouthPressLeft": (("lip_pressor_l", 1.0),),
    "mouthPressRight": (("lip_pressor_r", 1.0),),
    "mouthPucker": (("lip_pucker_l", .5), ("lip_pucker_r", .5)),
    "mouthRight": (("mouth_right", 1.0),),
    "mouthRollLower": (("lip_suck_lb", .5), ("lip_suck_rb", .5)),
    "mouthRollUpper": (("lip_suck_lt", .5), ("lip_suck_rt", .5)),
    "mouthShrugLower": (("lip_suck_lb", .5), ("lip_suck_rb", .5)),
    "mouthShrugUpper": (("lip_suck_lt", .5), ("lip_suck_rt", .5)),
    "mouthSmileLeft": (("lip_corner_puller_l", 1.0),),
    "mouthSmileRight": (("lip_corner_puller_r", 1.0),),
    "mouthStretchLeft": (("lip_stretcher_l", 1.0),),
    "mouthStretchRight": (("lip_stretcher_r", 1.0),),
    "mouthUpperUpLeft": (("upper_lip_raiser_l", 1.0),),
    "mouthUpperUpRight": (("upper_lip_raiser_r", 1.0),),
    "noseSneerLeft": (("nose_wrinkler_l", 1.0),),
    "noseSneerRight": (("nose_wrinkler_r", 1.0),),
    "tongueOut": (("tongue_out", 1.0),),
}


def calibrate_and_smooth_arkit(
    scores: np.ndarray,
    audio: np.ndarray,
    *,
    sample_rate: int = 16_000,
    frame_rate: float = 30.0,
    tau_seconds: float = 0.06,
) -> tuple[np.ndarray, dict[str, object]]:
    """Remove a measured quiet baseline, cap outliers and EMA-smooth scores."""
    scores = np.asarray(scores, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if scores.ndim != 2 or scores.shape[1] != 52:
        raise ValueError(f"Expected (frames,52) ARKit scores, got {scores.shape}")
    edges = np.linspace(0, len(audio), scores.shape[0] + 1, dtype=np.int64)
    rms = np.array([
        np.sqrt(np.mean(np.square(audio[edges[i]:edges[i + 1]])))
        if edges[i + 1] > edges[i] else 0.0
        for i in range(scores.shape[0])
    ], dtype=np.float32)
    quiet = rms < 0.01
    if quiet.sum() >= 3:
        baseline = np.median(scores[quiet], axis=0)
        baseline_source = "median Wav2ARKit scores during input windows below -40 dBFS"
    else:
        baseline = np.percentile(scores, 5, axis=0)
        baseline_source = "per-channel fifth percentile; fewer than three quiet windows"
    calibrated = np.maximum(scores - baseline[None, :], 0.0)
    p99 = np.percentile(calibrated, 99, axis=0)
    gains = np.minimum(1.0, 0.8 / np.maximum(p99, 0.8)).astype(np.float32)
    calibrated = np.clip(calibrated * gains[None, :], 0.0, 1.0)
    alpha = 1.0 - np.exp(-1.0 / (frame_rate * tau_seconds))
    smoothed = np.empty_like(calibrated)
    smoothed[0] = calibrated[0]
    for i in range(1, len(calibrated)):
        smoothed[i] = smoothed[i - 1] + alpha * (calibrated[i] - smoothed[i - 1])
    report = {
        "calibration_baseline_source": baseline_source,
        "quiet_window_count": int(quiet.sum()),
        "quiet_threshold_dbfs": -40.0,
        "per_channel_baseline": baseline.tolist(),
        "per_channel_gain": gains.tolist(),
        "smoothing_tau_seconds": tau_seconds,
        "ema_alpha_at_frame_rate": float(alpha),
        "input_rms_dbfs_min": float(20 * np.log10(max(float(rms.min()), 1e-8))),
        "input_rms_dbfs_max": float(20 * np.log10(max(float(rms.max()), 1e-8))),
    }
    return smoothed, report


def map_arkit_to_openxr(scores: np.ndarray, openxr_names: tuple[str, ...]) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Map learned ARKit scores to OpenXR channels, merging by max."""
    scores = np.asarray(scores, dtype=np.float32)
    if scores.shape[-1] != len(ARKIT_52):
        raise ValueError(f"Expected {len(ARKIT_52)} channels, got {scores.shape[-1]}")
    index = {name: i for i, name in enumerate(openxr_names)}
    output = np.zeros((*scores.shape[:-1], len(openxr_names)), dtype=np.float32)
    mapped_arkit: set[str] = set()
    mapped_openxr: set[str] = set()
    for source_index, source_name in enumerate(ARKIT_52):
        targets = ARKIT_TO_OPENXR.get(source_name, ())
        for target_name, weight in targets:
            if target_name not in index:
                raise ValueError(f"Mapping target missing from GNM OpenXR names: {target_name}")
            j = index[target_name]
            output[..., j] = np.maximum(output[..., j], scores[..., source_index] * weight)
            mapped_arkit.add(source_name)
            mapped_openxr.add(target_name)
    return output, {
        "unmapped_arkit_channels": sorted(set(ARKIT_52) - mapped_arkit),
        "unmapped_openxr_channels": sorted(set(openxr_names) - mapped_openxr),
    }
