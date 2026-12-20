#!/usr/bin/env python3
"""Small M5 benchmark of the pinned upstream msplat training/render API."""
import json
import resource
import argparse
import time
from pathlib import Path

import msplat


def peak_rss():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(n if __import__("sys").platform == "darwin" else n * 1024)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--downscale", type=float, default=2.0)
    args = parser.parse_args()
    source = Path("assets/msplat_reference_scene")
    if not (source / "transforms.json").exists():
        import subprocess, sys
        subprocess.run([sys.executable, "scripts/prepare_msplat_reference_scene.py"], check=True)
    output_dir = Path("outputs/msplat_baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dataset = msplat.load_dataset(str(source), downscale_factor=args.downscale, eval_mode=True, test_every=3)
    load_s = time.perf_counter() - t0
    config = msplat.TrainingConfig(
        iterations=args.steps, sh_degree=0, num_downscales=1, downscale_factor=args.downscale,
        refine_every=100, warmup_length=100, output="outputs/msplat_baseline.ply",
        bg_color=[0.0, 0.0, 0.0],
    )
    t0 = time.perf_counter()
    trainer = msplat.GaussianTrainer(dataset, config)
    init_s = time.perf_counter() - t0
    timings = []
    t0 = time.perf_counter()
    for _ in range(args.steps):
        stats = trainer.step()
        timings.append(float(stats.ms_per_step))
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    image = trainer.render(0)
    msplat.sync()
    first_render_s = time.perf_counter() - t0
    eval_metrics = trainer.evaluate()
    trainer.export_ply("outputs/msplat_baseline/head_gaussians.ply")
    trainer.save_checkpoint("outputs/msplat_baseline/head_checkpoint.msplat")
    # Measure actual completed render calls, including GPU synchronization and
    # image readback, rather than submission-only launch time.
    frames = 30
    t0 = time.perf_counter()
    for _ in range(frames):
        trainer.render(0)
    msplat.sync()
    steady_s = time.perf_counter() - t0
    from PIL import Image
    import numpy as np
    Path("outputs/msplat_baseline").mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(output_dir / "garden.png")
    report = {
        "host": "Apple M5",
        "backend": "upstream msplat 1.1.4 / Metal GPU",
        "source_revision": "6b819711fa7c90f054567cb4fb4937743367afdd",
        "source_scene": str(source),
        "dataset": {"training_views": dataset.num_train, "held_out_views": dataset.num_test, "downscale_factor": args.downscale},
        "run": {"training_steps": len(timings), "initialization_seconds": init_s, "training_loop_seconds": train_s, "step_ms_reported_by_msplat": timings, "first_completed_render_seconds": first_render_s, "render_frames": frames, "render_seconds": steady_s, "render_fps_including_readback": frames / steady_s, "render_shape": list(image.shape)},
        "dataset_load_seconds": load_s,
        "peak_process_rss_bytes": peak_rss(),
        "gpu_utilization": "Not exposed by msplat API; no OS-level utilization sample collected",
        "gpu_memory_peak": "Not exposed by msplat API; process RSS recorded separately",
        "held_out_metrics": eval_metrics,
        "scope": "Low-resolution appearance benchmark initialized from GNM cloud; not yet deformation-bound",
    }
    Path("benchmarks/msplat_m5.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    msplat.cleanup()


if __name__ == "__main__":
    main()
