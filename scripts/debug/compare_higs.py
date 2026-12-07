# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Compare fixed-model tile and HiGS renders with Graphdeco cameras.json poses."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from trainer.backend.compute.device import create_device
from trainer.backend.compute.timing import StepTimer
from trainer.backend.memory.budget import allocated_bytes
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.sh import sh_degree_from_rest_floats
from trainer.config.config import AppearanceConfig, RasterConfig
from trainer.data.colmap import _projection_matrix
from trainer.data.dataset import Camera
from trainer.data.ply import load_ply


def _camera(entry, width, height):
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = np.asarray(entry["rotation"], dtype=np.float32).T
    view[:3, 3] = -view[:3, :3] @ entry["position"]
    projection = _projection_matrix(
        entry["fx"] * width / entry["width"], entry["fy"] * height / entry["height"],
        width / 2, height / 2, width, height,
    )
    return Camera(view, projection, (width, height))


def _render(pipeline, timer, camera):
    timer.begin_step()
    start = perf_counter()
    with pipeline.commands.recording("compare_frame"):
        with pipeline.commands.marker_group("frame"):
            pipeline.rasterize(camera)
    pipeline.runtime.wait_for_idle()
    wall_ms = (perf_counter() - start) * 1000
    timing = timer.read()
    if pipeline.buffers.sort.stats.to_numpy().view(np.uint32)[1]:
        raise RuntimeError(f"Sort overflow at {camera.image_size}")
    return {"wall_ms": wall_ms, **timing.markers_ms,
            **({"kernels_ms": timing.kernels_ms} if timer.kernel_timing else {})}


def _counts(pipeline):
    if pipeline.raster_config.higs:
        pairs, batches = pipeline.read_higs_counts()
        hierarchy = pipeline.buffers.raster.higs
        masks = hierarchy.active_masks.to_numpy().view(np.uint32)[:batches]
        return {"macro_pairs": pairs, "batches": batches,
                "active_batch_tiles": sum(int(mask).bit_count() for mask in masks)}
    counts, _, _, _ = pipeline.read_bin_debug()
    return {"tile_pairs": int(counts.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--backend", choices=("vulkan", "d3d12"), default="vulkan")
    parser.add_argument("--max-sort-pairs", type=int)
    parser.add_argument("--higs-partition", action="store_true")
    parser.add_argument("--views", type=int, nargs="+", default=[0])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--kernel-timing", action="store_true",
                        help="Record GPU timestamps for each compute dispatch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.width, args.height, args.frames) <= 0 or args.warmup < 0:
        parser.error("dimensions and timed frames must be positive, and warmup nonnegative")

    entries = json.loads(args.cameras.read_text(encoding="utf-8"))
    if any(not 0 <= index < len(entries) for index in args.views):
        parser.error("view indices must be in cameras.json order")
    load_start = perf_counter()
    snapshot = load_ply(args.ply)
    load_ms = (perf_counter() - load_start) * 1000
    rest = snapshot["features_rest"]
    degree = sh_degree_from_rest_floats(rest.shape[1]) if rest is not None else 0
    device = create_device(args.backend)
    pipelines, timers, setup_ms = {}, {}, {}
    for name in ("tiled", "higs"):
        start = perf_counter()
        pipelines[name] = TrainingPipeline(
            device, args.width, args.height, max_splats=len(snapshot["means"]),
            max_sort_pairs=args.max_sort_pairs, viewer_only=True, initial_state=snapshot,
            appearance_config=AppearanceConfig(sh_degree=degree),
            raster_config=RasterConfig(
                higs=name == "higs", mip_enabled="filter_3d" in snapshot,
                higs_partition=name == "higs" and args.higs_partition,
                kernel_size=snapshot.get("mip_kernel_size", 0.3),
            ),
        )
        pipelines[name].set_active_sh_degree(snapshot.get("active_sh_degree", degree))
        timers[name] = StepTimer(device, kernel_timing=args.kernel_timing)
        pipelines[name].commands.timer = timers[name]
        device.wait_for_idle()
        setup_ms[name] = (perf_counter() - start) * 1000

    report = {
        "ply": str(args.ply.resolve()), "cameras": str(args.cameras.resolve()),
        "backend": args.backend, "adapter": device.info.adapter_name,
        "higs_partition": args.higs_partition,
        "dimensions": [args.width, args.height], "warmup": args.warmup,
        "load_ms": load_ms, "setup_ms": setup_ms,
        "buffers": {name: allocated_bytes(pipe.buffers) for name, pipe in pipelines.items()},
        "views": [],
    }
    for index in args.views:
        camera = _camera(entries[index], args.width, args.height)
        samples = {name: [] for name in pipelines}
        for frame in range(args.warmup + args.frames):
            names = ("tiled", "higs") if frame % 2 == 0 else ("higs", "tiled")
            for name in names:
                timing = _render(pipelines[name], timers[name], camera)
                if frame >= args.warmup:
                    samples[name].append(timing)
        reference, actual = (pipe.read_output_image() for pipe in pipelines.values())
        if not all(np.isfinite(image).all() and np.any(image[..., 3])
                   for image in (reference, actual)):
            raise RuntimeError(f"Empty or non-finite render at camera {index}")
        error = actual - reference
        report["views"].append({
            "index": index, "name": entries[index]["img_name"],
            "max_abs_rgba": float(np.max(np.abs(error))),
            "rmse_rgba": float(np.sqrt(np.mean(error**2))),
            "counts": {name: _counts(pipe) for name, pipe in pipelines.items()},
            "samples_ms": samples,
        })
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
