# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photometric compensation gradients, allocation and canonical reconstruction."""

from __future__ import annotations

import json

import numpy as np
import pytest
from _gpu_testkit import get_slang_session
from PIL import Image
from plyfile import PlyData

from trainer.backend.compute.fixed_point import FIXED_POINT_INT32, INT32_DEFINE, fixed_point_format
from trainer.backend.memory.buffers import PPISP_PARAMS
from trainer.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes
from trainer.common.color import srgb_to_linear
from trainer.common.metrics import psnr
from trainer.data.colmap import load_colmap
from trainer.data.ply import load_ply
from trainer.frontend.app import TrainingApplication
from trainer.frontend.cli import parse_args


@pytest.mark.parametrize("force_int32", [False, True], ids=["native", "cas"])
def test_ppisp_backward_matches_finite_differences(gpu_device, force_int32) -> None:
    width, height = 65, 69
    session = get_slang_session(gpu_device, {INT32_DEFINE: "1"} if force_int32 else None)
    pipeline = TrainingPipeline(gpu_device, width, height, max_splats=1, max_sort_pairs=128,
                                ppisp_views=(1, 3), slang_session=session)
    r = pipeline.buffers.ppisp
    output = pipeline.buffers.raster.output_image
    gradient = pipeline.buffers.loss.image_gradient
    isp = pipeline.ppisp
    args = dict(max_splats=1, max_sort_pairs=128, width=width, height=height, sh_degree=0)
    planned = estimate_pipeline_bytes(pipeline.shared_data_module, **args)
    assert estimate_pipeline_bytes(pipeline.shared_data_module, ppisp_view_count=0, **args) == planned
    assert estimate_pipeline_bytes(pipeline.shared_data_module, ppisp_view_count=2, **args) - planned == (
        width * height * 16 + sum(buf.storage.size for buf in (r.params, r.moments, r.gradients)))

    rng = np.random.default_rng(42)
    rgba = rng.uniform(-0.15, 1.15, (height, width, 4)).astype(np.float32)
    # Keep the finite-difference interval within each branch of the sRGB transfer.
    rgb = rgba[..., :3]
    rgb[(rgb > 0.02) & (rgb < 0.06)] = 0.02
    rgba[..., 3] = rng.uniform(0.1, 0.9, (height, width))
    seed = rng.uniform(-1.0, 1.0, rgba.shape).astype(np.float32)
    seed[rng.random((height, width)) < 0.6] = 0.0
    seed[::3, ::3, :3] = 0.0
    params = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.34, 0.12, -0.02, 0.05, 0.04, -0.10],
        [0.08, 0.03, -0.02, 0.00, -0.08, 0.06],
    ], dtype=np.float32)
    slot = 1

    def forward(pixels, values):
        output.copy_from_numpy(pixels)
        r.params.copy_from_numpy(values.ravel())
        isp.record_forward(output, slot)
        return r.image.to_numpy()

    np.testing.assert_allclose(forward(rgba, np.zeros_like(params)), rgba, atol=3e-7)
    rendered = forward(rgba, params)
    np.testing.assert_array_equal(rendered[..., 3], rgba[..., 3])
    assert not np.array_equal(rendered[..., :3], rgba[..., :3])
    np.testing.assert_array_equal(output.to_numpy(), rgba)
    gradient.copy_from_numpy(seed)
    isp.record_backward(output, gradient, slot)
    canonical = gradient.to_numpy()
    fmt = fixed_point_format(session)
    raw = r.gradients.to_numpy()
    assert raw.dtype == fmt.dtype
    values = raw.view(np.float32) if fmt is FIXED_POINT_INT32 else raw / fmt.scale
    sums = values.reshape(-1, PPISP_PARAMS).sum(axis=0)
    np.testing.assert_array_equal(canonical[..., 3], seed[..., 3])
    np.testing.assert_array_equal(canonical[np.all(seed == 0.0, axis=-1)], 0.0)

    eps = 0.001
    for channel in range(4):
        delta = np.zeros_like(rgba)
        delta[..., channel] = eps
        hi = forward(rgba + delta, params)[..., channel]
        lo = forward(rgba - delta, params)[..., channel]
        expected = (hi - lo) * seed[..., channel] / (2 * eps)
        np.testing.assert_allclose(canonical[..., channel], expected, atol=4e-4, rtol=2e-3)

    for channel in range(PPISP_PARAMS):
        delta = np.zeros_like(params)
        delta[slot, channel] = eps
        hi = forward(rgba, params + delta)
        lo = forward(rgba, params - delta)
        expected = np.sum((hi - lo) * seed, dtype=np.float64) / (2 * eps)
        assert sums[channel] == pytest.approx(expected, abs=0.004, rel=0.003)


def _write_exposure_scene(device, root):
    size = 40
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    images_dir = root / "images"
    images_dir.mkdir()
    (sparse / "cameras.txt").write_text(f"1 PINHOLE {size} {size} 38 38 20 20\n")
    translations = [(-0.03, 0.0), (-0.20, 0.06), (0.13, 0.10), (0.06, -0.15),
                    (0.04, 0.02), (-0.13, -0.10), (0.17, -0.05), (0.03, 0.19)]
    (sparse / "images.txt").write_text("".join(
        f"{i + 1} 1 0 0 0 {x} {y} 0 1 {i:02}.png\n0 0 -1\n"
        for i, (x, y) in enumerate(translations)))

    rng = np.random.default_rng(14)
    x, y = np.meshgrid(np.linspace(-0.9, 0.9, 5), np.linspace(-0.9, 0.9, 5))
    points = np.column_stack((x.ravel(), y.ravel(), rng.uniform(2.6, 3.0, x.size)))
    colors = rng.integers(65, 165, size=points.shape)
    (sparse / "points3D.txt").write_text("".join(
        f"{i + 1} {x} {y} {z} {r} {g} {b} 0.1\n"
        for i, ((x, y, z), (r, g, b)) in enumerate(zip(points, colors))))
    scene = load_colmap(root)
    truth = dict(scene.initial_points, log_scales=np.log(rng.uniform(0.18, 0.28, points.shape)).astype(np.float32),
                 opacities=rng.uniform(0.65, 0.9, len(points)).astype(np.float32))
    renderer = TrainingPipeline(device, size, size, max_splats=32, max_sort_pairs=1024,
                                initial_state=truth, viewer_only=True)
    # Mean-zero EV and chromaticity stops across the training views. Views 0 and 4 are held out.
    stops = np.array([
        [0.0, 0.0, 0.0], [1.2, 0.40, -0.28], [-0.6, -0.25, 0.16], [-0.6, -0.12, 0.08],
        [0.0, 0.0, 0.0], [1.2, 0.24, -0.32], [-0.6, -0.08, 0.15], [-0.6, -0.19, 0.21],
    ])
    for entry, (ev, red, blue) in zip(scene.images, stops):
        renderer.render(entry.camera)
        linear = srgb_to_linear(renderer.read_output_image()[..., :3])
        linear *= np.exp2(ev + np.array([red, -red - blue, blue]))
        rgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        Image.fromarray(np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)).save(
            images_dir / entry.image_name)
    return stops


@pytest.mark.parametrize("renderer", ["tiled", "higs"])
def test_ppisp_improves_canonical_heldout_and_exports_standard_ply(
    gpu_device, tmp_path, monkeypatch, renderer,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("trainer.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("trainer.frontend.app.available_bytes", lambda *_: None)
    root = tmp_path / "exposure_scene"
    stops = _write_exposure_scene(gpu_device, root)
    scores = []
    for toggle in ("--no-ppisp", "--ppisp"):
        args = parse_args([
            "--scene", str(root), "--no-viewer", "--downsample", "1", "--no-stereo-init",
            "--renderer", renderer,
            "--no-auto-lens", "--no-mip-splatting", "--densify-mode", "none",
            "--sh-degree", "0", "--init-opacity", "0.55", "--iters", "650",
            "--max-splats", "32", "--max-sort-pairs", "1024", "--adam-moments", "fp32",
            "--stbn-pixel-fraction", "0.5", "--stbn-source", "white",
            "--eval-holdout-stride", "4", "--evaluation", "--eval-every", "650",
            "--final-test-psnr", "--run-report", "--save-ply", "--run-name", toggle[2:], toggle,
        ])
        app = TrainingApplication(args)
        app.prepare_training_context()
        app.run_training_and_post(hold_viewer=False)
        pipeline, scene = app.pipeline, app.scene_context
        assert pipeline.raster_config.higs == (renderer == "higs")
        score = json.loads((app.paths.root / "test_psnr.json").read_text())["psnr_srgb"]
        report = json.loads((app.paths.root / "run_report.json").read_text())
        assert report["config"]["renderer"] == renderer
        sweep = json.loads((app.paths.root / "eval_curve.jsonl").read_text())
        assert score == report["quality"]["psnr_srgb"] == sweep["psnr_srgb"]
        scores.append(score)
        if not args.ppisp:
            assert pipeline.buffers.ppisp is None
            assert all("ppisp" not in path for path, _ in pipeline.kernels._kernels)
            continue

        assert scene.test_indices == [0, 4]
        np.testing.assert_allclose(stops[scene.train_indices].mean(axis=0), 0.0, atol=1e-8)
        params = pipeline.buffers.ppisp.params.to_numpy().reshape(-1, PPISP_PARAMS)
        centered = params[:-1] - params[-1]
        np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=2e-6)
        np.testing.assert_allclose(centered[:, :3], stops[scene.train_indices], atol=0.25)

        path = app.paths.root / "output.ply"
        assert PlyData.read(path).comments == []
        assert list(path.parent.glob("*.ply")) == [path]
        viewer = TrainingPipeline(gpu_device, scene.width, scene.height, max_splats=32,
                                  max_sort_pairs=1024, viewer_only=True, initial_state=load_ply(path))
        manual_scores = []
        for index in scene.test_indices:
            camera = scene.colmapScene.images[index].camera
            pipeline.render(camera)
            canonical = np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0)
            target = app.targets.srgb[index]
            manual_scores.append(psnr(canonical, target))
            brightness_ev = np.log2(srgb_to_linear(canonical).mean() / srgb_to_linear(target).mean())
            assert abs(brightness_ev) < 0.15
            viewer.render(camera)
            np.testing.assert_allclose(viewer.read_output_image()[..., :3], canonical, atol=2e-6)
        assert score == pytest.approx(np.mean(manual_scores))
    assert scores[1] >= scores[0] + 4.0, scores
