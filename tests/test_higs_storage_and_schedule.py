# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import numpy as np
import pytest

from trainer.backend.compute.device import create_slang_session
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.sh import sh_rest_coeffs
from trainer.config.config import AdamLRs, AppearanceConfig, RasterConfig
from trainer.data.dataset import simple_camera


def _scene(degree):
    means = np.tile([0.0, 0.0, 3.0], (64, 1)).astype(np.float32)
    means[:, 0] = np.linspace(-0.25, 0.25, 64)
    means[32:, 0] += 15
    n = len(means)
    return dict(
        means=means,
        log_scales=np.tile([-1.5, -2.1, -2.5], (n, 1)).astype(np.float32),
        rot_quats=np.tile([0.92388, 0.0, 0.0, 0.38268], (n, 1)).astype(np.float32),
        opacities=np.full(n, 0.52, dtype=np.float32),
        color_logits=np.tile([0.4, -1.5, 0.17], (n, 1)).astype(np.float32),
        features_rest=np.full((n, 3 * sh_rest_coeffs(degree)), 0.02, dtype=np.float32),
    )


@pytest.mark.parametrize("degree", [0, 3])
def test_deferred_sh_matches_dense_zero_gradient_steps(gpu_device, degree):
    cameras = [simple_camera(65, 35, eye=(x, 0, 0), target=(x, 0, 1)) for x in (0, 15)]
    session = create_slang_session(gpu_device, {"HIGS_FP16_STATE": "1", "ADAM_MOMENTS_BF16": "1"})
    results = []
    for deferred in (False, True):
        pipeline = TrainingPipeline(
            gpu_device, 65, 35, max_splats=64, max_sort_pairs=512, slang_session=session,
            raster_config=RasterConfig(higs=True, higs_fused_adam=True, higs_defer_sh=deferred),
            appearance_config=AppearanceConfig(sh_degree=degree),
        )
        pipeline.load_snapshot(**_scene(degree))
        assert pipeline.primitives.dtype["mean"].base == np.dtype("float32")
        assert pipeline.primitives.dtype["sh0"].base == np.dtype("float16")
        pipeline.targets.set_image(np.full((35, 65, 3), 0.7, dtype=np.float32))
        camera_order = [0, 1, 1, 0, 0, 0] if not degree else [0] + [1] * 66 + [0, 0]
        for step, camera in enumerate(camera_order):
            pipeline.set_active_sh_degree(0 if step == 2 else degree)
            rate = 0.006 / (step + 1)
            lrs = AdamLRs(mean=0, scale=0, rot=0, opacity=0, color=rate, sh_rest=rate)
            pipeline.train_step(cameras[camera], lrs=lrs)
        pipeline.runtime.wait_for_idle()
        dc = pipeline.primitives.read()["sh0"].astype(np.float32)
        rest = pipeline.primitives.read_features_rest(64) if degree else None
        results.append((dc, rest))
    np.testing.assert_array_max_ulp(results[0][0].astype(np.float16), results[1][0].astype(np.float16), maxulp=4)
    if degree:
        np.testing.assert_array_max_ulp(results[0][1].astype(np.float16), results[1][1].astype(np.float16), maxulp=4)


def test_cholesky_replay_matches_conic(gpu_device):
    scene = _scene(0)
    scene["means"][32:, 0] -= 15
    camera = simple_camera(129, 65, eye=(0, 0, 0), target=(0, 0, 1))
    results = []
    for defines in ({}, {"HIGS_CHOLESKY": "1"}):
        pipeline = TrainingPipeline(
            gpu_device, 129, 65, max_splats=64, max_sort_pairs=512,
            slang_session=create_slang_session(gpu_device, defines),
            raster_config=RasterConfig(higs=True, higs_fused_adam=True),
        )
        pipeline.load_snapshot(**scene)
        pipeline.targets.set_image(np.full((65, 129, 3), 0.7, dtype=np.float32))
        pipeline.train_step(camera, lrs=AdamLRs(0.001, 0.001, 0.001, 0.001, 0.001, 0.001))
        pipeline.runtime.wait_for_idle()
        results.append((pipeline.read_output_image(), pipeline.primitives.read()))

    np.testing.assert_allclose(results[0][0], results[1][0], rtol=3e-5, atol=3e-6)
    for field in results[0][1].dtype.names:
        np.testing.assert_allclose(results[0][1][field], results[1][1][field], rtol=1e-5, atol=4e-6, err_msg=field)
