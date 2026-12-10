# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import numpy as np
import pytest

from trainer.backend.compute.execution import CLUSTER_SIZE
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.sh import sh_rest_coeffs
from trainer.config.config import AdamLRs, AppearanceConfig, RasterConfig, RegularizationConfig
from trainer.data.dataset import simple_camera


@pytest.mark.parametrize("degree,mip,regularization", [(0, False, 0.0), (3, True, 0.02)])
def test_higs_fused_adam_matches_separate_steps(gpu_device, degree, mip, regularization):
    n = 2 * CLUSTER_SIZE
    means = np.tile([0, 0, 3], (n, 1)).astype(np.float32)
    means[:CLUSTER_SIZE, 0] = np.linspace(-0.35, 0.35, CLUSTER_SIZE)
    means[CLUSTER_SIZE:, 0] = 100
    initial = dict(
        means=means, log_scales=np.full((n, 3), -2.0, dtype=np.float32),
        rot_quats=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        opacities=np.full(n, 0.05, dtype=np.float32),
        color_logits=np.tile([0.4, -3.0, 0.17], (n, 1)).astype(np.float32),
        features_rest=np.full((n, 3 * sh_rest_coeffs(degree)), 0.02, dtype=np.float32),
        filter_3d=np.full(n, 0.01, dtype=np.float32) if mip else None,
    )
    camera = simple_camera(65, 35, eye=(0, 0, 0), target=(0, 0, 1))
    lrs = AdamLRs(mean=0.001, scale=0.001, rot=0.001, opacity=0.001, color=0.001, sh_rest=0.001)
    results = []
    for fused in (False, True):
        pipeline = TrainingPipeline(
            gpu_device, 65, 35, max_splats=n, max_sort_pairs=512,
            raster_config=RasterConfig(higs=True, higs_fused_adam=fused, mip_enabled=mip),
            appearance_config=AppearanceConfig(sh_degree=degree),
            regularization_config=RegularizationConfig(opacity_weight=regularization, scale_weight=regularization),
        )
        pipeline.load_snapshot(**initial)
        before = pipeline.primitives.read()
        pipeline.set_active_sh_degree(degree)
        pipeline.targets.set_image(np.full((35, 65, 3), 0.7, dtype=np.float32))
        for _ in range(3):
            pipeline.train_step(camera, lrs=lrs)
        pipeline.runtime.wait_for_idle()
        after = pipeline.primitives.read()
        assert pipeline.optimizer.step_count == 3
        assert np.any(after["mean"][:CLUSTER_SIZE] != before["mean"][:CLUSTER_SIZE])
        np.testing.assert_array_equal(after[CLUSTER_SIZE:], before[CLUSTER_SIZE:])
        rest = pipeline.primitives.read_features_rest(n) if degree else None
        results.append((after, rest))

    (stock, stock_rest), (fused, fused_rest) = results
    for field in stock.dtype.names:
        np.testing.assert_allclose(fused[field], stock[field], atol=3e-6, rtol=2e-6, err_msg=field)
    if degree:
        np.testing.assert_array_equal(fused_rest, stock_rest)
