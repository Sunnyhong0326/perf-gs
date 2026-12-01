# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import numpy as np
import pytest

from trainer.backend.compute.execution import HIGS_BATCH_SIZE
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.config.config import RasterConfig
from trainer.data.dataset import simple_camera


def _pipeline(device, *, higs, max_sort_pairs=4096):
    return TrainingPipeline(
        device, 65, 35, max_splats=HIGS_BATCH_SIZE + 1,
        max_sort_pairs=max_sort_pairs, viewer_only=True, raster_config=RasterConfig(higs=higs),
    )


def _camera():
    return simple_camera(65, 35, eye=(0, 0, 0), target=(0, 0, 1))


def _load(pipeline, count):
    means = np.repeat([[-3.12, 1.43, 3]], count, axis=0).astype(np.float32)
    colors = np.zeros((count, 3), dtype=np.float32)
    colors[::2, 0] = 1.3
    colors[1::2, 1] = 1.3
    pipeline.load_snapshot(
        means=means,
        log_scales=np.full((count, 3), -2.0, dtype=np.float32),
        rot_quats=np.repeat([[1, 0, 0, 0]], count, axis=0).astype(np.float32),
        opacities=np.full(count, 0.008, dtype=np.float32),
        color_logits=colors,
        natural_vignetting=0.35,
    )
    pipeline.set_extinction_hardness(1.4)


def test_higs_matches_flat_tile_order_with_ragged_edges(gpu_device):
    camera = _camera()
    tiled = _pipeline(gpu_device, higs=False)
    higs = _pipeline(gpu_device, higs=True)
    for count in (0, 1, HIGS_BATCH_SIZE - 1, HIGS_BATCH_SIZE, HIGS_BATCH_SIZE + 1, 0):
        if count:
            _load(tiled, count)
            _load(higs, count)
        else:
            empty = np.zeros(1, dtype=np.uint32)
            tiled.buffers.primitive.active_count.copy_from_numpy(empty)
            higs.buffers.primitive.active_count.copy_from_numpy(empty)
        tiled.render(camera)
        higs.render(camera)
        expected = tiled.read_output_image()
        actual = higs.read_output_image()
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
        pairs, batches = higs.read_higs_counts()
        if count:
            assert pairs > count
            assert batches * HIGS_BATCH_SIZE >= pairs
            assert np.count_nonzero(actual[..., 3]) > 0
        else:
            assert (pairs, batches) == (0, 0)
            assert np.count_nonzero(actual) == 0


def test_higs_pair_overflow_is_reported(gpu_device):
    higs = _pipeline(gpu_device, higs=True, max_sort_pairs=1)
    _load(higs, 4)
    with pytest.raises(RuntimeError, match="HiGS capacity exceeded"):
        higs.render(_camera())
    np.testing.assert_array_equal(
        higs.read_output_image(),
        np.broadcast_to([1, 0, 1, 1], (35, 65, 4)),
    )
