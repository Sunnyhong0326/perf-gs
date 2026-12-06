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


def test_higs_matches_flat_fp32_compositor(gpu_device):
    count = HIGS_BATCH_SIZE + 1
    higs = TrainingPipeline(
        gpu_device, 1, 1, max_splats=count, max_sort_pairs=count,
        viewer_only=True, raster_config=RasterConfig(higs=True),
    )
    hardness = np.float32(1.4)
    opacity = np.full(count, 0.0045, dtype=np.float32)
    opacity[::7] = 0.006
    sh0 = np.zeros((count, 3), dtype=np.float32)
    sh0[::2, 0] = 1.3
    sh0[1::2, 1] = 1.3
    higs.load_snapshot(
        means=np.repeat([[0, 0, 3]], count, axis=0).astype(np.float32),
        log_scales=np.full((count, 3), -2.0, dtype=np.float32),
        rot_quats=np.repeat([[1, 0, 0, 0]], count, axis=0).astype(np.float32),
        opacities=opacity, color_logits=sh0,
    )
    higs.set_extinction_hardness(hardness)
    higs.render(simple_camera(1, 1, eye=(0, 0, 0), target=(0, 0, 1)))
    assert higs.read_higs_counts() == (count, 2)

    one = np.float32(1)
    rgb = np.zeros(3, dtype=np.float32)
    transmit = one
    colors = np.float32(0.5) + np.float32(np.sqrt(1 / (4 * np.pi))) * sh0
    for alpha, color in zip(opacity, colors, strict=True):
        remaining = (one - alpha) ** hardness
        rgb += color * (one - remaining) * transmit
        transmit *= remaining
    expected = np.append(rgb, one - transmit)
    np.testing.assert_allclose(higs.read_output_image()[0, 0], expected, atol=1e-4, rtol=0)


def test_higs_batch_overflow_is_reported_and_next_frame_recovers(gpu_device):
    higs = _pipeline(gpu_device, higs=True)
    _load(higs, 4)
    hierarchy = higs.buffers.raster.higs
    capacity = hierarchy.capacity
    # Normally allocation guarantees enough batches for any valid pair stream.
    hierarchy.capacity = 0
    with pytest.raises(RuntimeError, match=r"macro pairs, [1-9]\d*/0 batches"):
        higs.render(_camera())
    np.testing.assert_array_equal(
        higs.read_output_image(),
        np.broadcast_to([1, 0, 1, 1], (35, 65, 4)),
    )
    hierarchy.capacity = capacity
    higs.render(_camera())
    assert higs.read_higs_counts()[1] > 0
    assert np.count_nonzero(higs.read_output_image()[..., 3]) > 0
