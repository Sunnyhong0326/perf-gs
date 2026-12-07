# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import numpy as np
import pytest
from _pipeline_testkit import TestPipeline

from trainer.backend.compute.execution import HIGS_BATCH_SIZE
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.config.config import AdamLRs, RasterConfig
from trainer.data.dataset import simple_camera


def _pipeline(device, *, higs, max_sort_pairs=4096, viewer_only=True, partition=False):
    return TrainingPipeline(
        device, 65, 35, max_splats=HIGS_BATCH_SIZE + 1,
        max_sort_pairs=max_sort_pairs, viewer_only=viewer_only,
        raster_config=RasterConfig(higs=higs, higs_partition=partition),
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


@pytest.mark.parametrize("partition", [False, True])
def test_higs_matches_flat_tile_order_with_ragged_edges(gpu_device, partition):
    camera = _camera()
    tiled = _pipeline(gpu_device, higs=False)
    higs = _pipeline(gpu_device, higs=True, partition=partition)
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


def test_higs_training_preserves_the_projected_footprint(gpu_device):
    footprints = []
    count = 4
    for higs in (False, True):
        pipeline = _pipeline(gpu_device, higs=higs, viewer_only=False)
        _load(pipeline, count)
        pipeline.render(_camera())
        records = pipeline.buffers.raster.projected_2d.storage.to_numpy().view(np.float32)
        # Projected2DGaussian stores the center and covariance before depth.
        footprints.append(records.reshape(pipeline.max_splats, -1)[:count, :5])
    assert np.isfinite(footprints).all()
    assert np.all(footprints[0][:, [2, 4]] > 0)
    np.testing.assert_array_equal(footprints[1], footprints[0])


@pytest.mark.parametrize("partition", [False, True])
def test_higs_pair_overflow_is_reported(gpu_device, partition):
    higs = _pipeline(gpu_device, higs=True, max_sort_pairs=1, partition=partition)
    _load(higs, 4)
    with pytest.raises(RuntimeError, match="HiGS capacity exceeded"):
        higs.render(_camera())
    np.testing.assert_array_equal(
        higs.read_output_image(),
        np.broadcast_to([1, 0, 1, 1], (35, 65, 4)),
    )


def test_higs_segmented_sort_matches_stable_assembly(gpu_device):
    capacity = 8193
    camera = simple_camera(1, 1, eye=(0, 0, 0), target=(0, 0, 1))
    rng = np.random.default_rng(81)
    means = np.zeros((capacity, 3), dtype=np.float32)
    means[:, 2] = rng.integers(2, 10, size=capacity)
    for partition in (False, True):
        pipeline = TrainingPipeline(
            gpu_device, 1, 1, max_splats=capacity, max_sort_pairs=capacity, viewer_only=True,
            raster_config=RasterConfig(higs=True, higs_partition=partition),
        )
        pipeline.load_snapshot(
            means=means,
            log_scales=np.full((capacity, 3), -2.0, dtype=np.float32),
            rot_quats=np.tile([1, 0, 0, 0], (capacity, 1)).astype(np.float32),
            opacities=np.full(capacity, 0.008, dtype=np.float32),
            color_logits=np.zeros((capacity, 3), dtype=np.float32),
        )
        for count in (0, 1, 1024, 1025, 2048, 2049, 4096, 4097, 8192, capacity, 0):
            pipeline.buffers.primitive.active_count.copy_from_numpy(np.array([count], dtype=np.uint32))
            pipeline.render(camera)
            assert pipeline.read_higs_counts()[0] == count
            sorted_ids = pipeline.rasterizer.sorted_values.storage.to_numpy().view(np.uint32)[:count]
            expected = np.argsort(means[:count, 2], kind="stable")
            np.testing.assert_array_equal(sorted_ids, expected)


@pytest.mark.parametrize("partition,queue", [(True, False), (False, True), (True, True)])
def test_higs_partition_and_replay_queue_match_training_gradients(gpu_device, partition, queue):
    count = 21
    rng = np.random.default_rng(6)
    means = np.ones((count, 3), dtype=np.float32)
    means[:, :2] = rng.uniform(-1.5, 1.5, (count, 2))
    means[:, 2] = rng.uniform(2.5, 3.5, count)
    seed = rng.uniform(-1, 1, (35, 65, 4)).astype(np.float32)
    frames, gradients, segments = [], [], []
    for new_partition, new_queue in ((False, False), (partition, queue)):
        pipeline = TestPipeline(
            gpu_device, 65, 35, max_splats=count, max_sort_pairs=128,
            raster_config=RasterConfig(higs=True, higs_partition=new_partition,
                                       higs_replay_queue=new_queue),
        )
        pipeline.load_snapshot(
            means=means,
            log_scales=np.full((count, 3), -1.0, dtype=np.float32),
            rot_quats=np.tile([1, 0, 0, 0], (count, 1)).astype(np.float32),
            opacities=np.full(count, 0.5, dtype=np.float32),
            color_logits=np.zeros((count, 3), dtype=np.float32),
        )
        pipeline.render(_camera())
        frames.append(pipeline.read_output_image())
        raster = pipeline.buffers.raster
        pairs, _ = pipeline.read_higs_counts()
        segments.append((
            raster.tile_start.storage.to_numpy().view(np.uint32),
            raster.tile_end.storage.to_numpy().view(np.uint32),
            pipeline.rasterizer.sorted_values.storage.to_numpy().view(np.uint32)[:pairs],
        ))
        pipeline.buffers.loss.image_gradient.copy_from_numpy(seed)
        pipeline.run_backward()
        gradients.append(pipeline.read_gradients())
    np.testing.assert_array_equal(frames[0], frames[1])
    if partition:
        old_start, old_end, old_ids = segments[0]
        new_start, new_end, new_ids = segments[1]
        live = old_start != old_end
        np.testing.assert_array_equal(new_end - new_start, old_end - old_start)
        np.testing.assert_array_equal(new_start[live], old_start[live])
        np.testing.assert_array_equal(new_ids, old_ids)
    assert any(np.any(values) for values in gradients[0].values())
    for name in gradients[0]:
        np.testing.assert_array_equal(gradients[0][name], gradients[1][name], err_msg=name)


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


@pytest.mark.parametrize("partition", [False, True])
@pytest.mark.parametrize("buffered", [False, True])
def test_higs_training_overflow_leaves_optimizer_and_splats_unchanged(gpu_device, partition, buffered):
    pipeline = TrainingPipeline(
        gpu_device, 65, 35, max_splats=8, max_sort_pairs=1,
        raster_config=RasterConfig(higs=True, higs_partition=partition, higs_buffered_readback=buffered),
    )
    _load(pipeline, 4)
    before = pipeline.primitives.read()
    with pytest.raises(RuntimeError, match="HiGS capacity exceeded"):
        pipeline.train_step(_camera(), lrs=AdamLRs())
    np.testing.assert_array_equal(pipeline.primitives.read(), before)
    assert pipeline.iteration == 0


@pytest.mark.parametrize("channel", ["red", "alpha", "background"])
def test_higs_backward_reaches_the_second_batch(gpu_device, channel):
    count = HIGS_BATCH_SIZE + 1
    pipeline = TestPipeline(
        gpu_device, 1, 1, max_splats=count, max_sort_pairs=count,
        raster_config=RasterConfig(higs=True),
    )
    alpha = 0.0045
    pipeline.load_snapshot(
        means=np.repeat([[0, 0, 3]], count, axis=0).astype(np.float32),
        log_scales=np.full((count, 3), -2.0, dtype=np.float32),
        rot_quats=np.repeat([[1, 0, 0, 0]], count, axis=0).astype(np.float32),
        opacities=np.full(count, alpha, dtype=np.float32),
        color_logits=np.zeros((count, 3), dtype=np.float32),
    )
    pipeline.render(simple_camera(1, 1, eye=(0, 0, 0), target=(0, 0, 1)))
    assert pipeline.read_higs_counts() == (count, 2)
    partials = pipeline.buffers.raster.higs.partials
    assert partials.storage.size == 16 * partials.shape[0]
    seed = np.zeros((1, 1, 4), dtype=np.float32)
    if channel == "background":
        # The loss uses red + (1 - alpha) * 0.25, with upstream derivative 8.
        seed[0, 0] = [8, 0, 0, -2]
    else:
        seed[0, 0, 0 if channel == "red" else 3] = 8
    pipeline.buffers.loss.image_gradient.copy_from_numpy(seed)
    pipeline.run_backward()
    gradients = pipeline.read_gradients()
    if channel == "red":
        grads = gradients["color_r"]
        expected = 8 * np.sqrt(1 / (4 * np.pi)) * alpha * (1 - alpha) ** np.arange(count)
    else:
        grads = gradients["opacity"]
        opacity_seed = 2 if channel == "background" else 8
        expected = opacity_seed * alpha * (1 - alpha) ** count
    scale = fixed_point_format(pipeline.slang_session).scale
    assert grads[-1] > 0
    np.testing.assert_allclose(grads, expected, rtol=1e-5, atol=1.1 / scale)


def test_higs_backward_skips_batches_behind_opaque_pixels(gpu_device):
    count = HIGS_BATCH_SIZE + 1
    pipeline = TestPipeline(
        gpu_device, 1, 1, max_splats=count, max_sort_pairs=count,
        raster_config=RasterConfig(higs=True),
    )
    pipeline.load_snapshot(
        means=np.repeat([[0, 0, 3]], count, axis=0).astype(np.float32),
        log_scales=np.full((count, 3), -2.0, dtype=np.float32),
        rot_quats=np.repeat([[1, 0, 0, 0]], count, axis=0).astype(np.float32),
        opacities=np.full(count, 0.5, dtype=np.float32),
        color_logits=np.zeros((count, 3), dtype=np.float32),
    )
    pipeline.render(simple_camera(1, 1, eye=(0, 0, 0), target=(0, 0, 1)))
    assert pipeline.read_higs_counts() == (count, 2)
    raster = pipeline.buffers.raster
    assert raster.gaussian_count_per_pixel.to_numpy().item() == 1
    reached_end, final_t_bits = raster.higs.pixel_boundaries.to_numpy().reshape(-1, 2)[0]
    assert reached_end == 1
    assert final_t_bits.view(np.float32) == pytest.approx(0.5 ** 32, rel=1e-5, abs=0)
    assert pipeline.read_output_image()[0, 0, 3] == 1
    pipeline.buffers.loss.image_gradient.copy_from_numpy(
        np.array([[[8, 0, 0, 0]]], dtype=np.float32))
    pipeline.run_backward()
    red = pipeline.read_gradients()["color_r"]
    assert red[0] > 0
    np.testing.assert_array_equal(red[32:], 0)
