# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tile-binned forward rasterization of the Gaussian primitives."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan, RadixSort
from trainer.backend.compute.execution import (
    CLUSTER_SIZE,
    HIGS_MACRO_HEIGHT,
    HIGS_MACRO_WIDTH,
    TILE_HEIGHT,
    TILE_WIDTH,
)
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    PrimitiveStorage,
    RasterResources,
    SphericalHarmonicsResources,
    ceil_div,
)
from trainer.backend.render.higs_partition import HiGSPartition
from trainer.common.lens import COS4_SRGB_EXPONENT
from trainer.config.config import IterationContextualVariables, RasterConfig
from trainer.data.dataset import Camera

_CAMERA_BYTES = 144   # CameraData: two 4x4 matrices + image size, padded to 16 bytes


class Rasterizer(ComputePass):
    """Projects, bins, depth-sorts and blends the splats of one view.

    Splats are depth-sorted once and their tile pairs emitted front to back, so the pair sort
    only orders tile indices. Keeps the uploaded camera and per-tile splat ids for the backward.
    """

    KERNELS = {
        "clear_textures": ("rasterize/tile_binned/clear.slang", "clearTextures"),
        "clear_tile_ranges": ("rasterize/tile_binned/tile_ranges.slang", "clearTileRanges"),
        "bin_count": ("rasterize/tile_binned/bin_count.slang", "binCount"),
        "gather_tile_counts": ("rasterize/tile_binned/depth_order.slang",
                               "gatherTileCountsByDepth"),
        "bin_emit": ("rasterize/tile_binned/bin_emit.slang", "binEmit"),
        "prepare_pair_args": ("densify/copy_active.slang", "prepareActiveCopyArgs"),
        "identify_tile_ranges": ("rasterize/tile_binned/tile_ranges.slang", "identifyTileRanges"),
    }
    TILE_KERNELS = {
        "bucket_count": ("rasterize/tile_binned/bucket_count.slang", "bucketCount"),
        "forward": ("rasterize/tile_binned/forward.slang", "forwardRasterize"),
    }
    HIGS_KERNELS = {
        "higs_prepare_pairs": ("rasterize/higs/forward.slang", "higsPreparePairs"),
        "higs_count": ("rasterize/higs/forward.slang", "higsCountBatches"),
        "higs_prepare": ("rasterize/higs/forward.slang", "higsPrepareBatches"),
        "higs_emit": ("rasterize/higs/forward.slang", "higsEmitBatches"),
        "higs_raster": ("rasterize/higs/forward.slang", "higsRasterize"),
        "higs_composite": ("rasterize/higs/forward.slang", "higsComposite"),
    }
    SH_KERNELS = {"sh_forward": ("rasterize/tile_binned/sh_forward.slang", "shForward")}
    CULL_KERNELS = {
        "build_cluster_aabb": ("rasterize/cluster_cull.slang", "buildClusterAABB"),
        "cull_clusters_frustum": ("rasterize/cluster_cull.slang", "cullClustersFrustum"),
    }

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 kernels: KernelLibrary, *, primitive: PrimitiveStorage,
                 raster: RasterResources, sh: SphericalHarmonicsResources | None,
                 scan: PrefixScan, sort: RadixSort, config: RasterConfig,
                 width: int, height: int, num_tiles_x: int, num_tiles_y: int,
                 capacity: int) -> None:
        extra = [self.HIGS_KERNELS if raster.higs is not None else self.TILE_KERNELS]
        if sh is not None:
            extra.append(self.SH_KERNELS)
        if config.cluster_cull:
            extra.append(self.CULL_KERNELS)
        super().__init__(commands, kernels, extra_kernels=extra)
        self._primitive = primitive
        self.raster = raster
        self._sh = sh
        self._scan = scan
        self._sort = sort
        self._depth_sort = RadixSort(commands, kernels, raster.depth_sort)
        self._partition = (HiGSPartition(commands, kernels)
                           if raster.higs is not None and raster.higs.partition is not None else None)
        self.config = config
        self.natural_vignetting: float = 0.0  # Existing False/True map to flat/full strength.
        self.width = width
        self.height = height
        self.num_tiles_x = num_tiles_x
        self.num_tiles_y = num_tiles_y
        bin_width, bin_height = (
            (HIGS_MACRO_WIDTH, HIGS_MACRO_HEIGHT) if raster.higs is not None else
            (TILE_WIDTH, TILE_HEIGHT)
        )
        self._bin_tile_size = spy.uint2(bin_width, bin_height)
        self._num_bins = ceil_div(width, bin_width) * ceil_div(height, bin_height)
        self._capacity = capacity
        self.camera_buffer = device.create_buffer(
            size=_CAMERA_BYTES,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            label="camera_data",
        )
        self.sorted_values = sort.resources.values

    @property
    def num_tiles(self) -> int:
        return self.num_tiles_x * self.num_tiles_y

    def upload_camera(self, camera: Camera) -> None:
        if camera.image_size != (self.width, self.height):
            raise ValueError(
                f"camera resolution {camera.image_size} does not match pipeline "
                f"resolution {(self.width, self.height)}")
        data = np.empty(36, dtype=np.float32)
        data[0:16] = camera.view_matrix.flatten()
        data[16:32] = camera.proj_matrix.flatten()
        data[32:34] = np.array([self.width, self.height], dtype=np.float32)
        data[34:36] = COS4_SRGB_EXPONENT * self.natural_vignetting, 0.0
        self.camera_buffer.copy_from_numpy(np.ascontiguousarray(data.view(np.uint8)))

    def record(self, camera: Camera, contextual: IterationContextualVariables,
               before_sh: Callable[[], None] | None = None) -> None:
        self.upload_camera(camera)
        k, r = self._k, self.raster
        primitive, config = self._primitive, self.config
        num_bins, capacity = self._num_bins, self._capacity
        hierarchy = r.higs

        with self._marker_group("clear"):
            if hierarchy is None:
                self._dispatch(k.clear_textures, "clear_textures",
                    thread_count=[self.width, self.height, 1],
                    output_image=r.output_image,
                    gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                    frame_dim=spy.uint2(self.width, self.height))
            self._dispatch(k.clear_tile_ranges, "clear_tile_ranges",
                thread_count=[num_bins, 1, 1],
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                num_tiles=num_bins)

        if config.cluster_cull:
            num_clusters = (capacity + CLUSTER_SIZE - 1) // CLUSTER_SIZE
            with self._marker_group("cluster_cull"):
                self._dispatch(k.build_cluster_aabb, "build_cluster_aabb",
                    thread_count=[num_clusters * CLUSTER_SIZE, 1, 1],
                    gaussians=primitive.values.storage,
                    num_gaussians_counter=primitive.active_count.storage,
                    cluster_aabb_min=r.cluster_aabb_min.storage,
                    cluster_aabb_max=r.cluster_aabb_max.storage,
                    max_splats=capacity,
                    num_clusters=num_clusters)
                self._dispatch(k.cull_clusters_frustum, "cull_clusters_frustum",
                    thread_count=[num_clusters, 1, 1],
                    cluster_aabb_min=r.cluster_aabb_min.storage,
                    cluster_aabb_max=r.cluster_aabb_max.storage,
                    camera=self.camera_buffer,
                    cluster_visible=r.cluster_visible.storage,
                    num_clusters=num_clusters)

        with self._marker_group("bin_count"):
            self._dispatch(k.bin_count, "bin_count",
                thread_count=[capacity, 1, 1],
                gaussians=primitive.values.storage,
                num_gaussians_counter=primitive.active_count.storage,
                camera=self.camera_buffer,
                projected_2d=r.projected_2d.storage,
                blend_data=r.blend_data.storage,
                tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                depth_keys=r.depth_sort.keys_lo.storage,
                depth_ids=r.depth_sort.values.storage,
                depth_count=r.depth_count.storage,
                cluster_visible=r.cluster_visible.storage,
                filter_3D=primitive.filter_3d.storage,
                mip_enabled=1 if config.mip_enabled else 0,
                kernel_size=config.kernel_size,
                z_near=config.z_near_cull,
                bin_tile_size=self._bin_tile_size,
                max_splats=capacity)

        if before_sh is not None:
            before_sh()
        if self._sh is not None:
            with self._marker_group("sh_forward"):
                self._dispatch(k.sh_forward, "sh_forward",
                    thread_count=[capacity, 1, 1],
                    gaussians=primitive.values.storage,
                    num_gaussians_counter=primitive.active_count.storage,
                    camera=self.camera_buffer,
                    features_rest=self._sh.features_rest.storage,
                    tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                    blend_data=r.blend_data.storage,
                    active_sh_degree=contextual.sh_degree,
                    rest_floats=self._sh.rest_floats,
                    max_splats=capacity)

        if self._partition is not None:
            self.sorted_values = self._partition.record(
                raster=r, camera=self.camera_buffer, scan=self._scan,
                sort=self._sort.resources, max_splats=capacity)
            self._record_higs(contextual.hardness_value)
            return

        with self._marker_group("depth_sort"):
            _, _, depth_sorted_ids = self._depth_sort.sort(r.depth_count, key_bits=32)
            self._dispatch(k.gather_tile_counts, "gather_tile_counts",
                thread_count=[capacity, 1, 1],
                depth_sorted_ids=depth_sorted_ids.storage,
                depth_count=r.depth_count.storage,
                tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                tile_count_by_depth=r.tile_count_by_depth.storage,
                max_splats=capacity)

        with self._marker_group("scan_tile_offsets"):
            self._scan.scan(n=capacity, in_buf=r.tile_count_by_depth,
                            out_buf=r.pair_offset_by_depth)

        pairs = self._sort.resources
        pair_count = self._scan.resources.total
        with self._marker_group("bin_emit"):
            args = r.depth_sort.dispatch_args  # depth sort is finished for this frame
            if hierarchy is None:
                self._dispatch(k.prepare_pair_args, "pair_dispatch_args", thread_count=[1, 1, 1],
                    count_buf=pair_count.storage, dispatch_args=args.storage,
                    record_words=1, max_splats=pairs.capacity)
            else:
                self._dispatch(k.higs_prepare_pairs, "pair_dispatch_args", thread_count=[1, 1, 1],
                    count_buf=pair_count.storage, dispatch_args=args.storage,
                    frame_status=hierarchy.frame_status.storage, max_sort_pairs=pairs.capacity)
            self._dispatch_indirect(k.bin_emit, "bin_emit", args,
                blend_data=r.blend_data.storage,
                camera=self.camera_buffer,
                depth_sorted_ids=depth_sorted_ids.storage,
                depth_count=r.depth_count.storage,
                pair_offset_by_depth=r.pair_offset_by_depth.storage,
                pair_total=pair_count.storage,
                tile_keys=pairs.keys_lo.storage,
                values=pairs.values.storage,
                bin_tile_size=self._bin_tile_size,
                max_sort_pairs=pairs.capacity)

        with self._marker_group("radix_sort"):
            # Pairs arrive front to back, so the stable sort only needs the tile index's bits.
            tile_bits = max(1, (num_bins - 1).bit_length())
            sorted_tiles, _, sorted_values = self._sort.sort(pair_count, key_bits=tile_bits)

        with self._marker_group("identify_tile_ranges"):
            self._dispatch_indirect(k.identify_tile_ranges, "identify_tile_ranges", args,
                tile_keys=sorted_tiles.storage,
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                n_buf=pair_count.storage,
                num_tiles=num_bins)
        self.sorted_values = sorted_values
        if hierarchy is not None:
            self._record_higs(contextual.hardness_value)
            return

        num_tiles = self.num_tiles
        with self._marker_group("bucket_scan"):
            self._dispatch(k.bucket_count, "bucket_count",
                thread_count=[num_tiles, 1, 1],
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                bucket_count=r.bucket_count.storage,
                num_tiles=num_tiles)
            self._scan.scan(n=num_tiles, in_buf=r.bucket_count,
                            out_buf=r.bucket_offsets, total_buf=r.bucket_offset_total)

        with self._marker_group("rasterize"):
            # One warp per tile, two pixels per lane, two vertically adjacent tiles per workgroup.
            self._dispatch(k.forward, "forward",
                thread_count=[self.num_tiles_x * TILE_WIDTH,
                              (self.num_tiles_y + 1) // 2 * TILE_HEIGHT, 1],
                blend_data=r.blend_data.storage,
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                sorted_gaussian_ids=sorted_values.storage,
                camera=self.camera_buffer,
                bucket_offsets=r.bucket_offsets.storage,
                raster_checkpoints=r.raster_checkpoints.storage,
                output_image=r.output_image,
                gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                extinction_hardness=contextual.hardness_value)

    def _record_higs(self, hardness: float) -> None:
        k, r = self._k, self.raster
        hierarchy = r.higs
        assert hierarchy is not None
        num_bins = self._num_bins
        pair_capacity = self._sort.resources.capacity
        with self._marker_group("higs_batches"):
            self._dispatch(k.higs_count, "higs_count", thread_count=[num_bins, 1, 1],
                tile_start=r.tile_start.storage, tile_end=r.tile_end.storage,
                bucket_count=r.bucket_count.storage, num_tiles=num_bins)
            self._scan.scan(n=num_bins, in_buf=r.bucket_count,
                            out_buf=r.bucket_offsets, total_buf=r.bucket_offset_total)
            self._dispatch(k.higs_prepare, "higs_prepare", thread_count=[1, 1, 1],
                batch_total=r.bucket_offset_total.storage,
                dispatch_args=hierarchy.dispatch_args.storage,
                frame_status=hierarchy.frame_status.storage,
                max_batches=hierarchy.capacity, max_sort_pairs=pair_capacity)
            self._dispatch(k.higs_emit, "higs_emit", thread_count=[num_bins, 1, 1],
                tile_start=r.tile_start.storage, tile_end=r.tile_end.storage,
                batch_offsets=r.bucket_offsets.storage, batches=hierarchy.batches.storage,
                num_tiles=num_bins, max_batches=hierarchy.capacity)
        with self._marker_group("higs_raster"):
            self._dispatch_indirect(k.higs_raster, "higs_raster", hierarchy.dispatch_args,
                batch_total=r.bucket_offset_total.storage, batches=hierarchy.batches.storage,
                tile_end=r.tile_end.storage, sorted_gaussian_ids=self.sorted_values.storage,
                blend_data=r.blend_data.storage, camera=self.camera_buffer,
                partials=hierarchy.partials.storage, active_masks=hierarchy.active_masks.storage,
                saved_masks=hierarchy.saved_masks.storage, training=int(hierarchy.training),
                frame_status=hierarchy.frame_status.storage, max_batches=hierarchy.capacity,
                max_sort_pairs=pair_capacity, extinction_hardness=hardness)
        with self._marker_group("higs_composite"):
            self._dispatch(k.higs_composite, "higs_composite",
                thread_count=[self.width, self.height, 1],
                camera=self.camera_buffer, tile_start=r.tile_start.storage, tile_end=r.tile_end.storage,
                batch_offsets=r.bucket_offsets.storage, partials=hierarchy.partials.storage,
                active_masks=hierarchy.active_masks.storage, frame_status=hierarchy.frame_status.storage,
                pixel_boundaries=hierarchy.pixel_boundaries.storage,
                replay_batches=r.gaussian_count_per_pixel,
                training=int(hierarchy.training),
                output_image=r.output_image, max_batches=hierarchy.capacity, max_sort_pairs=pair_capacity)
