# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU partition and segmented depth sort for the opt-in HiGS path."""

import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import RasterResources, SortResources


class HiGSPartition(ComputePass):
    KERNELS = {
        "partition": ("rasterize/higs/partition.slang", "partitionMacros"),
        "pair_status": ("rasterize/higs/forward.slang", "higsPreparePairs"),
        "ranges": ("rasterize/higs/segmented_sort.slang", "segmentRanges"),
        "prepare": ("rasterize/higs/segmented_sort.slang", "prepareSegmentSort"),
        "sort": ("rasterize/higs/segmented_sort.slang", "sortSegmentRuns"),
        "merge": ("rasterize/higs/segmented_sort.slang", "mergeSegmentRuns"),
        "finish": ("rasterize/higs/segmented_sort.slang", "finishSegmentSort"),
    }

    def record(self, *, raster: RasterResources, camera: spy.Buffer, scan: PrefixScan,
               sort: SortResources, max_splats: int) -> spy.NDBuffer:
        hierarchy = raster.higs
        assert hierarchy is not None
        partition = hierarchy.partition
        assert partition is not None
        k = self._k
        bins = hierarchy.num_bins
        status = hierarchy.frame_status.storage
        ranges = dict(tile_start=raster.tile_start.storage, tile_end=raster.tile_end.storage,
                      frame_status=status, bins=bins, max_sort_pairs=sort.capacity)
        partition_inputs = dict(
            thread_count=[partition.chunks * 256, 1, 1],
            live_count=raster.depth_count.storage, tile_count=raster.tile_count_per_gaussian.storage,
            blend_data=raster.blend_data.storage, camera=camera,
            offsets=partition.offsets.storage, histogram=partition.histogram.storage,
            ids=sort.values.storage, frame_status=status, max_splats=max_splats,
            max_sort_pairs=sort.capacity, chunks=partition.chunks, bins=bins,
        )
        pair_total = scan.resources.total.storage
        with self._marker_group("higs_partition"):
            self._dispatch(k.partition, "higs_count_macros", fill_mode=0, **partition_inputs)
            scan.scan(partition.chunks * bins, partition.histogram, partition.offsets)
            self._dispatch(k.pair_status, "higs_pair_status", thread_count=[1, 1, 1],
                count_buf=pair_total, dispatch_args=sort.dispatch_args.storage,
                frame_status=status, max_sort_pairs=sort.capacity)
            self._dispatch(k.ranges, "higs_segment_ranges", thread_count=[bins, 1, 1],
                offsets=partition.offsets.storage, total=pair_total, run_counts=partition.run_counts.storage,
                chunks=partition.chunks, **ranges)
            self._dispatch(k.partition, "higs_fill_macros", fill_mode=1, **partition_inputs)

        sort_inputs = dict(run_offsets=partition.run_offsets.storage,
                           run_total=partition.run_total.storage, **ranges)
        depth_keys = raster.depth_sort.keys_lo.storage
        values = sort.values.storage
        sorted_ids = sort.values_alt.storage
        second = sort.keys_lo.storage
        args = partition.dispatch_args
        with self._marker_group("higs_segmented_sort"):
            scan.scan(bins, partition.run_counts, partition.run_offsets, partition.run_total)
            self._dispatch(k.prepare, "higs_sort_dispatch", thread_count=[256, 1, 1],
                run_counts=partition.run_counts.storage, run_total=partition.run_total.storage,
                frame_status=status, args=args.storage, sort_stats=sort.stats.storage,
                bins=bins, max_sort_pairs=sort.capacity, merge_levels=partition.merge_levels)
            self._dispatch_indirect(k.sort, "higs_sort_runs", args, input_ids=values,
                output_ids=sorted_ids, depth_keys=depth_keys, **sort_inputs)
            source, destination = sorted_ids, values
            for level in range(partition.merge_levels):
                self._dispatch_indirect(k.merge, "higs_merge_runs", args, offset=12 * (level + 1),
                    input_ids=source, output_ids=destination, depth_keys=depth_keys,
                    run_counts=partition.run_counts.storage, run_span=1 << level, **sort_inputs)
                source, destination = destination, second if destination is values else values
            if partition.merge_levels:
                self._dispatch_indirect(k.finish, "higs_finish_sort", args,
                    offset=12 * (partition.merge_levels + 1), run_counts=partition.run_counts.storage,
                    first_merge=values, second_merge=second, sorted_ids=sorted_ids, **sort_inputs)
        return sort.values_alt
