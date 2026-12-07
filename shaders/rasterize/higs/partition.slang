// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../tile_binned/splat_tiles.slang"

static const uint PARTITION_THREADS = 256u;

groupshared uint cursors[HIGS_PARTITION_MAX_BINS];

void visitMacros(SplatTiles st, uint gid, uint columns, bool fill, RWStructuredBuffer<uint> ids)
{
    bool rows = accuTileIterateRows(st.tile_min, st.tile_max);
    uint first = rows ? st.tile_min.y : st.tile_min.x;
    uint last = rows ? st.tile_max.y : st.tile_max.x;
    for (uint major = first; major <= last; ++major)
    {
        uint lo, hi;
        bool hit = rows
            ? accuTileRowTiles(st.e, st.mean_2d, st.bbox_min, st.bbox_max, st.y_d_args,
                              st.tile_dim, major, st.tile_min.x, st.tile_max.x, lo, hi)
            : accuTileColTiles(st.e, st.mean_2d, st.bbox_min, st.bbox_max, st.x_d_args,
                              st.tile_dim, major, st.tile_min.y, st.tile_max.y, lo, hi);
        if (!hit) continue;
        for (uint minor = lo; minor <= hi; ++minor)
        {
            uint bin = rows ? major * columns + minor : minor * columns + major;
            uint index;
            InterlockedAdd(cursors[bin], 1u, index);
            if (fill) ids[index] = gid;
        }
    }
}

[shader("compute")]
[numthreads(PARTITION_THREADS, 1, 1)]
void partitionMacros(
    uint3 group: SV_GroupID,
    uint lane: SV_GroupIndex,
    StructuredBuffer<uint> live_count,
    StructuredBuffer<uint> tile_count,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> offsets,
    RWStructuredBuffer<uint> histogram,
    RWStructuredBuffer<uint> ids,
    StructuredBuffer<uint> frame_status,
    uniform uint max_splats,
    uniform uint max_sort_pairs,
    uniform uint chunks,
    uniform uint bins,
    uniform uint fill_mode)
{
    bool fill = fill_mode != 0u;
    if (fill && frame_status[0] > max_sort_pairs) return;
    uint chunk = group.x;
    for (uint bin = lane; bin < bins; bin += PARTITION_THREADS)
        cursors[bin] = fill ? offsets[bin * chunks + chunk] : 0u;
    GroupMemoryBarrierWithGroupSync();

    uint begin = chunk * HIGS_PARTITION_SIZE;
    uint end = min(begin + HIGS_PARTITION_SIZE, min(live_count[0], max_splats));
    uint2 tile_size = uint2(HIGS_MACRO_WIDTH, HIGS_MACRO_HEIGHT);
    float2 frame = camera[0].image_size;
    uint columns = (uint(frame.x) + tile_size.x - 1u) / tile_size.x;
    for (uint gid = begin + lane; gid < end; gid += PARTITION_THREADS)
    {
        if (tile_count[gid] == 0u) continue;
        SplatTiles st;
        if (SplatTiles.make(blend_data[gid], frame, tile_size, st))
            visitMacros(st, gid, columns, fill, ids);
    }

    if (fill) return;
    GroupMemoryBarrierWithGroupSync();
    // Bin-major layout makes one exclusive scan assign disjoint ranges for all chunks.
    for (uint bin = lane; bin < bins; bin += PARTITION_THREADS)
        histogram[bin * chunks + chunk] = cursors[bin];
}
