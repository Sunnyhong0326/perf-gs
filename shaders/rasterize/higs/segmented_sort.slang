// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "common/execution.slang"

static const uint THREADS = 256u;
// Keep both depth and splat ID in 32 KiB of workgroup storage.
static const uint RUN_SIZE = HIGS_SORT_RUN_SIZE;
groupshared uint2 entries[RUN_SIZE];
groupshared uint max_runs;

bool lessKey(uint2 a, uint2 b)
{
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void segmentRanges(uint3 tid: SV_DispatchThreadID,
                   StructuredBuffer<uint> offsets, StructuredBuffer<uint> total,
                   RWStructuredBuffer<uint> tile_start, RWStructuredBuffer<uint> tile_end,
                   RWStructuredBuffer<uint> run_counts, RWStructuredBuffer<uint> frame_status,
                   uniform uint chunks, uniform uint bins, uniform uint max_sort_pairs)
{
    uint bin = tid.x;
    if (bin >= bins) return;
    uint begin = offsets[bin * chunks];
    uint end = bin + 1u < bins ? offsets[(bin + 1u) * chunks] : total[0];
    // A wrap in the uint scan reverses at least one segment's range.
    if (end < begin) InterlockedMax(frame_status[0], 0xffffffffu);
    if (end < begin || end > max_sort_pairs)
    {
        begin = 0u;
        end = 0u;
    }
    tile_start[bin] = begin;
    tile_end[bin] = end;
    uint count = end - begin;
    run_counts[bin] = count / RUN_SIZE + uint(count % RUN_SIZE != 0u);
}

void writeGrid(RWStructuredBuffer<uint> args, uint record, uint count)
{
    // Launch one guarded group for an empty grid on both backends.
    uint groups = max(count, 1u);
    args[record * 3u] = min(groups, LINEAR_DISPATCH_WIDTH);
    args[record * 3u + 1u] = (groups + LINEAR_DISPATCH_WIDTH - 1u) / LINEAR_DISPATCH_WIDTH;
    args[record * 3u + 2u] = 1u;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void prepareSegmentSort(uint lane: SV_GroupIndex, StructuredBuffer<uint> run_counts,
                        StructuredBuffer<uint> run_total, StructuredBuffer<uint> frame_status,
                        RWStructuredBuffer<uint> args, RWStructuredBuffer<uint> sort_stats,
                        uniform uint bins, uniform uint max_sort_pairs, uniform uint merge_levels)
{
    if (lane == 0u) max_runs = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint local_max = 0u;
    for (uint bin = lane; bin < bins; bin += THREADS) local_max = max(local_max, run_counts[bin]);
    InterlockedMax(max_runs, local_max);
    GroupMemoryBarrierWithGroupSync();
    if (lane != 0u) return;
    uint pairs = frame_status[0];
    InterlockedMax(sort_stats[0], pairs);
    bool overflow = pairs > max_sort_pairs;
    if (overflow) InterlockedAdd(sort_stats[1], 1u);
    uint runs = overflow ? 0u : run_total[0];
    writeGrid(args, 0u, runs);
    for (uint level = 0u; level < merge_levels; ++level)
        writeGrid(args, level + 1u, max_runs > (1u << level) ? runs : 0u);
    writeGrid(args, merge_levels + 1u, max_runs > 1u ? runs : 0u);
}

uint findSegment(uint work, uint bins, StructuredBuffer<uint> offsets)
{
    uint lo = 1u, hi = bins;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2u;
        if (offsets[mid] <= work) lo = mid + 1u;
        else hi = mid;
    }
    return lo - 1u;
}

uint linearGroup(uint3 group)
{
    return group.y * LINEAR_DISPATCH_WIDTH + group.x;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void sortSegmentRuns(uint3 group: SV_GroupID, uint lane: SV_GroupIndex,
    StructuredBuffer<uint> run_offsets, StructuredBuffer<uint> run_total,
    StructuredBuffer<uint> tile_start, StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> frame_status, StructuredBuffer<uint> depth_keys,
    StructuredBuffer<uint> input_ids, RWStructuredBuffer<uint> output_ids,
    uniform uint bins, uniform uint max_sort_pairs)
{
    uint work = linearGroup(group);
    if (work >= run_total[0] || frame_status[0] > max_sort_pairs) return;
    uint bin = findSegment(work, bins, run_offsets);
    uint begin = tile_start[bin] + (work - run_offsets[bin]) * RUN_SIZE;
    uint count = min(RUN_SIZE, tile_end[bin] - begin);
    uint padded = count <= 1u ? 1u : 2u << uint(firstbithigh(count - 1u));
    for (uint i = lane; i < padded; i += THREADS)
    {
        uint id = i < count ? input_ids[begin + i] : 0xffffffffu;
        entries[i] = uint2(i < count ? depth_keys[id] : 0xffffffffu, id);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint width = 2u; width <= padded; width *= 2u)
    {
        for (uint step = width / 2u; step != 0u; step /= 2u)
        {
            for (uint i = lane; i < padded / 2u; i += THREADS)
            {
                uint left = 2u * i - (i & (step - 1u));
                uint right = left + step;
                uint2 a = entries[left], b = entries[right];
                bool ordered = (left & width) == 0u ? !lessKey(b, a) : !lessKey(a, b);
                if (!ordered)
                {
                    entries[left] = b;
                    entries[right] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    for (uint i = lane; i < count; i += THREADS)
        output_ids[begin + i] = entries[i].y;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void mergeSegmentRuns(uint3 group: SV_GroupID, uint lane: SV_GroupIndex,
    StructuredBuffer<uint> run_offsets, StructuredBuffer<uint> run_counts,
    StructuredBuffer<uint> run_total, StructuredBuffer<uint> tile_start, StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> frame_status, StructuredBuffer<uint> depth_keys,
    StructuredBuffer<uint> input_ids, RWStructuredBuffer<uint> output_ids,
    uniform uint bins, uniform uint max_sort_pairs, uniform uint run_span)
{
    uint work = linearGroup(group);
    if (work >= run_total[0] || frame_status[0] > max_sort_pairs) return;
    uint bin = findSegment(work, bins, run_offsets);
    if (run_counts[bin] <= run_span) return;
    uint segment = tile_start[bin], end = tile_end[bin];
    uint local_run = work - run_offsets[bin];
    uint begin = segment + local_run * RUN_SIZE;
    uint size = run_span * RUN_SIZE;
    uint a = segment + (local_run / (2u * run_span)) * 2u * size;
    uint b = min(a + size, end), c = min(b + size, end);
    bool left = begin < b;
    uint other_start = left ? b : a, other_end = left ? c : b;
    for (uint i = begin + lane; i < min(begin + RUN_SIZE, end); i += THREADS)
    {
        uint id = input_ids[i];
        uint2 key = uint2(depth_keys[id], id);
        uint lo = other_start, hi = other_end;
        while (lo < hi)
        {
            uint mid = lo + (hi - lo) / 2u;
            uint candidate = input_ids[mid];
            if (lessKey(uint2(depth_keys[candidate], candidate), key)) lo = mid + 1u;
            else hi = mid;
        }
        // IDs are unique in each segment, so these ranks cannot collide.
        output_ids[a + i - (left ? a : b) + lo - other_start] = id;
    }
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void finishSegmentSort(uint3 group: SV_GroupID, uint lane: SV_GroupIndex,
    StructuredBuffer<uint> run_offsets, StructuredBuffer<uint> run_counts, StructuredBuffer<uint> run_total,
    StructuredBuffer<uint> tile_start, StructuredBuffer<uint> tile_end, StructuredBuffer<uint> frame_status,
    StructuredBuffer<uint> first_merge, StructuredBuffer<uint> second_merge,
    RWStructuredBuffer<uint> sorted_ids, uniform uint bins, uniform uint max_sort_pairs)
{
    uint work = linearGroup(group);
    if (work >= run_total[0] || frame_status[0] > max_sort_pairs) return;
    uint bin = findSegment(work, bins, run_offsets);
    if (run_counts[bin] <= 1u) return;
    bool first = (uint(firstbithigh(run_counts[bin] - 1u)) & 1u) == 0u;
    uint begin = tile_start[bin] + (work - run_offsets[bin]) * RUN_SIZE;
    for (uint i = begin + lane; i < min(begin + RUN_SIZE, tile_end[bin]); i += THREADS)
        sorted_ids[i] = first ? first_merge[i] : second_merge[i];
}
