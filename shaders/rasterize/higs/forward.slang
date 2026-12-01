// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../../common/types.slang"
#include "../../primitives/gaussian/blend.slang"
#include "../../primitives/gaussian/snugbox.slang"
#include "../tile_binned/blend_forward.slang"
#include "common/execution.slang"

static const uint HIGS_TILES_X = HIGS_MACRO_WIDTH / TILE_WIDTH;
static const uint HIGS_TILES_Y = HIGS_MACRO_HEIGHT / TILE_HEIGHT;
static const uint HIGS_TILES = HIGS_TILES_X * HIGS_TILES_Y;
static const uint HIGS_PIXELS = HIGS_MACRO_WIDTH * HIGS_MACRO_HEIGHT;
static const uint HIGS_TILE_WORDS = HIGS_BATCH_SIZE / 32u;
static const uint HIGS_GROUP_SIZE = 256u;

uint higsBatchCount(uint start, uint end)
{
    uint count = end - start;
    return count / HIGS_BATCH_SIZE + uint(count % HIGS_BATCH_SIZE != 0u);
}

uint2 macroGrid(uint2 frame)
{
    uint2 macro_size = uint2(HIGS_MACRO_WIDTH, HIGS_MACRO_HEIGHT);
    return (frame + macro_size - 1u) / macro_size;
}

void writeDispatchArgs(RWStructuredBuffer<uint> args, uint groups)
{
    args[0] = min(groups, LINEAR_DISPATCH_WIDTH);
    args[1] = (groups + LINEAR_DISPATCH_WIDTH - 1u) / LINEAR_DISPATCH_WIDTH;
    args[2] = 1u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void higsPreparePairs(
    StructuredBuffer<uint> count_buf,
    RWStructuredBuffer<uint> dispatch_args,
    RWStructuredBuffer<uint> frame_status,
    uniform uint max_sort_pairs)
{
    uint requested = count_buf[0];
    frame_status[0] = requested;
    frame_status[1] = 0u;
    uint count = min(requested, max_sort_pairs);
    writeDispatchArgs(dispatch_args, 1u + (max(count, 1u) - 1u) / HIGS_GROUP_SIZE);
}

[shader("compute")]
[numthreads(HIGS_GROUP_SIZE, 1, 1)]
void higsCountBatches(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    RWStructuredBuffer<uint> bucket_count,
    uniform uint num_tiles)
{
    if (tid.x < num_tiles)
        bucket_count[tid.x] = higsBatchCount(tile_start[tid.x], tile_end[tid.x]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void higsPrepareBatches(
    StructuredBuffer<uint> batch_total,
    RWStructuredBuffer<uint> dispatch_args,
    RWStructuredBuffer<uint> frame_status,
    uniform uint max_batches,
    uniform uint max_sort_pairs)
{
    uint requested = batch_total[0];
    frame_status[1] = requested;
    bool overflow = requested > max_batches || frame_status[0] > max_sort_pairs;
    writeDispatchArgs(dispatch_args, overflow ? 1u : max(requested, 1u));
}

[shader("compute")]
[numthreads(HIGS_GROUP_SIZE, 1, 1)]
void higsEmitBatches(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> batch_offsets,
    RWStructuredBuffer<uint2> batches,
    uniform uint num_tiles,
    uniform uint max_batches)
{
    uint macro_id = tid.x;
    if (macro_id >= num_tiles) return;

    uint offset = batch_offsets[macro_id];
    if (offset >= max_batches) return;
    uint start = tile_start[macro_id];
    uint count = min(higsBatchCount(start, tile_end[macro_id]), max_batches - offset);
    for (uint i = 0u; i < count; ++i)
        batches[offset + i] = uint2(macro_id, start + i * HIGS_BATCH_SIZE);
}

groupshared BlendData gs_splats[HIGS_BATCH_SIZE];
groupshared uint gs_tile_words[HIGS_TILES * HIGS_TILE_WORDS];
groupshared uint gs_tile_live[HIGS_TILES];

// Fill the tile-major Gaussian masks in shared memory. The bounding box is conservative.
void markFineTiles(BlendData splat, uint slot, uint2 origin, uint2 frame)
{
    float2 lo, hi;
    if (!snugBox(splat.mean, splat.conic, splatCutoffQ(splat.amplitude, splat.opacity), lo, hi))
        return;

    lo = max(lo, float2(origin));
    hi = min(hi, float2(min(frame, origin + uint2(HIGS_MACRO_WIDTH, HIGS_MACRO_HEIGHT))));
    if (any(lo > hi)) return;

    uint2 fine_size = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 last_tile = uint2(HIGS_TILES_X - 1u, HIGS_TILES_Y - 1u);
    uint2 first = min(uint2(lo - float2(origin)) / fine_size, last_tile);
    uint2 last = min(uint2(hi - float2(origin)) / fine_size, last_tile);
    uint word = slot / 32u;
    uint bit = 1u << (slot % 32u);
    for (uint y = first.y; y <= last.y; ++y)
        for (uint x = first.x; x <= last.x; ++x)
            InterlockedOr(gs_tile_words[(y * HIGS_TILES_X + x) * HIGS_TILE_WORDS + word], bit);
}

[shader("compute")]
[numthreads(HIGS_GROUP_SIZE, 1, 1)]
void higsRasterize(
    uint3 group: SV_GroupID,
    uint lane: SV_GroupIndex,
    StructuredBuffer<uint> batch_total,
    StructuredBuffer<uint2> batches,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<CameraData> camera,
    RWStructuredBuffer<float4> partials,
    RWStructuredBuffer<uint> active_masks,
    StructuredBuffer<uint> frame_status,
    uniform uint max_batches,
    uniform uint max_sort_pairs,
    uniform float extinction_hardness)
{
    uint batch = group.y * LINEAR_DISPATCH_WIDTH + group.x;
    if (batch >= batch_total[0] || frame_status[0] > max_sort_pairs ||
        frame_status[1] > max_batches) return;

    uint2 descriptor = batches[batch];
    uint macro_id = descriptor.x;
    uint start = descriptor.y;
    uint count = min(tile_end[macro_id] - start, HIGS_BATCH_SIZE);
    uint2 frame = uint2(camera[0].image_size);
    uint grid_x = macroGrid(frame).x;
    uint2 origin = uint2(macro_id % grid_x, macro_id / grid_x) *
                   uint2(HIGS_MACRO_WIDTH, HIGS_MACRO_HEIGHT);

    for (uint i = lane; i < HIGS_TILES * HIGS_TILE_WORDS; i += HIGS_GROUP_SIZE)
        gs_tile_words[i] = 0u;
    GroupMemoryBarrierWithGroupSync();

    for (uint i = lane; i < count; i += HIGS_GROUP_SIZE)
    {
        BlendData splat = blend_data[sorted_gaussian_ids[start + i]];
        gs_splats[i] = splat;
        markFineTiles(splat, i, origin, frame);
    }
    GroupMemoryBarrierWithGroupSync();

    uint words = (count + 31u) / 32u;
    if (lane < HIGS_TILES)
    {
        uint bits = 0u;
        for (uint w = 0u; w < words; ++w)
            bits |= gs_tile_words[lane * HIGS_TILE_WORDS + w];
        gs_tile_live[lane] = uint(bits != 0u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        uint mask = 0u;
        for (uint tile = 0u; tile < HIGS_TILES; ++tile)
            mask |= gs_tile_live[tile] << tile;
        active_masks[batch] = mask;
    }

    Compositor compositor;
    compositor.hardness = extinction_hardness;
    uint2 in_tile = uint2(lane % TILE_WIDTH, (lane % TILE_AREA) / TILE_WIDTH);
    for (uint tile = lane / TILE_AREA; tile < HIGS_TILES; tile += HIGS_GROUP_SIZE / TILE_AREA)
    {
        if (gs_tile_live[tile] == 0u) continue;
        uint2 local = uint2(tile % HIGS_TILES_X, tile / HIGS_TILES_X) *
                      uint2(TILE_WIDTH, TILE_HEIGHT) + in_tile;
        uint2 pixel = origin + local;
        if (any(pixel >= frame)) continue;

        float2 center = float2(pixel) + 0.5;
        float3 rgb = float3(0.0);
        float transmittance = 1.0;
        for (uint w = 0u; w < words; ++w)
        {
            uint remaining = gs_tile_words[tile * HIGS_TILE_WORDS + w];
            while (remaining != 0u)
            {
                uint slot = w * 32u + uint(firstbitlow(remaining));
                remaining &= remaining - 1u;
                GaussianPrimitive splat = GaussianPrimitive.make(gs_splats[slot]);
                float alpha = min(splat.coverage(center), BLEND_ALPHA_MAX);
                if (alpha >= BLEND_ALPHA_MIN)
                {
                    rgb += splat.color() * compositor.weight(alpha) * transmittance;
                    transmittance *= compositor.transmittance(alpha);
                }
            }
        }

        uint index = batch * HIGS_PIXELS + local.y * HIGS_MACRO_WIDTH + local.x;
        partials[index] = float4(rgb, transmittance);
    }
}

[shader("compute")]
[numthreads(TILE_WIDTH, TILE_HEIGHT, 1)]
void higsComposite(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> batch_offsets,
    StructuredBuffer<float4> partials,
    StructuredBuffer<uint> active_masks,
    StructuredBuffer<uint> frame_status,
    RWTexture2D<float4> output_image,
    uniform uint max_batches,
    uniform uint max_sort_pairs)
{
    uint2 pixel = tid.xy;
    uint2 frame = uint2(camera[0].image_size);
    if (any(pixel >= frame)) return;

    if (frame_status[0] > max_sort_pairs || frame_status[1] > max_batches)
    {
        output_image[pixel] = float4(1.0, 0.0, 1.0, 1.0);
        return;
    }

    uint2 macro_size = uint2(HIGS_MACRO_WIDTH, HIGS_MACRO_HEIGHT);
    uint2 macro = pixel / macro_size;
    uint2 local = pixel % macro_size;
    uint macro_id = macro.y * macroGrid(frame).x + macro.x;
    uint local_index = local.y * HIGS_MACRO_WIDTH + local.x;
    uint fine_tile = (local.y / TILE_HEIGHT) * HIGS_TILES_X + local.x / TILE_WIDTH;
    uint tile_bit = 1u << fine_tile;
    uint start = batch_offsets[macro_id];
    uint end = start + higsBatchCount(tile_start[macro_id], tile_end[macro_id]);
    float3 rgb = float3(0.0);
    float transmittance = 1.0;
    for (uint batch = start; batch < end; ++batch)
    {
        if ((active_masks[batch] & tile_bit) == 0u) continue;
        float4 partial = partials[batch * HIGS_PIXELS + local_index];
        rgb += transmittance * partial.rgb;
        transmittance *= partial.a;
    }
    output_image[pixel] = float4(rgb * camera[0].lensGain(pixel), 1.0 - transmittance);
}
