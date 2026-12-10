// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../../common/types.slang"
#include "../../primitives/gaussian/blend.slang"
#include "../../primitives/gaussian/accutile.slang"
#include "../../primitives/gaussian/snugbox.slang"
#include "../tile_binned/blend_forward.slang"
#include "common/execution.slang"
#include "common/fixed_point.slang"
#include "common/stbn.slang"

#ifndef BACKWARD_PIXEL_STRIDE
#define BACKWARD_PIXEL_STRIDE 1u
#endif

#if STBN_ENABLED && (BACKWARD_PIXEL_STRIDE > 1u)
#error "STBN_ENABLED and BACKWARD_PIXEL_STRIDE > 1 both subsample the backward's pixels; enable only one."
#endif

static const uint HIGS_TILES_X = HIGS_MACRO_WIDTH / TILE_WIDTH;
static const uint HIGS_TILES_Y = HIGS_MACRO_HEIGHT / TILE_HEIGHT;
static const uint HIGS_TILES = HIGS_TILES_X * HIGS_TILES_Y;
static const uint HIGS_PIXELS = HIGS_MACRO_WIDTH * HIGS_MACRO_HEIGHT;
static const uint HIGS_TILE_WORDS = HIGS_BATCH_SIZE / 32u;
static const uint HIGS_MASK_WORDS = HIGS_TILES * HIGS_TILE_WORDS;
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

uint2 macroOrigin(uint macro_id, uint2 frame)
{
    uint grid_x = macroGrid(frame).x;
    return uint2(macro_id % grid_x, macro_id / grid_x) *
           uint2(HIGS_MACRO_WIDTH, HIGS_MACRO_HEIGHT);
}

uint2 localPixel(uint tile, uint lane)
{
    uint2 fine_tile = uint2(tile % HIGS_TILES_X, tile / HIGS_TILES_X);
    uint2 in_tile = uint2(lane % TILE_WIDTH, (lane % TILE_AREA) / TILE_WIDTH);
    return fine_tile * uint2(TILE_WIDTH, TILE_HEIGHT) + in_tile;
}

uint partialIndex(uint batch, uint2 local)
{
    return batch * HIGS_PIXELS + local.y * HIGS_MACRO_WIDTH + local.x;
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

// This experiment keeps FP32 and leaves the binning footprint in its original form.
BlendData higsLocalRecord(BlendData splat, uint2 origin)
{
#if defined(HIGS_CHOLESKY) && SPLAT_KERNEL == 0 && !defined(SPLAT_PROFILE_POWER)
    splat.mean -= float2(origin);
    float a = splat.conic.x, b = splat.conic.y, c = splat.conic.z;
    float x = sqrt(a);
    float y = b / x;
    float z2 = c - y * y;
    // Preserve the original quadratic when FP32 cannot resolve the second pivot.
    splat.conic = z2 > c * 1e-6
        ? float3(x, y, sqrt(z2))
        : float3(-a, b, c);
#endif
    return splat;
}

float2 higsPixelCenter(uint2 pixel, uint2 local)
{
#if defined(HIGS_CHOLESKY) && SPLAT_KERNEL == 0 && !defined(SPLAT_PROFILE_POWER)
    return float2(local) + 0.5;
#else
    return float2(pixel) + 0.5;
#endif
}

float higsCoverage(GaussianPrimitive splat, float2 center)
{
#if defined(HIGS_CHOLESKY) && SPLAT_KERNEL == 0 && !defined(SPLAT_PROFILE_POWER)
    if (splat.conic.x > 0.0)
    {
        float2 d = center - splat.mean;
        float2 p = float2(dot(splat.conic.xy, d), splat.conic.z * d.y);
        return splat.amplitude * exp(-0.5 * dot(p, p));
    }
    splat.conic.x = -splat.conic.x;
#endif
    return splat.coverage(center);
}

float3 higsInverseCovariance(float3 record)
{
#if defined(HIGS_CHOLESKY) && SPLAT_KERNEL == 0 && !defined(SPLAT_PROFILE_POWER)
    if (record.x > 0.0)
        return float3(record.x * record.x, record.x * record.y, dot(record.yz, record.yz));
    record.x = -record.x;
#endif
    return record;
}

groupshared BlendData gs_splats[HIGS_BATCH_SIZE];
groupshared uint gs_tile_words[HIGS_MASK_WORDS];
groupshared uint gs_tile_live[HIGS_TILES];
groupshared uint gs_replay_tiles;

uint claimReplayTile()
{
    uint tile = HIGS_TILES;
    if (WaveIsFirstLane())
    {
        for (;;)
        {
            uint pending;
            InterlockedOr(gs_replay_tiles, 0u, pending);
            if (pending == 0u) break;
            uint index = uint(firstbitlow(pending));
            uint bit = 1u << index;
            uint previous;
            InterlockedAnd(gs_replay_tiles, ~bit, previous);
            if ((previous & bit) != 0u)
            {
                tile = index;
                break;
            }
        }
    }
    return WaveReadLaneFirst(tile);
}

// Fill the tile-major masks using the ellipse's horizontal span in each fine row.
void markFineTiles(BlendData splat, uint slot, uint2 origin, uint2 frame)
{
    float2 lo, hi;
    float cutoff = splatCutoffQ(splat.amplitude, splat.opacity);
    if (!snugBox(splat.mean, splat.conic, cutoff, lo, hi))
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
    EllipseParams ellipse;
    computeEllipseParams(splat.conic, cutoff, ellipse);
    float x_extremum, y_extremum;
    computeExtremumOffsets(ellipse, x_extremum, y_extremum);
    for (uint y = first.y; y <= last.y; ++y)
    {
        uint row_y = origin.y + y * TILE_HEIGHT;
        float2 span = accuTileRowXRange(
            ellipse, splat.mean.y, lo.x, hi.x, y_extremum, splat.mean,
            float(row_y), float(row_y + TILE_HEIGHT));
        if (span.x > span.y) continue;
        uint x_lo = max(first.x, uint(span.x - float(origin.x)) / TILE_WIDTH);
        uint x_hi = min(last.x, uint(span.y - float(origin.x)) / TILE_WIDTH);
        for (uint x = x_lo; x <= x_hi; ++x)
            InterlockedOr(gs_tile_words[(y * HIGS_TILES_X + x) * HIGS_TILE_WORDS + word], bit);
    }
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
    RWStructuredBuffer<uint> saved_masks,
    StructuredBuffer<uint> frame_status,
    uniform uint max_batches,
    uniform uint max_sort_pairs,
    uniform uint training,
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
    uint2 origin = macroOrigin(macro_id, frame);

    for (uint i = lane; i < HIGS_MASK_WORDS; i += HIGS_GROUP_SIZE)
        gs_tile_words[i] = 0u;
    GroupMemoryBarrierWithGroupSync();

    for (uint i = lane; i < count; i += HIGS_GROUP_SIZE)
    {
        BlendData splat = blend_data[sorted_gaussian_ids[start + i]];
        gs_splats[i] = higsLocalRecord(splat, origin);
        markFineTiles(splat, i, origin, frame);
    }
    GroupMemoryBarrierWithGroupSync();

    if (training != 0u)
        for (uint i = lane; i < HIGS_MASK_WORDS; i += HIGS_GROUP_SIZE)
            saved_masks[batch * HIGS_MASK_WORDS + i] = gs_tile_words[i];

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
    for (uint tile = lane / TILE_AREA; tile < HIGS_TILES; tile += HIGS_GROUP_SIZE / TILE_AREA)
    {
        if (gs_tile_live[tile] == 0u) continue;
        uint2 local = localPixel(tile, lane);
        uint2 pixel = origin + local;
        if (any(pixel >= frame)) continue;

        float2 center = higsPixelCenter(pixel, local);
        float3 rgb = float3(0.0);
        float transmittance = 1.0;
        // Backward checks the same cutoff at the start of each mask word.
        for (uint w = 0u; w < words; ++w)
        {
            if (training != 0u && transmittance < BLEND_T_EARLY_BREAK) break;
            uint remaining = gs_tile_words[tile * HIGS_TILE_WORDS + w];
            while (remaining != 0u)
            {
                uint slot = w * 32u + uint(firstbitlow(remaining));
                remaining &= remaining - 1u;
                GaussianPrimitive splat = GaussianPrimitive.make(gs_splats[slot]);
                float alpha = min(higsCoverage(splat, center), BLEND_ALPHA_MAX);
                if (alpha >= BLEND_ALPHA_MIN)
                {
                    rgb += splat.color() * compositor.weight(alpha) * transmittance;
                    transmittance *= compositor.transmittance(alpha);
                }
            }
        }

        partials[partialIndex(batch, local)] = float4(rgb, transmittance);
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
    RWStructuredBuffer<float4> partials,
    StructuredBuffer<uint> active_masks,
    StructuredBuffer<uint> frame_status,
    RWStructuredBuffer<uint2> pixel_boundaries,
    RWTexture2D<uint> replay_batches,
    RWTexture2D<float4> output_image,
    uniform uint max_batches,
    uniform uint max_sort_pairs,
    uniform uint training)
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
    uint fine_tile = (local.y / TILE_HEIGHT) * HIGS_TILES_X + local.x / TILE_WIDTH;
    uint tile_bit = 1u << fine_tile;
    uint start = batch_offsets[macro_id];
    uint end = start + higsBatchCount(tile_start[macro_id], tile_end[macro_id]);
    uint reached_end = start;
    uint reached_count = 0u;
    float3 rgb = float3(0.0);
    float transmittance = 1.0;
    for (uint batch = start; batch < end; ++batch)
    {
        if ((active_masks[batch] & tile_bit) == 0u) continue;
        uint index = partialIndex(batch, local);
        float4 partial = partials[index];
        rgb += transmittance * partial.rgb;
        if (training != 0u)
        {
            partials[index] = float4(partial.rgb, transmittance);
            reached_end = batch + 1u;
            ++reached_count;
        }
        transmittance *= partial.a;
        if (training != 0u && transmittance < BLEND_T_EARLY_BREAK) break;
    }
    if (training != 0u)
    {
        // Store the suffix in frame space, with each batch already weighted by its prefix.
        float3 suffix = float3(0.0);
        for (uint batch = reached_end; batch > start;)
        {
            --batch;
            if ((active_masks[batch] & tile_bit) == 0u) continue;
            uint index = partialIndex(batch, local);
            float4 partial = partials[index];
            suffix += partial.a * partial.rgb;
            partials[index] = float4(suffix, partial.a);
        }
        pixel_boundaries[pixel.y * frame.x + pixel.x] = uint2(reached_end, asuint(transmittance));
        replay_batches[pixel] = reached_count;
    }
    output_image[pixel] = float4(rgb * camera[0].lensGain(pixel), 1.0 - transmittance);
}

[shader("compute")]
[numthreads(HIGS_GROUP_SIZE, 1, 1)]
void higsBackward(
    uint3 group: SV_GroupID,
    uint lane: SV_GroupIndex,
    StructuredBuffer<uint> batch_total,
    StructuredBuffer<uint2> batches,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<float4> partials,
    StructuredBuffer<uint> active_masks,
    StructuredBuffer<uint> saved_masks,
    StructuredBuffer<uint> frame_status,
    StructuredBuffer<uint2> pixel_boundaries,
    RWTexture2D<float4> dL_dC_texture,
    RWStructuredBuffer<fixed_t> grad_mean2d_x,
    RWStructuredBuffer<fixed_t> grad_mean2d_y,
    RWStructuredBuffer<fixed_t> grad_conic_a,
    RWStructuredBuffer<fixed_t> grad_conic_b,
    RWStructuredBuffer<fixed_t> grad_conic_c,
    RWStructuredBuffer<fixed_t> grad_amplitude,
    RWStructuredBuffer<fixed_t> grad_opacity,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    RWStructuredBuffer<fixed_t> grad_2d_x_iter,
    RWStructuredBuffer<fixed_t> grad_2d_y_iter,
    RWStructuredBuffer<fixed_t> blend_weight_accum,
    uniform uint track_blend_weight,
    uniform uint track_screen_grad,
    uniform uint pixel_phase,
    uniform uint dynamic_tiles,
#if STBN_ENABLED
    StructuredBuffer<uint> stbn_table,
    uniform uint2 stbn_dims,
    uniform uint stbn_slice,
    uniform uint stbn_tile_pixels,
#endif
    uniform uint max_batches,
    uniform uint max_sort_pairs,
    uniform float extinction_hardness)
{
    uint batch = group.y * LINEAR_DISPATCH_WIDTH + group.x;
    if (batch >= batch_total[0] || frame_status[0] > max_sort_pairs ||
        frame_status[1] > max_batches) return;

    uint2 descriptor = batches[batch];
    uint start = descriptor.y;
    uint count = min(tile_end[descriptor.x] - start, HIGS_BATCH_SIZE);
    uint2 frame = uint2(camera[0].image_size);
    uint2 origin = macroOrigin(descriptor.x, frame);
    uint mask = active_masks[batch];
    if (lane == 0u) gs_replay_tiles = mask;
    for (uint i = lane; i < HIGS_MASK_WORDS; i += HIGS_GROUP_SIZE)
        gs_tile_words[i] = saved_masks[batch * HIGS_MASK_WORDS + i];
    for (uint i = lane; i < count; i += HIGS_GROUP_SIZE)
        gs_splats[i] = higsLocalRecord(blend_data[sorted_gaussian_ids[start + i]], origin);
    GroupMemoryBarrierWithGroupSync();

    Compositor compositor;
    compositor.hardness = extinction_hardness;
    uint words = (count + 31u) / 32u;
    uint wave_size = WaveGetLaneCount();
    uint tile_workers = wave_size <= 32u ? 32u : TILE_AREA;
    uint tile_lane = lane % tile_workers;
    uint phase = pixel_phase % BACKWARD_PIXEL_STRIDE;
    float stride_scale = float(BACKWARD_PIXEL_STRIDE);
    bool wave_reduction = tile_workers % wave_size == 0u;
    bool use_queue = dynamic_tiles != 0u && tile_workers == wave_size;
    for (uint tile = use_queue ? claimReplayTile() : lane / tile_workers;
         tile < HIGS_TILES;
         tile = use_queue ? claimReplayTile() : tile + HIGS_GROUP_SIZE / tile_workers)
    {
        if ((mask & (1u << tile)) == 0u) continue;
        float2 center[2];
        bool visited[2];
        float4 dL[2];
        float prefix_t[2];
        float residual[2];
        float final_t[2];
        float local_t[2];
        float weight_scale = stride_scale;
        [unroll]
        for (uint p = 0u; p < 2u; ++p)
        {
            uint pixel_slot = tile_lane + p * tile_workers;
            uint2 local = localPixel(tile, pixel_slot);
            uint2 pixel = origin + local;
            center[p] = higsPixelCenter(pixel, local);
            visited[p] = pixel_slot < TILE_AREA && all(pixel < frame) &&
                         pixel_slot % BACKWARD_PIXEL_STRIDE == phase;
#if STBN_ENABLED
            visited[p] = visited[p] && stbnSelected(stbn_table, pixel, stbn_dims, stbn_slice, stbn_tile_pixels);
            if (p == 0u && track_blend_weight != 0u && stbnActive(stbn_tile_pixels))
            {
                uint block = stbnBlockBase(pixel, stbn_dims, stbn_slice);
                weight_scale *= float(TILE_AREA) / float(max(stbnTileCount(stbn_table, block), 1u));
            }
#endif
            dL[p] = float4(0.0);
            prefix_t[p] = 0.0;
            residual[p] = 0.0;
            final_t[p] = 1.0;
            local_t[p] = 1.0;
            if (visited[p])
            {
                uint2 pixel_boundary = pixel_boundaries[pixel.y * frame.x + pixel.x];
                visited[p] = batch < pixel_boundary.x;
                if (visited[p])
                {
                    dL[p] = dL_dC_texture[pixel];
                    dL[p].rgb *= camera[0].lensGain(pixel);
                    final_t[p] = asfloat(pixel_boundary.y);
                    float4 boundary = partials[partialIndex(batch, local)];
                    prefix_t[p] = boundary.a;
                    residual[p] = dot(dL[p].rgb, boundary.rgb);
                }
            }
        }
        bool has_pixel = visited[0] || visited[1];
        if (wave_reduction ? !WaveActiveAnyTrue(has_pixel) : !has_pixel) continue;

        for (uint w = 0u; w < words; ++w)
        {
            visited[0] = visited[0] && local_t[0] >= BLEND_T_EARLY_BREAK;
            visited[1] = visited[1] && local_t[1] >= BLEND_T_EARLY_BREAK;
            bool has_unsaturated_pixel = visited[0] || visited[1];
            if (wave_reduction ? !WaveActiveAnyTrue(has_unsaturated_pixel) : !has_unsaturated_pixel) break;
            uint remaining = gs_tile_words[tile * HIGS_TILE_WORDS + w];
            while (remaining != 0u)
            {
                uint slot = w * 32u + uint(firstbitlow(remaining));
                remaining &= remaining - 1u;
                GaussianPrimitive splat = GaussianPrimitive.make(gs_splats[slot]);
                float2 raw_alpha = float2(
                    visited[0] ? higsCoverage(splat, center[0]) : 0.0,
                    visited[1] ? higsCoverage(splat, center[1]) : 0.0);
                float2 alpha = min(raw_alpha, BLEND_ALPHA_MAX);
                bool contributes = any(alpha >= BLEND_ALPHA_MIN);
                if (wave_reduction ? !WaveActiveAnyTrue(contributes) : !contributes) continue;

                float2 mean = float2(0.0);
                float2 abs_mean = float2(0.0);
                float3 conic = float3(0.0);
                float amplitude = 0.0;
                float opacity = 0.0;
                float3 color = float3(0.0);
                float weight = 0.0;
                [unroll]
                for (uint p = 0u; p < 2u; ++p)
                {
                    if (alpha[p] < BLEND_ALPHA_MIN) continue;
                    float3 rgb = splat.color();
                    float opacity_weight = compositor.weight(alpha[p]);
                    float pixel_weight = prefix_t[p] * (opacity_weight * local_t[p]);
                    weight += pixel_weight;
                    color += dL[p].rgb * (pixel_weight * SH_C0);
                    residual[p] -= dot(dL[p].rgb, (rgb * opacity_weight * local_t[p]) * prefix_t[p]);
                    if (raw_alpha[p] <= BLEND_ALPHA_MAX)
                    {
                        float da = compositor.coverageGrad(alpha[p], dot(dL[p].rgb, rgb),
                            prefix_t[p] * local_t[p], residual[p], dL[p].a, final_t[p]);
                        float2 pixel_mean;
#if SPLAT_KERNEL == 0 && !defined(SPLAT_PROFILE_POWER)
                        float2 delta = center[p] - splat.mean;
                        // Convert the mean derivative back to the FP32 conic coordinates.
                        float3 inverse_covariance = higsInverseCovariance(splat.conic);
                        float scale = alpha[p] * da;
                        pixel_mean = scale * float2(
                            dot(inverse_covariance.xy, delta), dot(inverse_covariance.yz, delta));
                        conic -= scale * float3(
                            0.5 * delta.x * delta.x, delta.x * delta.y, 0.5 * delta.y * delta.y);
                        amplitude += scale / splat.amplitude;
#else
                        var differential = diffPair(splat);
                        bwd_diff(primitiveCoverage<GaussianPrimitive>)(differential, center[p], da);
                        pixel_mean = differential.d.mean;
                        conic += differential.d.conic;
                        amplitude += differential.d.amplitude;
                        opacity += differential.d.opacity;
#endif
                        mean += pixel_mean;
                        abs_mean += abs(pixel_mean);
                    }
                    local_t[p] *= compositor.transmittance(alpha[p]);
                }

                weight *= weight_scale;
                if (wave_reduction)
                {
                    mean = WaveActiveSum(mean);
                    conic = WaveActiveSum(conic);
                    amplitude = WaveActiveSum(amplitude);
                    opacity = WaveActiveSum(opacity);
                    color = WaveActiveSum(color);
                    if (track_screen_grad != 0u)
                        abs_mean = WaveActiveSum(abs_mean);
                    if (track_blend_weight != 0u)
                        weight = WaveActiveSum(weight);
                    if (!WaveIsFirstLane()) continue;
                }

                uint gid = sorted_gaussian_ids[start + slot];
                InterlockedAdd(grad_mean2d_x[gid], toFixed(mean.x * stride_scale));
                InterlockedAdd(grad_mean2d_y[gid], toFixed(mean.y * stride_scale));
                InterlockedAdd(grad_conic_a[gid], toFixed(conic.x * stride_scale));
                InterlockedAdd(grad_conic_b[gid], toFixed(conic.y * stride_scale));
                InterlockedAdd(grad_conic_c[gid], toFixed(conic.z * stride_scale));
                InterlockedAdd(grad_amplitude[gid], toFixed(amplitude * stride_scale));
#if SPLAT_KERNEL == 3
                InterlockedAdd(grad_opacity[gid], toFixed(opacity * stride_scale));
#endif
                InterlockedAdd(grad_color_r[gid], toFixed(color.r * stride_scale));
                InterlockedAdd(grad_color_g[gid], toFixed(color.g * stride_scale));
                InterlockedAdd(grad_color_b[gid], toFixed(color.b * stride_scale));
                if (track_screen_grad != 0u)
                {
                    InterlockedAdd(grad_2d_x_iter[gid], toFixed(abs_mean.x * stride_scale));
                    InterlockedAdd(grad_2d_y_iter[gid], toFixed(abs_mean.y * stride_scale));
                }
                if (track_blend_weight != 0u)
                    InterlockedAdd(blend_weight_accum[gid], toFixed(weight));
            }
        }
    }
}
