// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "adam.slang"
#include "../primitives/gaussian/sh.slang"

static const uint HIGS_SH_GROUP = 32u;
// Eight logical groups per workgroup, independent of native wave width.
groupshared uint visibility[8];
groupshared uint timestamps[8];

[shader("compute")]
[numthreads(256, 1, 1)]
void higsRestoreSH(
    uint3 dtid: SV_DispatchThreadID,
    uint3 lid: SV_GroupThreadID,
    uint3 group: SV_GroupID,
    RWStructuredBuffer<GaussianStorage> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    StructuredBuffer<uint> tile_count_per_gaussian,
    RWStructuredBuffer<BlendData> blend_data,
    RWStructuredBuffer<uint> group_state,
    RWStructuredBuffer<uint> history,
    uniform float4 schedule,
    uniform uint active_rest,
    uniform uint rest_floats,
    uniform uint max_splats,
    uniform uint completed,
    uniform uint history_base,
    uniform uint flush)
{
    uint gid = dtid.x;
    uint slot = lid.x / HIGS_SH_GROUP;
    uint group_offset = 2u * (gid / HIGS_SH_GROUP);
    bool leader = lid.x % HIGS_SH_GROUP == 0u;
    if (group.x == 0u && lid.x == 0u && flush == 0u)
    {
        // Every other invocation reads only earlier entries.
        uint offset = (completed - history_base) * 5u;
        history[offset] = asuint(schedule.x);
        history[offset + 1u] = asuint(schedule.y);
        history[offset + 2u] = asuint(schedule.z);
        history[offset + 3u] = asuint(schedule.w);
        history[offset + 4u] = active_rest;
    }
    uint n = min(num_gaussians_counter[0], max_splats);
    if (group.x * 256u >= n) return;
    if (leader)
    {
        visibility[slot] = flush;
        timestamps[slot] = gid < n ? max(group_state[group_offset], history_base) : completed;
    }
    GroupMemoryBarrierWithGroupSync();
    bool binned = gid < n && flush == 0u && tile_count_per_gaussian[gid] != 0u;
    if (binned) InterlockedOr(visibility[slot], 1u);
    GroupMemoryBarrierWithGroupSync();
    if (gid >= n) return;
    uint visible = visibility[slot];
    uint timestamp = timestamps[slot];
    if (leader)
    {
        group_state[group_offset + 1u] = visible;
        if (visible != 0u) group_state[group_offset] = completed;
    }
    if (visible == 0u) return;
    if (timestamp >= completed)
    {
        if (binned && rest_floats == 0u)
            blend_data[gid].color = shDC(float3(gaussians[gid].sh0));
        return;
    }

    Gaussian3D g = loadGaussian(gaussians[gid]);
    AdamMoments moments = loadAdamMoments(adam_state[gid]);
    uint feature_base = gid * halfFeatUints(rest_floats);
    for (uint step = timestamp + 1u; step <= completed; ++step)
    {
        uint offset = (step - 1u - history_base) * 5u;
        float lr_dc = asfloat(history[offset]);
        float lr_rest = asfloat(history[offset + 1u]);
        float bc1 = asfloat(history[offset + 2u]);
        float bc2 = asfloat(history[offset + 3u]);
        uint active = history[offset + 4u];
        g.sh0 = adam_vec3(g.sh0, float3(0.0), moments.color_m, moments.color_v, lr_dc, bc1, bc2);
        g.sh0 = roundGaussianColor(g.sh0, gid, step);
        AdamState rounded = storeAdamMoments(moments, adamRoundingSeed(gid, step));
        AdamMoments restored = loadAdamMoments(rounded);
        moments.color_m = restored.color_m;
        moments.color_v = restored.color_v;
        uint rng = adamRoundingSeed(gid, step);
        for (uint u = 0u; u < halfFeatUints(active); ++u)
            features_rest[feature_base + u] = adamRestUpdate(features_rest[feature_base + u], 0u,
                adam_rest, gid, u, active, max_splats, 1.0, lr_rest, bc1, bc2, rng);
    }
    gaussians[gid].sh0 = storeGaussian(g).sh0;
    // The rounded values are already representable. The seed does not affect the store.
    adam_state[gid] = storeAdamMoments(moments, 0u);
    if (binned && rest_floats == 0u)
        blend_data[gid].color = shDC(g.sh0);
}
