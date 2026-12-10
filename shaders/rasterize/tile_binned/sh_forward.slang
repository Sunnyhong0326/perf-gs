// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Optional view-dependent SH forward (sh_degree > 0): once per gaussian, overwrites bin_count's
// BlendData.color (the DC color) with the full SH color, clamped at 0.

#include "../../common/types.slang"
#include "../../primitives/gaussian/sh.slang"

#include "common/execution.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void shForward(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<GaussianStorage> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<uint> features_rest,
    // Splats that touch no tile are never blended, so their color is never read.
    StructuredBuffer<uint> tile_count_per_gaussian,
    RWStructuredBuffer<BlendData> blend_data,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint max_splats)
{
    uint gid = dtid.x;
    if (gid >= max_splats) return;
    if (gid >= num_gaussians_counter[0]) return;
    if (tile_count_per_gaussian[gid] == 0u) return;

    Gaussian3D g = loadGaussian(gaussians[gid]);
    float3 cam_center = cameraCenterWorld(camera[0].view_matrix);

    uint active_coeffs = (active_sh_degree + 1u) * (active_sh_degree + 1u) - 1u;
    float3 rest[SH_REST_COEFFS] = loadSHRestActive(features_rest, gid, rest_floats,
                                                   active_coeffs);
    float3 rgb = max(shColorFromMean(g.sh0, rest, g.mean, cam_center,
                                     int(active_sh_degree)), 0.0);

    blend_data[gid].color = rgb;
}
