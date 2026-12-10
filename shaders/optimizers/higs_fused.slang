// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "adam.slang"
#include "../rasterize/tile_binned/projection_backward.slang"
#include "../rasterize/tile_binned/sh_backward.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void higsFusedAdam(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<GaussianStorage> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<float> filter_3D,
    StructuredBuffer<uint> cluster_visible,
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
    StructuredBuffer<uint> rest_input,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    RWStructuredBuffer<uint> sh_group_state,
    uniform uint defer_sh,
    uniform AdamConfig cfg,
    uniform float pixels_per_step,
    uniform float lr_rest,
    uniform uint active_sh_degree,
    uniform uint rest_floats,
    uniform uint max_splats,
    uniform uint mip_enabled,
    uniform float kernel_size,
    uniform float w_opacity,
    uniform float w_scale)
{
    uint gid = dtid.x;
    uint n = num_gaussians_counter[0];
    if (gid >= n || gid >= max_splats || cluster_visible[gid / CLUSTER_SIZE] == 0u) return;

    uint sh_group = 2u * (gid / 32u);
    bool update_sh = true;
    if (defer_sh != 0u)
    {
        update_sh = sh_group_state[sh_group + 1u] != 0u;
        if (update_sh && gid % 32u == 0u) sh_group_state[sh_group] = cfg.step;
    }
    Gaussian3D g = loadGaussian(gaussians[gid]);
    vector<fixed_t, 3> mean = 0, scale = 0;
    vector<fixed_t, 4> rotation = 0;
    fixed_t opacity = grad_opacity[gid];
    fixed_t sx = grad_mean2d_x[gid], sy = grad_mean2d_y[gid];
    fixed_t sa = grad_conic_a[gid], sb = grad_conic_b[gid], sc = grad_conic_c[gid];
    fixed_t amplitude = grad_amplitude[gid];
    if ((sx | sy | sa | sb | sc | amplitude) != fixed_t(0))
    {
        grad_mean2d_x[gid] = grad_mean2d_y[gid] = fixed_t(0);
        grad_conic_a[gid] = grad_conic_b[gid] = grad_conic_c[gid] = fixed_t(0);
        grad_amplitude[gid] = fixed_t(0);
        ProjectionGradient p = higsProjectionGradient(g, camera[0],
            mip_enabled != 0u ? filter_3D[gid] : 0.0, kernel_size, mip_enabled,
            float2(fromFixed(sx), fromFixed(sy)), float3(fromFixed(sa), fromFixed(sb), fromFixed(sc)), amplitude);
        mean = vector<fixed_t, 3>(toFixed(p.mean.x), toFixed(p.mean.y), toFixed(p.mean.z));
        scale = vector<fixed_t, 3>(toFixed(p.log_scale.x), toFixed(p.log_scale.y), toFixed(p.log_scale.z));
        rotation = vector<fixed_t, 4>(toFixed(p.rotation.x), toFixed(p.rotation.y),
                                      toFixed(p.rotation.z), toFixed(p.rotation.w));
        if (amplitude != fixed_t(0)) opacity += toFixed(p.opacity);
    }

    // Form SH's view-direction gradient from the pre-Adam Gaussian.
    float3 rgb = float3(fromFixed(grad_color_r[gid]), fromFixed(grad_color_g[gid]), fromFixed(grad_color_b[gid]));
    float inv_pixels = 1.0 / max(pixels_per_step, 1.0);
    if (update_sh && rest_floats != 0u)
    {
        bool has_color = any(rgb != 0.0);
        SHGradient sh;
        if (has_color)
        {
            sh = higsSHGradient(g, rest_input, gid, rest_floats,
                cameraCenterWorld(camera[0].view_matrix), int(active_sh_degree), rgb);
            mean += vector<fixed_t, 3>(toFixed(sh.mean.x), toFixed(sh.mean.y), toFixed(sh.mean.z));
            rgb *= sh.mask;
        }
        uint active = min((active_sh_degree * (active_sh_degree + 2u)) * 3u, rest_floats);
        uint pbase = gid * halfFeatUints(rest_floats);
        uint rng = adamRoundingSeed(gid, cfg.step);
        for (uint u = 0u; u < halfFeatUints(active); ++u)
        {
            // Match the gradient rounding of the unfused packed SH buffer.
            uint gradient = has_color ? higsPackSHGradient(sh, u, rest_floats) : 0u;
            features_rest[pbase + u] = adamRestUpdate(rest_input[pbase + u], gradient, adam_rest,
                gid, u, active, max_splats, inv_pixels, lr_rest, cfg.bias_correction1, cfg.bias_correction2, rng);
        }
    }

    float inv_n = 1.0 / float(max(n, 1u));
    if (w_opacity > 0.0)
    {
        float sig = sigmoid(g.opacity);
        opacity += toFixed(w_opacity * sig * (1.0 - sig) * inv_n);
    }
    if (w_scale > 0.0)
    {
        float3 reg = w_scale * exp(g.log_scale) * inv_n;
        scale += vector<fixed_t, 3>(toFixed(reg.x), toFixed(reg.y), toFixed(reg.z));
    }

    AdamState state = adam_state[gid];
    if (!adamMainUpdate(g, state, gid, cfg,
        (float3(mean) * FIXED_INV_SCALE) * inv_pixels,
        (float3(scale) * FIXED_INV_SCALE) * inv_pixels,
        (float4(rotation) * FIXED_INV_SCALE) * inv_pixels,
        fromFixed(opacity) * inv_pixels, rgb * inv_pixels, update_sh)) return;
    gaussians[gid] = storeGaussianAdam(g, gid, cfg.step);
    adam_state[gid] = state;
    grad_opacity[gid] = fixed_t(0);
    grad_color_r[gid] = grad_color_g[gid] = grad_color_b[gid] = fixed_t(0);
}
