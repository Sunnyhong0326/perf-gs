// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Gaussian storage and optimizer-state structs. Python reads their layout by reflection.

#ifndef TRAINER_GAUSSIAN_TYPES
#define TRAINER_GAUSSIAN_TYPES

struct Gaussian3D
{
    float3 mean;
    float3 log_scale;
    float4 rot_quat;   // (w, x, y, z)
    float opacity;     // pre-sigmoid logit
    float3 sh0;        // linear RGB = 0.5 + C0 * sh0
};

// Offsets of each field in the flat gradient/optimizer channel order.
namespace GaussianChannel
{
    static const uint Mean = 0u;
    static const uint LogScale = 3u;
    static const uint Rotation = 6u;
    static const uint Opacity = 10u;
    static const uint Color = 11u;
    static const int Count = 14;
}

void normalizeGaussian3D(inout Gaussian3D primitive)
{
    primitive.rot_quat = normalize(primitive.rot_quat);
}

// Adam (m, v) per optimized field, in Gaussian3D field order.
struct AdamMoments
{
    float3 mean_m;
    float3 mean_v;
    float3 log_scale_m;
    float3 log_scale_v;
    float4 rot_m;
    float4 rot_v;
    float opacity_m;
    float opacity_v;
    float3 color_m;
    float3 color_v;
};

#include "../../common/adam_precision.slang"

#if defined(HIGS_FP16_STATE)
struct PackedGaussian3D
{
    float3 mean;
    half3 log_scale;
    half4 rot_quat;
    half opacity;
    half3 sh0;
};

typealias GaussianStorage = PackedGaussian3D;

Gaussian3D loadGaussian(GaussianStorage p)
{
    return {p.mean, float3(p.log_scale), float4(p.rot_quat), float(p.opacity), float3(p.sh0)};
}

GaussianStorage storeGaussian(Gaussian3D g)
{
    return {g.mean, half3(g.log_scale), half4(g.rot_quat), half(g.opacity), half3(g.sh0)};
}

float stochasticHalf(float value, inout uint rng)
{
    float magnitude = min(abs(value), 65504.0);
    uint near_bits = f32tof16(magnitude);
    float near_value = f16tof32(near_bits);
    if (magnitude == near_value) return value < 0.0 ? -near_value : near_value;

    uint low_bits = near_value > magnitude ? near_bits - 1u : near_bits;
    float low = f16tof32(low_bits);
    float high = f16tof32(low_bits + 1u);
    float probability = (magnitude - low) / (high - low);
    float noise = float(nextRoundingNoise(rng) >> 8u) * (1.0 / 16777216.0);
    float rounded = noise < probability ? high : low;
    return value < 0.0 ? -rounded : rounded;
}

float3 roundGaussianColor(float3 color, uint idx, uint step)
{
    uint rng = adamRoundingSeed(idx, step) ^ 0x067ED84Bu;
    [unroll]
    for (uint i = 0u; i < 3u; ++i)
        color[i] = stochasticHalf(color[i], rng);
    return color;
}

GaussianStorage storeGaussianAdam(Gaussian3D g, uint idx, uint step)
{
    uint rng = adamRoundingSeed(idx, step) ^ 0x7B43A135u;
    [unroll]
    for (uint i = 0u; i < 3u; ++i)
        g.log_scale[i] = stochasticHalf(g.log_scale[i], rng);
    g.sh0 = roundGaussianColor(g.sh0, idx, step);
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        g.rot_quat[i] = stochasticHalf(g.rot_quat[i], rng);
    g.opacity = stochasticHalf(g.opacity, rng);
    return storeGaussian(g);
}
#else
typealias GaussianStorage = Gaussian3D;

Gaussian3D loadGaussian(GaussianStorage g) { return g; }
GaussianStorage storeGaussian(Gaussian3D g) { return g; }
GaussianStorage storeGaussianAdam(Gaussian3D g, uint idx, uint step) { return g; }
float3 roundGaussianColor(float3 color, uint idx, uint step) { return color; }
#endif

#if defined(ADAM_MOMENTS_BF16)
struct AdamState
{
    uint3 mean_mv;       // bf16 (m, v)
    uint3 log_scale_mv;
    uint4 rot_mv;
    uint opacity_mv;
    uint3 color_mv;
};

AdamMoments loadAdamMoments(AdamState s)
{
    AdamMoments m;
    m.mean_m = bf16Lo(s.mean_mv);
    m.mean_v = bf16Hi(s.mean_mv);
    m.log_scale_m = bf16Lo(s.log_scale_mv);
    m.log_scale_v = bf16Hi(s.log_scale_mv);
    m.rot_m = bf16Lo(s.rot_mv);
    m.rot_v = bf16Hi(s.rot_mv);
    m.opacity_m = bf16Lo(s.opacity_mv);
    m.opacity_v = bf16Hi(s.opacity_mv);
    m.color_m = bf16Lo(s.color_mv);
    m.color_v = bf16Hi(s.color_mv);
    return m;
}

AdamState storeAdamMoments(AdamMoments m, uint seed)
{
    AdamState s;
    uint rng = seed;
    s.mean_mv = packBf16(m.mean_m, m.mean_v, rng);
    s.log_scale_mv = packBf16(m.log_scale_m, m.log_scale_v, rng);
    s.rot_mv = packBf16(m.rot_m, m.rot_v, rng);
    s.opacity_mv = packBf16(m.opacity_m, m.opacity_v, rng);
    s.color_mv = packBf16(m.color_m, m.color_v, rng);
    return s;
}
#else
struct AdamState
{
    AdamMoments moments;
};

AdamMoments loadAdamMoments(AdamState s)
{
    return s.moments;
}

AdamState storeAdamMoments(AdamMoments m, uint seed)
{
    AdamState s;
    s.moments = m;
    return s;
}
#endif

#endif // TRAINER_GAUSSIAN_TYPES
