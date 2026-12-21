// DXR inline point queries adapted from StarsX/RayTracedSPH
// RQCommon.hlsli, RQDensity.hlsl and RQForce.hlsl. See LICENSE.
// Copyright (c) XU, Tianchen. All rights reserved.
// Accumulation follows this project's SPH equations and precise support test.
cbuffer Physics : register(b0)
{
    uint count;
    float h, h2, mass;
    float densityScale, selfDensity, invRestDensity, restDensity;
    float gas, halfSpiky, viscosityScale, gradScale;
    float lapScale, surfaceNormal, surfaceCoefficient;
};

struct Box { float3 lo; float3 hi; };
RaytracingAccelerationStructure particles : register(t0);
RWStructuredBuffer<float4> positions : register(u0);
RWStructuredBuffer<float4> velocities : register(u1);
RWStructuredBuffer<float2> values : register(u2);
RWStructuredBuffer<float3> accelerations : register(u3);
RWStructuredBuffer<uint> counts : register(u4);
RWStructuredBuffer<Box> bounds : register(u5);

RayDesc pointRay(float3 p)
{
    RayDesc ray;
    ray.Origin = p;
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 0;
    return ray;
}

uint indexOf(uint3 tid)
{
    return tid.y * (65535u * 128u) + tid.x;
}

[numthreads(128, 1, 1)]
void Bounds(uint3 tid : SV_DispatchThreadID)
{
    uint i = indexOf(tid);
    if (i >= count) return;
    float3 p = positions[i].xyz;
    // Conservative broad phase. Only points passing the original h2 count.
    Box box;
    box.lo = p - h * 1.0001f;
    box.hi = p + h * 1.0001f;
    bounds[i] = box;
}

[numthreads(128, 1, 1)]
void Density(uint3 tid : SV_DispatchThreadID)
{
    uint i = indexOf(tid);
    if (i >= count) return;
    float3 p = positions[i].xyz;
    RayQuery<RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_TRIANGLES> query;
    query.TraceRayInline(particles, RAY_FLAG_NONE, 255, pointRay(p));
    float sum = 0;
    uint hits = 0;
    while (query.Proceed())
    {
        if (query.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        float3 d = p - positions[query.CandidatePrimitiveIndex()].xyz;
        float r2 = dot(d, d);
        if (r2 < 1.e-12f || r2 > h2) continue;
        float t = h2 - r2;
        sum += t * t * t;
        ++hits;
    }
    float rho = sum * densityScale + selfDensity;
    float r = rho * invRestDensity;
    float pressure = (r*r*r*r*r*r*r - 1.f) * gas;
    values[i] = float2(rcp(rho < 1.e-12f ? restDensity : rho), pressure);
    counts[i] = hits;
}

[numthreads(128, 1, 1)]
void Force(uint3 tid : SV_DispatchThreadID)
{
    uint i = indexOf(tid);
    if (i >= count) return;
    float3 p = positions[i].xyz;
    float3 v = velocities[i].xyz;
    float2 self = values[i];
    RayQuery<RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_TRIANGLES> query;
    query.TraceRayInline(particles, RAY_FLAG_NONE, 255, pointRay(p));
    float3 pressure = 0, viscosity = 0, gradient = 0;
    float lap = 0;
    while (query.Proceed())
    {
        if (query.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        uint j = query.CandidatePrimitiveIndex();
        float3 d = p - positions[j].xyz;
        float r2 = dot(d, d);
        if (r2 < 1.e-12f || r2 > h2) continue;
        float2 other = values[j];
        float invR = rsqrt(r2);
        float q = h - r2 * invR;
        pressure -= d * (other.x * (self.y + other.y) * q * q * invR);
        viscosity += (velocities[j].xyz - v) * (other.x * q);
        float t = h2 - r2;
        gradient += d * (other.x * t * t);
        lap += other.x * t * (r2 - .75f * t);
    }
    gradient *= gradScale;
    lap *= lapScale * self.x;
    float norm2 = dot(gradient, gradient);
    float3 force = (pressure * halfSpiky + viscosity * viscosityScale) * mass;
    if (norm2 > 0 && norm2 * rsqrt(norm2) > surfaceNormal)
        force += gradient * (surfaceCoefficient * lap * rsqrt(norm2));
    accelerations[i] = force;
}
