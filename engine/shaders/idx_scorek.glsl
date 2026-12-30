#extension GL_EXT_buffer_reference : require

layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };

layout(push_constant) uniform P {
    F32 iq;
    U32 kblk;
    F32 sc;
    uint pos0;
    uint nsel;
    uint stride;
    uint heads;
    uint hd;
    uint q_stride;
    uint ntok;
} p;

#ifndef TOK
#define TOK 8
#endif

shared float q[TOK * 512];

#define ACC_D(j, d) { uint qb = uint(j) * nq + qo + 2u * i; d += q[qb] * k.x + q[qb + 1u] * k.y; }
#ifdef KBLK_Q8
#define ACC_DK(j, d, ii, kk) { uint qb = uint(j) * nq + qo + 2u * (ii); d += q[qb] * kk.x + q[qb + 1u] * kk.y; }
#define ACC_PAIR2(ii, kk) ACC_DK(0, d0, ii, kk); ACC_DK(1, d1, ii, kk);
#if TOK >= 4
#define ACC_PAIR4(ii, kk) ACC_PAIR2(ii, kk) ACC_DK(2, d2, ii, kk); ACC_DK(3, d3, ii, kk);
#endif
#if TOK >= 8
#define ACC_PAIR8(ii, kk) ACC_PAIR4(ii, kk) ACC_DK(4, d4, ii, kk); ACC_DK(5, d5, ii, kk); ACC_DK(6, d6, ii, kk); ACC_DK(7, d7, ii, kk);
#endif
#endif
#define ADD_MAX(d, s) s += max(d, 0.0);
#define STORE_S(j, s) if (uint(j) < cnt) { uint tk = gtok + uint(j); uint pos = p.pos0 + tk; uint cb = pos >> 2; if (cb > p.nsel && b < cb) p.sc.v[tk * p.stride + b] = s * inv; }

void main() {
    uint gtok = gl_WorkGroupID.y * uint(TOK);
    if (gtok >= p.ntok) return;
    uint cnt = min(uint(TOK), p.ntok - gtok);
    uint lid = gl_LocalInvocationID.x;
    uint nq = p.heads * p.hd;
    for (uint i = lid; i < uint(TOK) * nq; i += 256u) {
        uint j = i / nq;
        uint off = i - j * nq;
        q[i] = j < cnt ? p.iq.v[(gtok + j) * p.q_stride + off] : 0.0;
    }
    barrier();
    uint b0 = gl_WorkGroupID.x * 256u;
    uint cb_max = (p.pos0 + gtok + cnt - 1u) >> 2;
    if (b0 >= cb_max) return;
    uint b = b0 + lid;
    if (b >= cb_max) return;
    uint hw = p.hd / 2u;
#ifdef KBLK_Q8
    uint qw = p.hd / 4u;
    uint kb = b * (qw + p.hd / 32u);
#endif
    float s0 = 0.0, s1 = 0.0;
#if TOK >= 4
    float s2 = 0.0, s3 = 0.0;
#endif
#if TOK >= 8
    float s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
#endif
    for (uint h = 0u; h < p.heads; h++) {
        uint qo = h * p.hd;
        float d0 = 0.0, d1 = 0.0;
#if TOK >= 4
        float d2 = 0.0, d3 = 0.0;
#endif
#if TOK >= 8
        float d4 = 0.0, d5 = 0.0, d6 = 0.0, d7 = 0.0;
#endif
#ifdef KBLK_Q8
        for (uint s = 0u; s < p.hd / 32u; s++) {
            float scale = uintBitsToFloat(p.kblk.v[kb + qw + s]);
            for (uint j8 = 0u; j8 < 8u; j8++) {
                uint jw = s * 8u + j8;
                uint w = p.kblk.v[kb + jw];
                vec4 k4 = vec4(float(int(w << 24u) >> 24), float(int(w << 16u) >> 16),
                               float(int(w << 8u) >> 8), float(int(w) >> 24)) * scale;
#if TOK >= 8
                ACC_PAIR8(2u * jw, k4.xy);
                ACC_PAIR8(2u * jw + 1u, k4.zw);
#elif TOK >= 4
                ACC_PAIR4(2u * jw, k4.xy);
                ACC_PAIR4(2u * jw + 1u, k4.zw);
#else
                ACC_PAIR2(2u * jw, k4.xy);
                ACC_PAIR2(2u * jw + 1u, k4.zw);
#endif
            }
        }
#else
        for (uint i = 0u; i < hw; i++) {
            vec2 k = unpackHalf2x16(p.kblk.v[b * hw + i]);
            ACC_D(0, d0);
            ACC_D(1, d1);
#if TOK >= 4
            ACC_D(2, d2);
            ACC_D(3, d3);
#endif
#if TOK >= 8
            ACC_D(4, d4);
            ACC_D(5, d5);
            ACC_D(6, d6);
            ACC_D(7, d7);
#endif
        }
#endif
        ADD_MAX(d0, s0);
        ADD_MAX(d1, s1);
#if TOK >= 4
        ADD_MAX(d2, s2);
        ADD_MAX(d3, s3);
#endif
#if TOK >= 8
        ADD_MAX(d4, s4);
        ADD_MAX(d5, s5);
        ADD_MAX(d6, s6);
        ADD_MAX(d7, s7);
#endif
    }
    float inv = inversesqrt(float(p.hd));
    STORE_S(0, s0);
    STORE_S(1, s1);
#if TOK >= 4
    STORE_S(2, s2);
    STORE_S(3, s3);
#endif
#if TOK >= 8
    STORE_S(4, s4);
    STORE_S(5, s5);
    STORE_S(6, s6);
    STORE_S(7, s7);
#endif
}
