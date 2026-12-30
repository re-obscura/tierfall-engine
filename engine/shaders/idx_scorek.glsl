#extension GL_EXT_buffer_reference : require
#ifdef IDX_DP4A
#extension GL_EXT_integer_dot_product : require
#endif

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
    U32 q8;
} p;

#ifndef TOK
#define TOK 8
#endif

// AoS: [block][nw]; SoA: [word][stride] with stride = nblk (coalesced block loads).
#ifdef KBLK_SOA
#define KV(bb, jw, nw) p.kblk.v[(jw) * p.stride + min((bb), p.stride - 1u)]
#else
#define KV(bb, jw, nw) p.kblk.v[(bb) * (nw) + (jw)]
#endif

#if defined(KBLK_Q8) && defined(IDX_DP4A)
shared uint q8s[TOK * 144];
#elif defined(KBLK_Q8)
shared vec4 q4[TOK * 128];
#else
shared float q[TOK * 512];
#endif

#define ACC_D(j, d) { uint qb = uint(j) * nq + qo + 2u * i; d += q[qb] * k.x + q[qb + 1u] * k.y; }
#ifdef KBLK_Q8
// One kblk word holds 4 int8 dims; load 4 q floats as one vec4 and reuse them
// across NB independent blocks (strided by 256 so warps stay coalesced).
#if TOK >= 4
#define NB 2
#else
#define NB 4
#endif
#define Q8_QLOAD(qv, t, qo, jw) vec4 qv = q4[uint(t) * nq4 + (qo >> 2u) + (jw)];
#define Q8_ACC(qv, d, kk) { d += qv.x * kk.x + qv.y * kk.y; d += qv.z * kk.z + qv.w * kk.w; }
#define Q8_K4(w, sc) (vec4(float(int((w) << 24u) >> 24), float(int((w) << 16u) >> 16), float(int((w) << 8u) >> 8), float(int(w) >> 24)) * (sc))
#define Q8_CB(j) uint cbt##j = (p.pos0 + gtok + uint(j)) >> 2; bool cbok##j = cbt##j > p.nsel;
#define Q8_STORE(bb, j, sj) if (uint(j) < cnt && cbok##j && bb < cbt##j) p.sc.v[(gtok + uint(j)) * p.stride + bb] = sj * inv;
#if TOK >= 8
#define Q8_LOADS(qo, jw) Q8_QLOAD(qt0, 0, qo, jw); Q8_QLOAD(qt1, 1, qo, jw); Q8_QLOAD(qt2, 2, qo, jw); Q8_QLOAD(qt3, 3, qo, jw); Q8_QLOAD(qt4, 4, qo, jw); Q8_QLOAD(qt5, 5, qo, jw); Q8_QLOAD(qt6, 6, qo, jw); Q8_QLOAD(qt7, 7, qo, jw);
#define Q8_ACCS(P, kk) Q8_ACC(qt0, P##0, kk); Q8_ACC(qt1, P##1, kk); Q8_ACC(qt2, P##2, kk); Q8_ACC(qt3, P##3, kk); Q8_ACC(qt4, P##4, kk); Q8_ACC(qt5, P##5, kk); Q8_ACC(qt6, P##6, kk); Q8_ACC(qt7, P##7, kk);
#define Q8_ADDMAXS(P, S) S##0 += max(P##0, 0.0); S##1 += max(P##1, 0.0); S##2 += max(P##2, 0.0); S##3 += max(P##3, 0.0); S##4 += max(P##4, 0.0); S##5 += max(P##5, 0.0); S##6 += max(P##6, 0.0); S##7 += max(P##7, 0.0);
#define Q8_CBS Q8_CB(0) Q8_CB(1) Q8_CB(2) Q8_CB(3) Q8_CB(4) Q8_CB(5) Q8_CB(6) Q8_CB(7)
#define Q8_STORES(bb, S) Q8_STORE(bb, 0, S##0); Q8_STORE(bb, 1, S##1); Q8_STORE(bb, 2, S##2); Q8_STORE(bb, 3, S##3); Q8_STORE(bb, 4, S##4); Q8_STORE(bb, 5, S##5); Q8_STORE(bb, 6, S##6); Q8_STORE(bb, 7, S##7);
#elif TOK >= 4
#define Q8_LOADS(qo, jw) Q8_QLOAD(qt0, 0, qo, jw); Q8_QLOAD(qt1, 1, qo, jw); Q8_QLOAD(qt2, 2, qo, jw); Q8_QLOAD(qt3, 3, qo, jw);
#define Q8_ACCS(P, kk) Q8_ACC(qt0, P##0, kk); Q8_ACC(qt1, P##1, kk); Q8_ACC(qt2, P##2, kk); Q8_ACC(qt3, P##3, kk);
#define Q8_ADDMAXS(P, S) S##0 += max(P##0, 0.0); S##1 += max(P##1, 0.0); S##2 += max(P##2, 0.0); S##3 += max(P##3, 0.0);
#define Q8_CBS Q8_CB(0) Q8_CB(1) Q8_CB(2) Q8_CB(3)
#define Q8_STORES(bb, S) Q8_STORE(bb, 0, S##0); Q8_STORE(bb, 1, S##1); Q8_STORE(bb, 2, S##2); Q8_STORE(bb, 3, S##3);
#else
#define Q8_LOADS(qo, jw) Q8_QLOAD(qt0, 0, qo, jw); Q8_QLOAD(qt1, 1, qo, jw);
#define Q8_ACCS(P, kk) Q8_ACC(qt0, P##0, kk); Q8_ACC(qt1, P##1, kk);
#define Q8_ADDMAXS(P, S) S##0 += max(P##0, 0.0); S##1 += max(P##1, 0.0);
#define Q8_CBS Q8_CB(0) Q8_CB(1)
#define Q8_STORES(bb, S) Q8_STORE(bb, 0, S##0); Q8_STORE(bb, 1, S##1);
#endif
#define Q8_ZERO(P) float P##0 = 0.0; float P##1 = 0.0;
#if TOK >= 4
#define Q8_ZERO4(P) Q8_ZERO(P) float P##2 = 0.0; float P##3 = 0.0;
#if TOK >= 8
#define Q8_ZEROS(P) Q8_ZERO4(P) float P##4 = 0.0; float P##5 = 0.0; float P##6 = 0.0; float P##7 = 0.0;
#else
#define Q8_ZEROS(P) Q8_ZERO4(P)
#endif
#else
#define Q8_ZEROS(P) Q8_ZERO(P)
#endif
#define Q8_BB1 (bb0 + 256u)
#if NB == 4
#define Q8_BB2 (bb0 + 512u)
#define Q8_BB3 (bb0 + 768u)
#endif
#endif
#if defined(KBLK_Q8) && defined(IDX_DP4A)
#define DQ_QW(t, jw) uint dq##t = q8s[uint(t) * 144u + qbase + (jw)];
#define DQ_WORDS2 uint w0 = KV(bb0, jw, nw); uint w1 = KV(bb1, jw, nw);
#define DQ_WORDS4 DQ_WORDS2 uint w2 = KV(bb2, jw, nw); uint w3 = KV(bb3, jw, nw);
#if TOK >= 8
#define DQ_GZERO int g0_0=0,g0_1=0,g0_2=0,g0_3=0,g0_4=0,g0_5=0,g0_6=0,g0_7=0,g1_0=0,g1_1=0,g1_2=0,g1_3=0,g1_4=0,g1_5=0,g1_6=0,g1_7=0;
#define DQ_QWORDS DQ_QW(0, jw) DQ_QW(1, jw) DQ_QW(2, jw) DQ_QW(3, jw) DQ_QW(4, jw) DQ_QW(5, jw) DQ_QW(6, jw) DQ_QW(7, jw)
#define DQ_DOT2(t) g0_##t += dotPacked4x8EXT(int(w0), int(dq##t)); g1_##t += dotPacked4x8EXT(int(w1), int(dq##t));
#define DQ_DOTS DQ_DOT2(0) DQ_DOT2(1) DQ_DOT2(2) DQ_DOT2(3) DQ_DOT2(4) DQ_DOT2(5) DQ_DOT2(6) DQ_DOT2(7)
#define DQ_ADD2(t) { float qs = uintBitsToFloat(q8s[uint(t) * 144u + qbase + qw + si]); a0_##t += float(g0_##t) * (sc0 * qs); a1_##t += float(g1_##t) * (sc1 * qs); }
#define DQ_GADD DQ_ADD2(0) DQ_ADD2(1) DQ_ADD2(2) DQ_ADD2(3) DQ_ADD2(4) DQ_ADD2(5) DQ_ADD2(6) DQ_ADD2(7)
#define DQ_WORDS DQ_WORDS2
#elif TOK >= 4
#define DQ_GZERO int g0_0=0,g0_1=0,g0_2=0,g0_3=0,g1_0=0,g1_1=0,g1_2=0,g1_3=0;
#define DQ_QWORDS DQ_QW(0, jw) DQ_QW(1, jw) DQ_QW(2, jw) DQ_QW(3, jw)
#define DQ_DOT2(t) g0_##t += dotPacked4x8EXT(int(w0), int(dq##t)); g1_##t += dotPacked4x8EXT(int(w1), int(dq##t));
#define DQ_DOTS DQ_DOT2(0) DQ_DOT2(1) DQ_DOT2(2) DQ_DOT2(3)
#define DQ_ADD2(t) { float qs = uintBitsToFloat(q8s[uint(t) * 144u + qbase + qw + si]); a0_##t += float(g0_##t) * (sc0 * qs); a1_##t += float(g1_##t) * (sc1 * qs); }
#define DQ_GADD DQ_ADD2(0) DQ_ADD2(1) DQ_ADD2(2) DQ_ADD2(3)
#define DQ_WORDS DQ_WORDS2
#else
#define DQ_GZERO int g0_0=0,g0_1=0,g1_0=0,g1_1=0,g2_0=0,g2_1=0,g3_0=0,g3_1=0;
#define DQ_QWORDS DQ_QW(0, jw) DQ_QW(1, jw)
#define DQ_DOT4(t) g0_##t += dotPacked4x8EXT(int(w0), int(dq##t)); g1_##t += dotPacked4x8EXT(int(w1), int(dq##t)); g2_##t += dotPacked4x8EXT(int(w2), int(dq##t)); g3_##t += dotPacked4x8EXT(int(w3), int(dq##t));
#define DQ_DOTS DQ_DOT4(0) DQ_DOT4(1)
#define DQ_ADD4(t) { float qs = uintBitsToFloat(q8s[uint(t) * 144u + qbase + qw + si]); a0_##t += float(g0_##t) * (sc0 * qs); a1_##t += float(g1_##t) * (sc1 * qs); a2_##t += float(g2_##t) * (sc2 * qs); a3_##t += float(g3_##t) * (sc3 * qs); }
#define DQ_GADD DQ_ADD4(0) DQ_ADD4(1)
#define DQ_WORDS DQ_WORDS4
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
#if defined(KBLK_Q8) && defined(IDX_DP4A)
    uint nw = p.hd / 4u + p.hd / 32u;
    uint nqs = p.heads * nw;
    for (uint i = lid; i < uint(TOK) * nqs; i += 256u) {
        uint j = i / nqs;
        uint off = i - j * nqs;
        q8s[j * 144u + off] = j < cnt ? p.q8.v[(gtok + j) * nqs + off] : 0u;
    }
#elif defined(KBLK_Q8)
    uint nq4 = nq >> 2u;
    for (uint i = lid; i < uint(TOK) * nq4; i += 256u) {
        uint j = i / nq4;
        uint off = i - j * nq4;
        uint ib = (gtok + j) * p.q_stride + 4u * off;
        q4[i] = j < cnt ? vec4(p.iq.v[ib], p.iq.v[ib + 1u], p.iq.v[ib + 2u], p.iq.v[ib + 3u]) : vec4(0.0);
    }
#else
    for (uint i = lid; i < uint(TOK) * nq; i += 256u) {
        uint j = i / nq;
        uint off = i - j * nq;
        q[i] = j < cnt ? p.iq.v[(gtok + j) * p.q_stride + off] : 0.0;
    }
#endif
    barrier();
    uint b0 = gl_WorkGroupID.x * 256u;
    uint cb_max = (p.pos0 + gtok + cnt - 1u) >> 2;
    if (b0 >= cb_max) return;
#if defined(KBLK_Q8) && defined(IDX_DP4A)
    uint qw = p.hd / 4u;
    uint nsc = p.hd / 32u;
    if (b0 * uint(NB) >= cb_max) return;
    uint bb0 = b0 * uint(NB) + lid;
    uint kb0 = bb0 * nw;
    uint bb1 = Q8_BB1;
    uint kb1 = bb1 * nw;
#if NB == 4
    uint bb2 = Q8_BB2;
    uint kb2 = bb2 * nw;
    uint bb3 = Q8_BB3;
    uint kb3 = bb3 * nw;
#endif
    Q8_CBS
    Q8_ZEROS(s0_)
    Q8_ZEROS(s1_)
#if NB == 4
    Q8_ZEROS(s2_)
    Q8_ZEROS(s3_)
#endif
    for (uint h = 0u; h < p.heads; h++) {
        uint qbase = h * nw;
        Q8_ZEROS(a0_)
        Q8_ZEROS(a1_)
#if NB == 4
        Q8_ZEROS(a2_)
        Q8_ZEROS(a3_)
#endif
        for (uint si = 0u; si < nsc; si++) {
            float sc0 = uintBitsToFloat(KV(bb0, qw + si, nw));
            float sc1 = uintBitsToFloat(KV(bb1, qw + si, nw));
#if NB == 4
            float sc2 = uintBitsToFloat(KV(bb2, qw + si, nw));
            float sc3 = uintBitsToFloat(KV(bb3, qw + si, nw));
#endif
            DQ_GZERO
            for (uint j8 = 0u; j8 < 8u; j8++) {
                uint jw = si * 8u + j8;
                DQ_QWORDS
                DQ_WORDS
                DQ_DOTS
            }
            DQ_GADD
        }
        Q8_ADDMAXS(a0_, s0_)
        Q8_ADDMAXS(a1_, s1_)
#if NB == 4
        Q8_ADDMAXS(a2_, s2_)
        Q8_ADDMAXS(a3_, s3_)
#endif
    }
    float inv = inversesqrt(float(p.hd));
    Q8_STORES(bb0, s0_)
    Q8_STORES(bb1, s1_)
#if NB == 4
    Q8_STORES(bb2, s2_)
    Q8_STORES(bb3, s3_)
#endif
#elif defined(KBLK_Q8)
    uint qw = p.hd / 4u;
    uint nsc = p.hd / 32u;
    uint nw = qw + nsc;
    if (b0 * uint(NB) >= cb_max) return;
    uint bb0 = b0 * uint(NB) + lid;
    uint kb0 = bb0 * nw;
    uint bb1 = Q8_BB1;
    uint kb1 = bb1 * nw;
#if NB == 4
    uint bb2 = Q8_BB2;
    uint kb2 = bb2 * nw;
    uint bb3 = Q8_BB3;
    uint kb3 = bb3 * nw;
#endif
    Q8_CBS
    Q8_ZEROS(s0_)
    Q8_ZEROS(s1_)
#if NB == 4
    Q8_ZEROS(s2_)
    Q8_ZEROS(s3_)
#endif
    for (uint h = 0u; h < p.heads; h++) {
        uint qo = h * p.hd;
        Q8_ZEROS(a0_)
        Q8_ZEROS(a1_)
#if NB == 4
        Q8_ZEROS(a2_)
        Q8_ZEROS(a3_)
#endif
        for (uint si = 0u; si < nsc; si++) {
            float sc0 = uintBitsToFloat(KV(bb0, qw + si, nw));
            float sc1 = uintBitsToFloat(KV(bb1, qw + si, nw));
#if NB == 4
            float sc2 = uintBitsToFloat(KV(bb2, qw + si, nw));
            float sc3 = uintBitsToFloat(KV(bb3, qw + si, nw));
#endif
            for (uint j8 = 0u; j8 < 8u; j8++) {
                uint jw = si * 8u + j8;
                Q8_LOADS(qo, jw);
                uint w0 = KV(bb0, jw, nw);
                uint w1 = KV(bb1, jw, nw);
#if NB == 4
                uint w2 = KV(bb2, jw, nw);
                uint w3 = KV(bb3, jw, nw);
#endif
                vec4 k0 = Q8_K4(w0, sc0);
                vec4 k1 = Q8_K4(w1, sc1);
                Q8_ACCS(a0_, k0);
                Q8_ACCS(a1_, k1);
#if NB == 4
                vec4 k2 = Q8_K4(w2, sc2);
                vec4 k3 = Q8_K4(w3, sc3);
                Q8_ACCS(a2_, k2);
                Q8_ACCS(a3_, k3);
#endif
            }
        }
        Q8_ADDMAXS(a0_, s0_)
        Q8_ADDMAXS(a1_, s1_)
#if NB == 4
        Q8_ADDMAXS(a2_, s2_)
        Q8_ADDMAXS(a3_, s3_)
#endif
    }
    float inv = inversesqrt(float(p.hd));
    Q8_STORES(bb0, s0_)
    Q8_STORES(bb1, s1_)
#if NB == 4
    Q8_STORES(bb2, s2_)
    Q8_STORES(bb3, s3_)
#endif
#else
    uint b = b0 + lid;
    if (b >= cb_max) return;
    uint hw = p.hd / 2u;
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
        for (uint i = 0u; i < hw; i++) {
            vec2 k = unpackHalf2x16(KV(b, i, hw));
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
#endif
}
