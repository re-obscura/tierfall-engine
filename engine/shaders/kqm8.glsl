#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require

// Tiled q8-activation GEMM for native Q5_K (13) / IQ4_XS (23) weights.
// Structure mirrors mm8s32.comp / mm8s.comp: R=16 rows, T=32 or 64 tokens,
// single-pass int8 x (q8rows), DP4A, with weight sub-blocks unpacked on the fly.
layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U8 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer F32R { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };

layout(push_constant) uniform P {
    U8 w;
    U32 xq1;
    F32R xd1;
    F32R xs;
    F32 y;
    uint cols;
    uint rows;
    uint n_tok;
    uint y_stride;
    uint row_bytes;
} p;

#ifndef KQT
#define KQT 32u
#endif
#ifndef KQFORMAT
#define KQFORMAT 13
#endif

const uint R = 16u;
const uint T = KQT;
const uint KW = 32u;
const uint STRIDE = 33u;
const uint WB = 8u;
const uint XIT = T / 8u;
const uint NTT = T / 32u;
const uint Bsz = KQFORMAT == 13 ? 176u : 136u;

const int KV[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
shared int klut[16];

uint uexp(uint q, uint h, bool odd, uint bp) {
    uint nib = odd ? ((q >> 4u) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
    uint hi = ((h >> bp) & 0x01010101u) << 4u;
    return nib + hi;
}

uint code4(uint n) {
    uint v = uint(klut[n & 15u]) & 255u;
    v |= (uint(klut[(n >> 8u) & 15u]) & 255u) << 8u;
    v |= (uint(klut[(n >> 16u) & 15u]) & 255u) << 16u;
    v |= (uint(klut[(n >> 24u) & 15u]) & 255u) << 24u;
    return v;
}

shared uint ws[R * STRIDE];
shared uint xs1[T * STRIDE];
shared float wd[4u * R];
shared float wo[4u * R];
shared float xd1[4u * T];
shared float xs[4u * T];

uint b8(U8 buf, uint i) {
    return (buf.v[i >> 2u] >> (8u * (i & 3u))) & 255u;
}

float fh(U8 buf, uint i) {
    uint h = b8(buf, i) | (b8(buf, i + 1u) << 8u);
    uint sign = (h >> 15u) & 1u;
    uint e = (h >> 10u) & 31u;
    uint m = h & 1023u;
    uint bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = sign << 31u;
        } else {
            uint ee = 113u;
            uint mm = m;
            while ((mm & 1024u) == 0u) { mm <<= 1u; ee -= 1u; }
            bits = (sign << 31u) | (ee << 23u) | ((mm & 1023u) << 13u);
        }
    } else if (e == 31u) {
        bits = (sign << 31u) | (0xffu << 23u) | (m << 13u);
    } else {
        bits = (sign << 31u) | ((e + 112u) << 23u) | (m << 13u);
    }
    return uintBitsToFloat(bits);
}

float kscale13(U8 raw, uint off, uint bi, out float neg_ml) {
    float d = fh(raw, off);
    float dmin = fh(raw, off + 2u);
    uint s, m;
    if (bi < 4u) {
        s = b8(raw, off + 4u + bi) & 63u;
        m = b8(raw, off + 8u + bi) & 63u;
    } else {
        uint lo = b8(raw, off + bi + 8u);
        uint hi = b8(raw, off + bi + 4u);
        uint prev = b8(raw, off + bi);
        s = (lo & 15u) | ((prev >> 6u) << 4u);
        m = (lo >> 4u) | ((hi >> 6u) << 4u);
    }
    neg_ml = -(dmin * float(m));
    return d * float(s);
}

float kscale23(U8 raw, uint off, uint bi) {
    float d = fh(raw, off);
    uint sh = b8(raw, off + 2u) | (b8(raw, off + 3u) << 8u);
    uint sl = b8(raw, off + 4u + (bi >> 1u));
    uint ls = ((sl >> (4u * (bi & 1u))) & 15u) | (((sh >> (2u * bi)) & 3u) << 4u);
    return d * float(int(ls) - 32);
}

uint wword13(U8 raw, uint off, uint bi, uint k) {
    uint j = bi >> 1u;
    uint bit = 1u << (2u * j + (bi & 1u));
    uint base = off + 48u + 32u * j;
    uint v = 0u;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint l = 4u * k + i;
        uint qb = b8(raw, base + l);
        uint hb = b8(raw, off + 16u + l);
        uint nib = (bi & 1u) == 0u ? (qb & 15u) : (qb >> 4u);
        v |= (nib + ((hb & bit) != 0u ? 16u : 0u)) << (8u * i);
    }
    return v;
}

uint wword23(U8 raw, uint off, uint bi, uint k) {
    uint base = off + 8u + 16u * bi;
    uint v = 0u;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint l = 4u * k + i;
        uint qb = b8(raw, base + (l & 15u));
        uint nib = l < 16u ? (qb & 15u) : (qb >> 4u);
        v |= (uint(KV[int(nib)]) & 255u) << (8u * i);
    }
    return v;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint r0 = gl_WorkGroupID.x * R;
    uint t0 = gl_WorkGroupID.y * T;
    uint cols_w = p.cols >> 2u;
    uint nb = p.cols >> 5u;
    uint lx = tid & 31u;
    uint ly = tid >> 5u;
    uint rp = tid & 7u;
    uint tp = tid >> 3u;
    uint tk = tid & 7u;
    uint tsb = (tid >> 3u) & 3u;
    uint trow = tid >> 5u;
    if (tid < 16u) klut[tid] = KV[int(tid)];
    barrier();

    float cA[NTT];
    float cB[NTT];
    [[unroll]] for (uint ti = 0u; ti < NTT; ti++) { cA[ti] = 0.0; cB[ti] = 0.0; }
    for (uint kw0 = 0u; kw0 < cols_w; kw0 += KW) {
        uint b0 = kw0 >> 3u;
        uint blk256 = kw0 >> 6u;
        uint off256 = blk256 * Bsz;
        uint base_bi = (b0 & 4u);
        [[unroll]] for (uint it = 0u; it < 2u; it++) {
            uint lr = trow + 8u * it;
            uint gr = r0 + lr;
            uint v = 0u;
            if (gr < p.rows) {
                uint off = gr * p.row_bytes + off256;
                uint bi = base_bi | tsb;
                #if KQFORMAT == 13
                uint j = bi >> 1u;
                uint qw = p.w.v[((off + 48u + 32u * j) >> 2u) + tk];
                uint hw = p.w.v[((off + 16u) >> 2u) + tk];
                v = uexp(qw, hw, (bi & 1u) != 0u, 2u * j + (bi & 1u));
                #else
                uint nibw = p.w.v[((off + 8u + 16u * bi) >> 2u) + (tk & 3u)];
                uint n4 = tk < 4u ? (nibw & 0x0F0F0F0Fu) : ((nibw >> 4u) & 0x0F0F0F0Fu);
                v = code4(n4);
                #endif
            }
            ws[lr * STRIDE + tsb * WB + tk] = v;
        }
        [[unroll]] for (uint it = 0u; it < XIT; it++) {
            uint lt = ly + 8u * it;
            uint gt = t0 + lt;
            uint v1 = 0u;
            if (gt < p.n_tok) {
                v1 = p.xq1.v[gt * cols_w + kw0 + lx];
            }
            xs1[lt * STRIDE + lx] = v1;
        }
        if (tk == 0u) {
            [[unroll]] for (uint it = 0u; it < 2u; it++) {
                uint lr = trow + 8u * it;
                uint bi = base_bi | tsb;
                float wv = 0.0;
                float ov = 0.0;
                if (r0 + lr < p.rows) {
                    uint off = (r0 + lr) * p.row_bytes + off256;
                    #if KQFORMAT == 13
                    wv = kscale13(p.w, off, bi, ov);
                    #else
                    wv = kscale23(p.w, off, bi);
                    #endif
                }
                wd[tsb * R + lr] = wv;
                #if KQFORMAT == 13
                wo[tsb * R + lr] = ov;
                #endif
            }
        }
        {
            uint srow = tid >> 2u;
            uint sblk = tid & 3u;
            if (srow < T) {
                float v1 = 0.0;
                float vs = 0.0;
                if (t0 + srow < p.n_tok) {
                    v1 = p.xd1.v[(t0 + srow) * nb + b0 + sblk];
                    #if KQFORMAT == 13
                    vs = p.xs.v[(t0 + srow) * nb + b0 + sblk];
                    #endif
                }
                xd1[sblk * T + srow] = v1;
                #if KQFORMAT == 13
                xs[sblk * T + srow] = vs;
                #endif
            }
        }
        barrier();
        for (uint b = 0u; b < 4u; b++) {
            float wrA = wd[b * R + rp];
            float wrB = wd[b * R + rp + 8u];
            int dA[NTT], dB[NTT];
            [[unroll]] for (uint ti = 0u; ti < NTT; ti++) { dA[ti] = 0; dB[ti] = 0; }
            for (uint k = 0u; k < 8u; k++) {
                uint off = b * WB + k;
                uint wA = ws[rp * STRIDE + off];
                uint wB = ws[(rp + 8u) * STRIDE + off];
                [[unroll]] for (uint ti = 0u; ti < NTT; ti++) {
                    uint tt = tp + 32u * ti;
                    uint v1 = xs1[tt * STRIDE + off];
                    dA[ti] += dotPacked4x8EXT(int(wA), int(v1));
                    dB[ti] += dotPacked4x8EXT(int(wB), int(v1));
                }
            }
            [[unroll]] for (uint ti = 0u; ti < NTT; ti++) {
                uint tt = tp + 32u * ti;
                float x1 = xd1[b * T + tt];
                cA[ti] += wrA * float(dA[ti]) * x1;
                cB[ti] += wrB * float(dB[ti]) * x1;
                #if KQFORMAT == 13
                float xo = xs[b * T + tt];
                cA[ti] += wo[b * R + rp] * xo;
                cB[ti] += wo[b * R + rp + 8u] * xo;
                #endif
            }
        }
        barrier();
    }
    uint rowA = r0 + rp;
    uint rowB = r0 + rp + 8u;
    [[unroll]] for (uint ti = 0u; ti < NTT; ti++) {
        uint tok = t0 + tp + 32u * ti;
        if (tok < p.n_tok) {
            if (rowA < p.rows) p.y.v[tok * p.y_stride + rowA] = cA[ti];
            if (rowB < p.rows) p.y.v[tok * p.y_stride + rowB] = cB[ti];
        }
    }
}
