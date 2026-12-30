#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require

// Fast q8-activation GEMV for native Q5_K (13) and IQ4_XS (23) weights.
// x is quantized per 32 by q8rows into xq (int8), xd (scale) and xs (sum of x).
// One 32-weight sub-block unpacks into 8 DP4A words with a single scale
// (and, for Q5_K, a per-block offset -dmin*m6 times sum(x)).
layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U8 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };

layout(push_constant) uniform P {
    U8 w;
    U4 xq;
    F32 xd;
    F32 xs;
    F32 y;
    uint cols;
    uint rows;
    uint n_tok;
    uint y_stride;
    uint first_row;
    uint accumulate;
    float alpha;
} p;

#ifndef LPR
#define LPR 256u
#endif
#ifndef KQFORMAT
#define KQFORMAT 13
#endif

const uint NT = 8u;
const uint CL = 32u;
const uint CPR = LPR / CL;
const uint RPS = 256u / LPR;
const uint Bsz = KQFORMAT == 13u ? 176u : 136u;

const int KV[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

shared float red[(256u / CL) * NT];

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
        uint lo = b8(raw, off + bi + 4u);
        uint hi = b8(raw, off + bi);
        uint prev = b8(raw, off + bi - 4u);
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
    uint base = off + 16u + 32u * j;
    uint v = 0u;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint l = 4u * k + i;
        uint qb = b8(raw, base + 32u + l);
        uint hb = b8(raw, base + l);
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
        uint qb = b8(raw, base + (l >> 1u));
        uint nib = (l & 1u) == 0u ? (qb & 15u) : (qb >> 4u);
        v |= uint(KV[int(nib)]) << (8u * i);
    }
    return v;
}

int dot8(uvec4 w0, uvec4 w1, uvec4 x0, uvec4 x1) {
    return dotPacked4x8EXT(int(w0.x), int(x0.x)) + dotPacked4x8EXT(int(w0.y), int(x0.y))
         + dotPacked4x8EXT(int(w0.z), int(x0.z)) + dotPacked4x8EXT(int(w0.w), int(x0.w))
         + dotPacked4x8EXT(int(w1.x), int(x1.x)) + dotPacked4x8EXT(int(w1.y), int(x1.y))
         + dotPacked4x8EXT(int(w1.z), int(x1.z)) + dotPacked4x8EXT(int(w1.w), int(x1.w));
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid % LPR;
    uint rj = tid / LPR;
    uint nb = p.cols / 32u;
    uint nt = min(p.n_tok, NT);
    uint bslices = (nb + LPR - 1u) / LPR;
    uint row_bytes = (p.cols / 256u) * Bsz;
    uint steps = (p.rows + RPS - 1u) / RPS;
    uvec4 xw0[NT];
    uvec4 xw1[NT];
    float xsc[NT];
    float xsum[NT];
    for (uint st = gl_WorkGroupID.x; st < steps; st += gl_NumWorkGroups.x) {
        uint orow = st * RPS + rj;
        uint row = p.first_row + orow;
        float acc[NT];
        [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = 0.0;
        for (uint sl = 0u; sl < bslices; sl++) {
            uint b = sl * LPR + lane;
            bool ok = b < nb;
            [[unroll]] for (uint t = 0u; t < NT; t++) {
                bool tk = t < nt && ok;
                uint qb = t * (p.cols / 16u) + b * 2u;
                xw0[t] = tk ? p.xq.v[qb] : uvec4(0u);
                xw1[t] = tk ? p.xq.v[qb + 1u] : uvec4(0u);
                xsc[t] = tk ? p.xd.v[t * nb + b] : 0.0;
                xsum[t] = (KQFORMAT == 13u && tk) ? p.xs.v[t * nb + b] : 0.0;
            }
            if (orow < p.rows && ok) {
                uint off = row * row_bytes + (b >> 3u) * Bsz;
                uint bi = b & 7u;
                float scale, neg_ml = 0.0;
                #if KQFORMAT == 13
                scale = kscale13(p.w, off, bi, neg_ml);
                #else
                scale = kscale23(p.w, off, bi);
                #endif
                uvec4 w0, w1;
                #if KQFORMAT == 13
                w0 = uvec4(wword13(p.w, off, bi, 0u), wword13(p.w, off, bi, 1u), wword13(p.w, off, bi, 2u), wword13(p.w, off, bi, 3u));
                w1 = uvec4(wword13(p.w, off, bi, 4u), wword13(p.w, off, bi, 5u), wword13(p.w, off, bi, 6u), wword13(p.w, off, bi, 7u));
                #else
                w0 = uvec4(wword23(p.w, off, bi, 0u), wword23(p.w, off, bi, 1u), wword23(p.w, off, bi, 2u), wword23(p.w, off, bi, 3u));
                w1 = uvec4(wword23(p.w, off, bi, 4u), wword23(p.w, off, bi, 5u), wword23(p.w, off, bi, 6u), wword23(p.w, off, bi, 7u));
                #endif
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    if (t < nt) {
                        float d = xsc[t] * scale;
                        float v = d * float(dot8(w0, w1, xw0[t], xw1[t]));
                        #if KQFORMAT == 13
                        v += xsc[t] * neg_ml * xsum[t];
                        #endif
                        acc[t] += v;
                    }
                }
            }
        }
        [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = subgroupClusteredAdd(acc[t], CL);
        if (CPR == 1u) {
            if (lane == 0u && orow < p.rows) {
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    if (t < nt) {
                        uint idx = t * p.y_stride + orow;
                        p.y.v[idx] = (p.accumulate != 0u ? p.y.v[idx] : 0.0) + p.alpha * acc[t];
                    }
                }
            }
        } else {
            barrier();
            if ((tid % CL) == 0u) {
                [[unroll]] for (uint t = 0u; t < NT; t++) red[(tid / CL) * NT + t] = acc[t];
            }
            barrier();
            if (tid < RPS * NT) {
                uint r2 = tid / NT;
                uint t = tid - r2 * NT;
                uint outrow = st * RPS + r2;
                float sum = 0.0;
                for (uint c = 0u; c < CPR; c++) sum += red[(r2 * CPR + c) * NT + t];
                if (outrow < p.rows && t < nt) {
                    uint idx = t * p.y_stride + outrow;
                    p.y.v[idx] = (p.accumulate != 0u ? p.y.v[idx] : 0.0) + p.alpha * sum;
                }
            }
        }
    }
}
