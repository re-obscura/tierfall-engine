#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require

// Fast q8-activation GEMV for native Q5_K (13) and IQ4_XS (23) weights.
// One lane owns one 32-weight sub-block of a row (nb <= LPR, LPR 64/128/256)
// and keeps its activation quants for all tokens in registers across rows.
// Weight blocks are read with 16-byte (Q5_K) / 8-byte (IQ4_XS) vector loads
// and expanded in registers to 8 DP4A words.
layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U8 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U2 { uvec2 v[]; };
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
#ifndef NTOK
#define NTOK 8u
#endif

const uint NT = NTOK;
const uint CL = 32u;
const uint CPR = LPR / CL;
const uint RPS = 256u / LPR;
const uint Bsz = KQFORMAT == 13u ? 176u : 136u;

shared float red[(256u / CL) * NT];
shared int klut[16];
const int KV[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

float fh_bits(uint h) {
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
    bool ok = lane < nb;
    if (tid < 16u) klut[tid] = KV[int(tid)];
    barrier();
    uint row_bytes = (p.cols / 256u) * Bsz;
    uint steps = (p.rows + RPS - 1u) / RPS;

    uvec4 xw0[NT];
    uvec4 xw1[NT];
    float xsc[NT];
    float xsum[NT];
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        bool tk = ok;
        uint qb = t * (p.cols / 16u) + lane * 2u;
        xw0[t] = tk ? p.xq.v[qb] : uvec4(0u);
        xw1[t] = tk ? p.xq.v[qb + 1u] : uvec4(0u);
        xsc[t] = tk ? p.xd.v[t * nb + lane] : 0.0;
        xsum[t] = (KQFORMAT == 13u && tk) ? p.xs.v[t * nb + lane] : 0.0;
    }
    U4 w4 = U4(p.w);
    U2 w2 = U2(p.w);
    uint blk = lane >> 3u;
    uint bi = lane & 7u;
    uint j = bi >> 1u;
    bool odd = (bi & 1u) != 0u;
    uint bp = 2u * j + (bi & 1u);
    uint b4 = bi & 3u;
    uint l4 = bi < 4u ? 1u : 0u;
    uint lane_sel = (bi >> 1u) & 3u;
    uint lane_shift = 4u * (bi & 1u);
    uint hi_shift = 2u * bi;
    for (uint st = gl_WorkGroupID.x; st < steps; st += gl_NumWorkGroups.x) {
        uint orow = st * RPS + rj;
        uint row = p.first_row + orow;
        float acc[NT];
        [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = 0.0;
        if (orow < p.rows && ok) {
            float scale, neg_ml = 0.0;
            uvec4 w0, w1;
            #if KQFORMAT == 13
            uint b0 = (row * row_bytes + blk * Bsz) >> 4u;
            uvec4 hd = w4.v[b0];
            uint s4 = (hd.y >> (8u * b4)) & 63u;
            uint m4 = (hd.z >> (8u * b4)) & 63u;
            uint lo = (hd.w >> (8u * b4)) & 255u;
            uint prev = (hd.y >> (8u * b4)) & 255u;
            uint hi = (hd.z >> (8u * b4)) & 255u;
            uint s8 = (lo & 15u) | ((prev >> 6u) << 4u);
            uint m8 = (lo >> 4u) | ((hi >> 6u) << 4u);
            uint s = l4 != 0u ? s4 : s8;
            uint m = l4 != 0u ? m4 : m8;
            scale = fh_bits(hd.x & 0xFFFFu) * float(s);
            neg_ml = -(fh_bits(hd.x >> 16u) * float(m));
            uint qb = b0 + 3u + 2u * j;
            uvec4 qa = w4.v[qb];
            uvec4 qc = w4.v[qb + 1u];
            uvec4 ha = w4.v[b0 + 1u];
            uvec4 hc = w4.v[b0 + 2u];
            w0 = uvec4(uexp(qa.x, ha.x, odd, bp), uexp(qa.y, ha.y, odd, bp), uexp(qa.z, ha.z, odd, bp), uexp(qa.w, ha.w, odd, bp));
            w1 = uvec4(uexp(qc.x, hc.x, odd, bp), uexp(qc.y, hc.y, odd, bp), uexp(qc.z, hc.z, odd, bp), uexp(qc.w, hc.w, odd, bp));
            #else
            uint b0 = (row * row_bytes + blk * Bsz) >> 3u;
            uvec2 h0 = w2.v[b0];
            uint sel = (h0.y >> (8u * lane_sel)) & 255u;
            uint low4 = (sel >> lane_shift) & 15u;
            uint ls = low4 | (((h0.x >> (16u + hi_shift)) & 3u) << 4u);
            scale = fh_bits(h0.x & 0xFFFFu) * float(int(ls) - 32);
            uint qb = b0 + 1u + 2u * bi;
            uvec2 p0 = w2.v[qb];
            uvec2 p1 = w2.v[qb + 1u];
            uint a = p0.x, b = p0.y, c = p1.x, d = p1.y;
            w0 = uvec4(code4(a & 0x0F0F0F0Fu), code4(b & 0x0F0F0F0Fu), code4(c & 0x0F0F0F0Fu), code4(d & 0x0F0F0F0Fu));
            w1 = uvec4(code4((a >> 4u) & 0x0F0F0F0Fu), code4((b >> 4u) & 0x0F0F0F0Fu), code4((c >> 4u) & 0x0F0F0F0Fu), code4((d >> 4u) & 0x0F0F0F0Fu));
            #endif
            [[unroll]] for (uint t = 0u; t < NT; t++) {
                float v = (xsc[t] * scale) * float(dot8(w0, w1, xw0[t], xw1[t]));
                #if KQFORMAT == 13
                v += neg_ml * xsum[t];
                #endif
                acc[t] = v;
            }
        }
        [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = subgroupClusteredAdd(acc[t], CL);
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
            if (outrow < p.rows) {
                uint idx = t * p.y_stride + outrow;
                p.y.v[idx] = (p.accumulate != 0u ? p.y.v[idx] : 0.0) + p.alpha * sum;
            }
        }
    }
}
