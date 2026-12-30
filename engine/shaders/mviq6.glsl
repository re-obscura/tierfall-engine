#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };

layout(push_constant) uniform P {
    U32 w;
    F32 sc;
    U32 xq;
    F32 xd;
    F32 y;
    uint cols;
    uint rows;
    uint n_tok;
    uint y_stride;
} p;

#ifndef NT_TOK
#define NT_TOK 8u
#endif
#ifndef LPR
#define LPR 64u
#endif

const uint NT = NT_TOK;
const uint RPS = 256u / LPR;
const uint CL = LPR < 32u ? LPR : 32u;
const uint CPR = LPR / CL;

shared float red[(256u / CL) * NT];

uint load_w(uint base, uint i, uint sh) {
    uint a = p.w.v[base + i];
    return sh == 0u ? a : (a >> sh) | (p.w.v[base + i + 1u] << (32u - sh));
}

float signed_byte(uint b) {
    return float(int(b) - (b >= 128u ? 256 : 0));
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid % LPR;
    uint rj = tid / LPR;
    uint nb = p.cols / 32u;
    uint nt = min(p.n_tok, NT);
    uvec4 xw0[NT];
    uvec4 xw1[NT];
    float xs[NT];
    U4 xq4 = U4(p.xq);
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        bool ok = t < nt;
        uint qb = (t * (p.cols / 4u) + lane * 8u) >> 2u;
        xw0[t] = ok ? xq4.v[qb] : uvec4(0u);
        xw1[t] = ok ? xq4.v[qb + 1u] : uvec4(0u);
        xs[t] = ok ? p.xd.v[t * nb + lane] : 0.0;
    }
    uint c0 = lane * 32u;
    uint sbase = (c0 / 256u) * 210u;
    uint co = c0 % 256u;
    uint hf = co >> 7u;
    uint oo = co - hf * 128u;
    uint g = oo >> 5u;
    uint nib = (g & 2u) != 0u ? 4u : 0u;
    uint qhs = 2u * g;
    uint row_bytes = p.cols / 256u * 210u;
    uint steps = (p.rows + RPS - 1u) / RPS;
    for (uint st = gl_WorkGroupID.x; st < steps; st += gl_NumWorkGroups.x) {
        uint row = st * RPS + rj;
        float acc[NT];
        if (row < p.rows) {
            uint wbase = row * row_bytes + sbase;
            uint dbyte = wbase + 208u;
            uint dw = dbyte >> 2u;
            uint dsh = (dbyte & 3u) * 8u;
            uint dh = (p.w.v[dw] >> dsh) & 0xFFFFu;
            if (dsh > 16u) dh |= p.w.v[dw + 1u] << (32u - dsh);
            float dr = unpackHalf2x16(dh).x;
            uint scb = wbase + 192u + (co >> 4u);
            uint scw = p.w.v[scb >> 2u] >> ((scb & 3u) * 8u);
            float sr0 = signed_byte(scw & 255u);
            float sr1 = signed_byte((scw >> 8u) & 255u);
            uint qlb = wbase + hf * 64u + (g & 1u) * 32u + (oo & 31u);
            uint qhb = wbase + 128u + hf * 32u + (oo & 31u);
            uint shlr = (qlb & 3u) * 8u;
            uint shhr = (qhb & 3u) * 8u;
            uint qlr = qlb >> 2u;
            uint qhr = qhb >> 2u;
            uint wq[8];
            [[unroll]] for (uint k = 0u; k < 8u; k++) {
                uint qlw = load_w(qlr, k, shlr);
                uint qhw = load_w(qhr, k, shhr);
                uint q0 = ((((qlw >> (nib + 0u)) & 15u) | (((qhw >> (qhs + 0u)) & 3u) << 4u)) - 32u) & 255u;
                uint q1 = ((((qlw >> (nib + 8u)) & 15u) | (((qhw >> (qhs + 8u)) & 3u) << 4u)) - 32u) & 255u;
                uint q2 = ((((qlw >> (nib + 16u)) & 15u) | (((qhw >> (qhs + 16u)) & 3u) << 4u)) - 32u) & 255u;
                uint q3 = ((((qlw >> (nib + 24u)) & 15u) | (((qhw >> (qhs + 24u)) & 3u) << 4u)) - 32u) & 255u;
                wq[k] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            }
            [[unroll]] for (uint t = 0u; t < NT; t++) {
                int d0 = dotPacked4x8EXT(int(wq[0]), int(xw0[t].x)) + dotPacked4x8EXT(int(wq[1]), int(xw0[t].y))
                       + dotPacked4x8EXT(int(wq[2]), int(xw0[t].z)) + dotPacked4x8EXT(int(wq[3]), int(xw0[t].w));
                int d1 = dotPacked4x8EXT(int(wq[4]), int(xw1[t].x)) + dotPacked4x8EXT(int(wq[5]), int(xw1[t].y))
                       + dotPacked4x8EXT(int(wq[6]), int(xw1[t].z)) + dotPacked4x8EXT(int(wq[7]), int(xw1[t].w));
                acc[t] = (float(d0) * sr0 + float(d1) * sr1) * dr * xs[t];
            }
        } else {
            [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = 0.0;
        }
        [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = subgroupClusteredAdd(acc[t], CL);
        if (CPR == 1u) {
            if (lane == 0u && row < p.rows) {
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    if (t < nt) p.y.v[t * p.y_stride + row] = acc[t];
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
                uint orow = st * RPS + r2;
                float sum = 0.0;
                for (uint c = 0u; c < CPR; c++) sum += red[(r2 * CPR + c) * NT + t];
                if (orow < p.rows && t < nt) p.y.v[t * p.y_stride + orow] = sum;
            }
        }
    }
}
