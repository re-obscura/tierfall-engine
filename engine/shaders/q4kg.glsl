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
    F32 xs;
    F32 y;
    uint cols;
    uint rows;
    uint n_tok;
    uint y_stride;
} p;

#ifndef NT_TOK
#define NT_TOK 8u
#endif

const uint NT = NT_TOK;
const uint RPS = 256u / LPR;
const uint CL = LPR < 32u ? LPR : 32u;
const uint CPR = LPR / CL;

shared float red[(256u / CL) * NT];

uint scb(uvec4 h, uint b) {
    uint wv = b < 4u ? h.y : (b < 8u ? h.z : h.w);
    return (wv >> (8u * (b & 3u))) & 0xFFu;
}

void load_x(uint t, uint b, uint nb, out uvec4 a0, out uvec4 a1, out float dd, out float ss) {
    uint qb = ((t * nb + b) * 8u) >> 2u;
    a0 = U4(p.xq).v[qb];
    a1 = U4(p.xq).v[qb + 1u];
    dd = p.xd.v[t * nb + b];
    ss = p.xs.v[t * nb + b];
}

int idp4(uint q, uint x) {
    return dotPacked4x8EXT(int(q), int(x));
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid % LPR;
    uint rj = tid / LPR;
    uint nb = p.cols / 32u;
    uint nloop = (nb + LPR - 1u) / LPR;
    uint nt = min(p.n_tok, NT);
    bool hoisted = nloop == 1u;
    uvec4 xw0[NT];
    uvec4 xw1[NT];
    float xd[NT];
    float xs[NT];
    if (hoisted) {
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            if (t < nt) load_x(t, lane, nb, xw0[t], xw1[t], xd[t], xs[t]);
            else { xw0[t] = uvec4(0u); xw1[t] = uvec4(0u); xd[t] = 0.0; xs[t] = 0.0; }
        }
    }
    U4 w4 = U4(p.w);
    uint steps = (p.rows + RPS - 1u) / RPS;
    for (uint st = gl_WorkGroupID.x; st < steps; st += gl_NumWorkGroups.x) {
        uint row = st * RPS + rj;
        float acc[NT];
        [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = 0.0;
        if (row < p.rows) {
            uint row_base = row * ((p.cols >> 8u) * 36u);
            for (uint k = 0u; k < nloop; k++) {
                uint b = lane + k * LPR;
                if (b >= nb) break;
                if (!hoisted || k > 0u) {
                    [[unroll]] for (uint t = 0u; t < NT; t++) {
                        if (t < nt) load_x(t, b, nb, xw0[t], xw1[t], xd[t], xs[t]);
                        else { xw0[t] = uvec4(0u); xw1[t] = uvec4(0u); xd[t] = 0.0; xs[t] = 0.0; }
                    }
                }
                uint sup = b >> 3u;
                uint s = b & 7u;
                uint base = row_base + sup * 36u;
                uvec4 h = w4.v[base >> 2u];
                vec2 dm = unpackHalf2x16(h.x);
                uint scv;
                uint mnv;
                if (s < 4u) {
                    scv = scb(h, s) & 63u;
                    mnv = scb(h, s + 4u) & 63u;
                } else {
                    scv = (scb(h, s + 4u) & 0xFu) | ((scb(h, s - 4u) >> 6u) << 4u);
                    mnv = (scb(h, s + 4u) >> 4u) | ((scb(h, s) >> 6u) << 4u);
                }
                float dsc = dm.x * float(scv);
                float dmn = dm.y * float(mnv);
                uint qi = (base + 4u + 8u * (s >> 1u)) >> 2u;
                uvec4 q0 = w4.v[qi];
                uvec4 q1 = w4.v[qi + 1u];
                uint sh = (s & 1u) * 4u;
                uint w0 = (q0.x >> sh) & 0x0F0F0F0Fu;
                uint w1 = (q0.y >> sh) & 0x0F0F0F0Fu;
                uint w2 = (q0.z >> sh) & 0x0F0F0F0Fu;
                uint w3 = (q0.w >> sh) & 0x0F0F0F0Fu;
                uint w4a = (q1.x >> sh) & 0x0F0F0F0Fu;
                uint w5 = (q1.y >> sh) & 0x0F0F0F0Fu;
                uint w6 = (q1.z >> sh) & 0x0F0F0F0Fu;
                uint w7 = (q1.w >> sh) & 0x0F0F0F0Fu;
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    int d = idp4(w0, xw0[t].x) + idp4(w1, xw0[t].y) + idp4(w2, xw0[t].z) + idp4(w3, xw0[t].w)
                          + idp4(w4a, xw1[t].x) + idp4(w5, xw1[t].y) + idp4(w6, xw1[t].z) + idp4(w7, xw1[t].w);
                    acc[t] += (dsc * xd[t]) * float(d) - dmn * xs[t];
                }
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
