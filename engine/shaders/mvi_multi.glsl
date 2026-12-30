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

const uint NT = NT_TOK;
const uint RPS = 256u / LPR;
const uint CL = LPR < 32u ? LPR : 32u;
const uint CPR = LPR / CL;

shared float red[(256u / CL) * NT];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid % LPR;
    uint rj = tid / LPR;
    uint nb = p.cols / 32u;
    uint nt = min(p.n_tok, NT);
    U4 xq4 = U4(p.xq);
    U4 w4 = U4(p.w);
    uint steps = (p.rows + RPS - 1u) / RPS;
    for (uint st = gl_WorkGroupID.x; st < steps; st += gl_NumWorkGroups.x) {
        uint row = st * RPS + rj;
        float acc[NT];
        [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = 0.0;
        if (row < p.rows) {
            [[unroll]] for (uint b = 0u; b < BLK; b++) {
                uint lb = b * LPR + lane;
                uvec4 xw0[NT];
                uvec4 xw1[NT];
                float xs[NT];
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    bool ok = t < nt;
                    uint qb = (t * (p.cols / 4u) + lb * 8u) >> 2u;
                    xw0[t] = ok ? xq4.v[qb] : uvec4(0u);
                    xw1[t] = ok ? xq4.v[qb + 1u] : uvec4(0u);
                    xs[t] = ok ? p.xd.v[t * nb + lb] : 0.0;
                }
                uint wi = (row * p.cols + lb * 32u) >> 4;
                uvec4 a = w4.v[wi];
                uvec4 b4 = w4.v[wi + 1u];
                float s = p.sc.v[row * nb + lb];
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    int d = dotPacked4x8EXT(int(a.x), int(xw0[t].x)) + dotPacked4x8EXT(int(a.y), int(xw0[t].y)) + dotPacked4x8EXT(int(a.z), int(xw0[t].z)) + dotPacked4x8EXT(int(a.w), int(xw0[t].w))
                          + dotPacked4x8EXT(int(b4.x), int(xw1[t].x)) + dotPacked4x8EXT(int(b4.y), int(xw1[t].y)) + dotPacked4x8EXT(int(b4.z), int(xw1[t].z)) + dotPacked4x8EXT(int(b4.w), int(xw1[t].w));
                    acc[t] += float(d) * s * xs[t];
                }
            }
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
