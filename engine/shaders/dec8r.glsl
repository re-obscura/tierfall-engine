// Register-friendly 8-weight decoder for the small-batch MoE kernels.
// Same math as dec8x() in tile.glsl, but with explicit constant indices so
// the SPIR-V optimizer can promote every temporary to registers.

#ifdef CB8
shared uint cb8[512];
#endif
#ifdef CBK
#ifdef IQ1
const uint CBK_G1 = G1S;
#else
const uint CBK_G1 = 0u;
#endif
const uint CBK_OFF = KIND_IS(4u) ? 0u : KIND_IS(5u) ? G2XS : KIND_IS(6u) ? G2S
                   : KIND_IS(7u) ? G3XXS : KIND_IS(8u) ? G3S : KIND_IS(17u) ? CBK_G1 : 0u;
const uint CBK_N = KIND_IS(4u) ? 512u : KIND_IS(5u) ? 1024u : KIND_IS(6u) ? 2048u
                 : KIND_IS(7u) ? 256u : KIND_IS(8u) ? 512u : KIND_IS(17u) ? 512u : 0u;
shared uint cbk[CBK_N];
void cbk_load(U32 grid) {
    for (uint ci = gl_LocalInvocationID.x; ci < CBK_N; ci += gl_WorkGroupSize.x) cbk[ci] = grid.v[CBK_OFF + ci];
}
#endif
#ifdef CBH
void cb8_header(U32 w, uint cols, uint row, uint k0, out float d, out uint h, out uint sc) {
    uint j = k0 >> 5;
    uint blk = row * ((cols >> 8) * 110u) + (j >> 3) * 110u;
    uint ib = j & 7u;
    d = unpackHalf2x16(rh(w, blk)).x;
    h = rb(w, blk + 66u + ib);
    sc = rb(w, blk + 106u + ib / 2u);
}

void dec8r_k8_h(U32 w, uint cols, uint row, uint k0, uint part, float d, uint h, uint sc, out float v[8]) {
    uint j = k0 >> 5;
    uint blk = row * ((cols >> 8) * 110u) + (j >> 3) * 110u;
    uint ib = j & 7u;
    uint l = part;
    uint lo = cb8[rb(w, blk + 2u + 8u * ib + 2u * l) | ((h << (8u - 2u * l)) & 256u)];
    uint hi = cb8[rb(w, blk + 3u + 8u * ib + 2u * l) | ((h << (7u - 2u * l)) & 256u)];
    uint s = rb(w, blk + 74u + 4u * ib + l);
    float db = d * float(1u + 2u * ((ib & 1u) == 0u ? (sc & 15u) : (sc >> 4u)));
    float g0 = db * float(lo & 0xFFu);
    float g1 = db * float((lo >> 8u) & 0xFFu);
    float g2 = db * float((lo >> 16u) & 0xFFu);
    float g3 = db * float(lo >> 24u);
    float g4 = db * float(hi & 0xFFu);
    float g5 = db * float((hi >> 8u) & 0xFFu);
    float g6 = db * float((hi >> 16u) & 0xFFu);
    float g7 = db * float(hi >> 24u);
    v[0] = (s & 1u) != 0u ? -g0 : g0;
    v[1] = (s & 2u) != 0u ? -g1 : g1;
    v[2] = (s & 4u) != 0u ? -g2 : g2;
    v[3] = (s & 8u) != 0u ? -g3 : g3;
    v[4] = (s & 16u) != 0u ? -g4 : g4;
    v[5] = (s & 32u) != 0u ? -g5 : g5;
    v[6] = (s & 64u) != 0u ? -g6 : g6;
    v[7] = (s & 128u) != 0u ? -g7 : g7;
}
#endif

void dec8r(U32 w, U32 grid, uint kind, uint cols, uint row, uint k0, uint part, out float v[8]) {
    if (KIND_IS(3u)) {
        uint j = k0 >> 5;
        uint sb = j >> 3;
        uint s = j & 7u;
        uint base = row * ((cols >> 8) * 36u) + sb * 36u;
        vec2 dm = unpackHalf2x16(w.v[base]);
        uint scv;
        uint mn;
        if (s < 4u) {
            scv = q4k_byte(w, base + 1u, s) & 63u;
            mn = q4k_byte(w, base + 1u, s + 4u) & 63u;
        } else {
            scv = (q4k_byte(w, base + 1u, s + 4u) & 0xFu) | ((q4k_byte(w, base + 1u, s - 4u) >> 6u) << 4u);
            mn = (q4k_byte(w, base + 1u, s + 4u) >> 4u) | ((q4k_byte(w, base + 1u, s) >> 6u) << 4u);
        }
        float d = dm.x * float(scv);
        float m = dm.y * float(mn);
        uint qb = base + 4u + 8u * (s >> 1) + part * 2u;
        uint shift = 4u * (s & 1u);
        uint a = w.v[qb] >> shift;
        uint b = w.v[qb + 1u] >> shift;
        v[0] = d * float(a & 0xFu) - m;
        v[1] = d * float((a >> 8u) & 0xFu) - m;
        v[2] = d * float((a >> 16u) & 0xFu) - m;
        v[3] = d * float((a >> 24u) & 0xFu) - m;
        v[4] = d * float(b & 0xFu) - m;
        v[5] = d * float((b >> 8u) & 0xFu) - m;
        v[6] = d * float((b >> 16u) & 0xFu) - m;
        v[7] = d * float((b >> 24u) & 0xFu) - m;
        return;
    }
    if (KIND_RANGE(10u, 12u)) {
        float sc;
        float mn;
        uint q0;
        uint q1;
        uint h0;
        uint h1;
        kq8(kind, w, row, cols, k0 >> 5, part, sc, mn, q0, q1, h0, h1);
        v[0] = sc * kq_unpack(kind, q0, 0u) - mn;
        v[1] = sc * kq_unpack(kind, q0, 1u) - mn;
        v[2] = sc * kq_unpack(kind, q0, 2u) - mn;
        v[3] = sc * kq_unpack(kind, q0, 3u) - mn;
        v[4] = sc * kq_unpack(kind, q1, 0u) - mn;
        v[5] = sc * kq_unpack(kind, q1, 1u) - mn;
        v[6] = sc * kq_unpack(kind, q1, 2u) - mn;
        v[7] = sc * kq_unpack(kind, q1, 3u) - mn;
        return;
    }
#if defined(IQ1)
    if (KIND_GE(10u) && KIND_NE(15u) && KIND_NE(17u)) {
#elif defined(DS)
    if (KIND_GE(10u) && KIND_NE(15u)) {
#else
    if (KIND_GE(10u)) {
#endif
        uint jj = k0 >> 5;
        uint kb = kq_blk(kind, row, cols, jj);
        uint j8 = jj & 7u;
        uint l0 = part * 8u;
        v[0] = kq_val(kind, w, kb, j8, l0 + 0u);
        v[1] = kq_val(kind, w, kb, j8, l0 + 1u);
        v[2] = kq_val(kind, w, kb, j8, l0 + 2u);
        v[3] = kq_val(kind, w, kb, j8, l0 + 3u);
        v[4] = kq_val(kind, w, kb, j8, l0 + 4u);
        v[5] = kq_val(kind, w, kb, j8, l0 + 5u);
        v[6] = kq_val(kind, w, kb, j8, l0 + 6u);
        v[7] = kq_val(kind, w, kb, j8, l0 + 7u);
        return;
    }
    uint j = k0 >> 5;
    uint bsz = iq_bsz(kind);
    uint blk = row * ((cols >> 8) * bsz) + (j >> 3) * bsz;
    uint ib = j & 7u;
    uint l = part;
    float d = unpackHalf2x16(rh(w, blk)).x;
#ifdef IQ1
    if (KIND_IS(17u)) {
        uint h = rb(w, blk + 32u + 2u * ib + (l >> 1)) >> (4u * (l & 1u));
#ifdef CBK
        uint gi = rb(w, blk + 4u * ib + l) | ((h & 7u) << 8);
        uint g = (cbk[gi >> 1u] >> (16u * (gi & 1u))) & 0xFFFFu;
#else
        uint g = g1s(grid, rb(w, blk + 4u * ib + l) | ((h & 7u) << 8));
#endif
        float dl = iq1m_d(w, blk) * float(2u * ((iq1m_sc(w, blk, ib) >> (3u * (l >> 1))) & 7u) + 1u);
        float sh = (h & 8u) != 0u ? -1.125 : -0.875;
        v[0] = dl * (float(g & 3u) + sh);
        v[1] = dl * (float((g >> 2u) & 3u) + sh);
        v[2] = dl * (float((g >> 4u) & 3u) + sh);
        v[3] = dl * (float((g >> 6u) & 3u) + sh);
        v[4] = dl * (float((g >> 8u) & 3u) + sh);
        v[5] = dl * (float((g >> 10u) & 3u) + sh);
        v[6] = dl * (float((g >> 12u) & 3u) + sh);
        v[7] = dl * (float((g >> 14u) & 3u) + sh);
        return;
    }
#endif
#if defined(DS) || defined(IQ1)
    if (KIND_IS(15u)) {
        uint h = rh(w, blk + 34u + 2u * ib);
        uint g = g1s(grid, rb(w, blk + 2u + 4u * ib + l) | (((h >> (3u * l)) & 7u) << 8));
        float dl = d * float(2u * ((h >> 12) & 7u) + 1u);
        float sh = (h & 0x8000u) != 0u ? -1.125 : -0.875;
        v[0] = dl * (float(g & 3u) + sh);
        v[1] = dl * (float((g >> 2u) & 3u) + sh);
        v[2] = dl * (float((g >> 4u) & 3u) + sh);
        v[3] = dl * (float((g >> 6u) & 3u) + sh);
        v[4] = dl * (float((g >> 8u) & 3u) + sh);
        v[5] = dl * (float((g >> 10u) & 3u) + sh);
        v[6] = dl * (float((g >> 12u) & 3u) + sh);
        v[7] = dl * (float((g >> 14u) & 3u) + sh);
        return;
    }
#endif
    if (KIND_IS(4u)) {
        uint q = blk + 2u + 8u * ib;
        uint ss = rw(w, q + 4u);
        uint gi = 2u * rb(w, q + l);
#ifdef CBK
        uint lo = cbk[gi];
        uint hi = cbk[gi + 1u];
#else
        uint lo = grid.v[gi];
        uint hi = grid.v[gi + 1u];
#endif
        uint s = ks((ss >> (7u * l)) & 127u);
        float db = d * (0.5 + float(ss >> 28)) * 0.25;
        float g0 = db * float(lo & 0xFFu);
        float g1 = db * float((lo >> 8u) & 0xFFu);
        float g2 = db * float((lo >> 16u) & 0xFFu);
        float g3 = db * float(lo >> 24u);
        float g4 = db * float(hi & 0xFFu);
        float g5 = db * float((hi >> 8u) & 0xFFu);
        float g6 = db * float((hi >> 16u) & 0xFFu);
        float g7 = db * float(hi >> 24u);
        v[0] = (s & 1u) != 0u ? -g0 : g0;
        v[1] = (s & 2u) != 0u ? -g1 : g1;
        v[2] = (s & 4u) != 0u ? -g2 : g2;
        v[3] = (s & 8u) != 0u ? -g3 : g3;
        v[4] = (s & 16u) != 0u ? -g4 : g4;
        v[5] = (s & 32u) != 0u ? -g5 : g5;
        v[6] = (s & 64u) != 0u ? -g6 : g6;
        v[7] = (s & 128u) != 0u ? -g7 : g7;
        return;
    }
    if (KIND_IS(5u)) {
        uint q = rh(w, blk + 2u + 2u * (4u * ib + l));
#ifdef CBK
        uint gi = 2u * (q & 511u);
#else
        uint gi = G2XS + 2u * (q & 511u);
#endif
#ifdef CBK
        uint lo = cbk[gi];
        uint hi = cbk[gi + 1u];
#else
        uint lo = grid.v[gi];
        uint hi = grid.v[gi + 1u];
#endif
        uint s = ks(q >> 9);
        uint sc = rb(w, blk + 66u + ib);
        float db = d * (0.5 + float(l < 2u ? (sc & 15u) : (sc >> 4u))) * 0.25;
        float g0 = db * float(lo & 0xFFu);
        float g1 = db * float((lo >> 8u) & 0xFFu);
        float g2 = db * float((lo >> 16u) & 0xFFu);
        float g3 = db * float(lo >> 24u);
        float g4 = db * float(hi & 0xFFu);
        float g5 = db * float((hi >> 8u) & 0xFFu);
        float g6 = db * float((hi >> 16u) & 0xFFu);
        float g7 = db * float(hi >> 24u);
        v[0] = (s & 1u) != 0u ? -g0 : g0;
        v[1] = (s & 2u) != 0u ? -g1 : g1;
        v[2] = (s & 4u) != 0u ? -g2 : g2;
        v[3] = (s & 8u) != 0u ? -g3 : g3;
        v[4] = (s & 16u) != 0u ? -g4 : g4;
        v[5] = (s & 32u) != 0u ? -g5 : g5;
        v[6] = (s & 64u) != 0u ? -g6 : g6;
        v[7] = (s & 128u) != 0u ? -g7 : g7;
        return;
    }
    if (KIND_IS(6u)) {
        uint h = rb(w, blk + 66u + ib);
#ifdef CBK
        uint gi = 2u * (rb(w, blk + 2u + 4u * ib + l) | ((h << (8u - 2u * l)) & 0x300u));
#else
        uint gi = G2S + 2u * (rb(w, blk + 2u + 4u * ib + l) | ((h << (8u - 2u * l)) & 0x300u));
#endif
#ifdef CBK
        uint lo = cbk[gi];
        uint hi = cbk[gi + 1u];
#else
        uint lo = grid.v[gi];
        uint hi = grid.v[gi + 1u];
#endif
        uint s = rb(w, blk + 34u + 4u * ib + l);
        uint sc = rb(w, blk + 74u + ib);
        float db = d * (0.5 + float(l < 2u ? (sc & 15u) : (sc >> 4u))) * 0.25;
        float g0 = db * float(lo & 0xFFu);
        float g1 = db * float((lo >> 8u) & 0xFFu);
        float g2 = db * float((lo >> 16u) & 0xFFu);
        float g3 = db * float(lo >> 24u);
        float g4 = db * float(hi & 0xFFu);
        float g5 = db * float((hi >> 8u) & 0xFFu);
        float g6 = db * float((hi >> 16u) & 0xFFu);
        float g7 = db * float(hi >> 24u);
        v[0] = (s & 1u) != 0u ? -g0 : g0;
        v[1] = (s & 2u) != 0u ? -g1 : g1;
        v[2] = (s & 4u) != 0u ? -g2 : g2;
        v[3] = (s & 8u) != 0u ? -g3 : g3;
        v[4] = (s & 16u) != 0u ? -g4 : g4;
        v[5] = (s & 32u) != 0u ? -g5 : g5;
        v[6] = (s & 64u) != 0u ? -g6 : g6;
        v[7] = (s & 128u) != 0u ? -g7 : g7;
        return;
    }
    if (KIND_IS(7u)) {
        uint aux = rw(w, blk + 66u + 4u * ib);
#ifdef CBK
        uint lo = cbk[rb(w, blk + 2u + 8u * ib + 2u * l)];
        uint hi = cbk[rb(w, blk + 3u + 8u * ib + 2u * l)];
#else
        uint lo = grid.v[G3XXS + rb(w, blk + 2u + 8u * ib + 2u * l)];
        uint hi = grid.v[G3XXS + rb(w, blk + 3u + 8u * ib + 2u * l)];
#endif
        uint s = ks((aux >> (7u * l)) & 127u);
        float db = d * (0.5 + float(aux >> 28)) * 0.5;
        float g0 = db * float(lo & 0xFFu);
        float g1 = db * float((lo >> 8u) & 0xFFu);
        float g2 = db * float((lo >> 16u) & 0xFFu);
        float g3 = db * float(lo >> 24u);
        float g4 = db * float(hi & 0xFFu);
        float g5 = db * float((hi >> 8u) & 0xFFu);
        float g6 = db * float((hi >> 16u) & 0xFFu);
        float g7 = db * float(hi >> 24u);
        v[0] = (s & 1u) != 0u ? -g0 : g0;
        v[1] = (s & 2u) != 0u ? -g1 : g1;
        v[2] = (s & 4u) != 0u ? -g2 : g2;
        v[3] = (s & 8u) != 0u ? -g3 : g3;
        v[4] = (s & 16u) != 0u ? -g4 : g4;
        v[5] = (s & 32u) != 0u ? -g5 : g5;
        v[6] = (s & 64u) != 0u ? -g6 : g6;
        v[7] = (s & 128u) != 0u ? -g7 : g7;
        return;
    }
    if (KIND_IS(8u)) {
        uint h = rb(w, blk + 66u + ib);
#ifdef CB8
        uint lo = cb8[rb(w, blk + 2u + 8u * ib + 2u * l) | ((h << (8u - 2u * l)) & 256u)];
        uint hi = cb8[rb(w, blk + 3u + 8u * ib + 2u * l) | ((h << (7u - 2u * l)) & 256u)];
#else
        uint lo = grid.v[G3S + (rb(w, blk + 2u + 8u * ib + 2u * l) | ((h << (8u - 2u * l)) & 256u))];
        uint hi = grid.v[G3S + (rb(w, blk + 3u + 8u * ib + 2u * l) | ((h << (7u - 2u * l)) & 256u))];
#endif
        uint s = rb(w, blk + 74u + 4u * ib + l);
        uint sc = rb(w, blk + 106u + ib / 2u);
        float db = d * float(1u + 2u * ((ib & 1u) == 0u ? (sc & 15u) : (sc >> 4u)));
        float g0 = db * float(lo & 0xFFu);
        float g1 = db * float((lo >> 8u) & 0xFFu);
        float g2 = db * float((lo >> 16u) & 0xFFu);
        float g3 = db * float(lo >> 24u);
        float g4 = db * float(hi & 0xFFu);
        float g5 = db * float((hi >> 8u) & 0xFFu);
        float g6 = db * float((hi >> 16u) & 0xFFu);
        float g7 = db * float(hi >> 24u);
        v[0] = (s & 1u) != 0u ? -g0 : g0;
        v[1] = (s & 2u) != 0u ? -g1 : g1;
        v[2] = (s & 4u) != 0u ? -g2 : g2;
        v[3] = (s & 8u) != 0u ? -g3 : g3;
        v[4] = (s & 16u) != 0u ? -g4 : g4;
        v[5] = (s & 32u) != 0u ? -g5 : g5;
        v[6] = (s & 64u) != 0u ? -g6 : g6;
        v[7] = (s & 128u) != 0u ? -g7 : g7;
        return;
    }
    // else: IQ4_XS (kind 9), also falls back here for any other 4-bit low kind
    uint shv = rh(w, blk + 2u);
    uint sl = rb(w, blk + 4u + ib / 2u);
    uint ls = ((sl >> (4u * (ib & 1u))) & 15u) | (((shv >> (2u * ib)) & 3u) << 4);
    float db = d * float(int(ls) - 32);
    uint qb = blk + 8u + 16u * ib + 8u * (l & 1u);
    uint shift = l < 2u ? 0u : 4u;
    uint a = rw(w, qb);
    uint b = rw(w, qb + 4u);
    uint n0 = (a >> shift) & 15u;
    uint n1 = (a >> (8u + shift)) & 15u;
    uint n2 = (a >> (16u + shift)) & 15u;
    uint n3 = (a >> (24u + shift)) & 15u;
    uint n4 = (b >> shift) & 15u;
    uint n5 = (b >> (8u + shift)) & 15u;
    uint n6 = (b >> (16u + shift)) & 15u;
    uint n7 = (b >> (24u + shift)) & 15u;
    v[0] = db * s8(grid.v[GKV + (n0 >> 2)], n0 & 3u);
    v[1] = db * s8(grid.v[GKV + (n1 >> 2)], n1 & 3u);
    v[2] = db * s8(grid.v[GKV + (n2 >> 2)], n2 & 3u);
    v[3] = db * s8(grid.v[GKV + (n3 >> 2)], n3 & 3u);
    v[4] = db * s8(grid.v[GKV + (n4 >> 2)], n4 & 3u);
    v[5] = db * s8(grid.v[GKV + (n5 >> 2)], n5 & 3u);
    v[6] = db * s8(grid.v[GKV + (n6 >> 2)], n6 & 3u);
    v[7] = db * s8(grid.v[GKV + (n7 >> 2)], n7 & 3u);
}

float cb9v(uint n, uint c0, uint c1, uint c2, uint c3) {
    uint w = n < 4u ? c0 : (n < 8u ? c1 : (n < 12u ? c2 : c3));
    return float(int(w << (24u - 8u * (n & 3u))) >> 24);
}

void dec9r(U32 w, uint cols, uint row, uint k0, uint part,
           uint c0, uint c1, uint c2, uint c3, out float v[8]) {
    uint j = k0 >> 5;
    uint bsz = 136u;
    uint blk = row * ((cols >> 8) * bsz) + (j >> 3) * bsz;
    uint ib = j & 7u;
    uint l = part;
    float d = unpackHalf2x16(rh(w, blk)).x;
    uint shv = rh(w, blk + 2u);
    uint sl = rb(w, blk + 4u + ib / 2u);
    uint ls = ((sl >> (4u * (ib & 1u))) & 15u) | (((shv >> (2u * ib)) & 3u) << 4);
    float db = d * float(int(ls) - 32);
    uint qb = blk + 8u + 16u * ib + 8u * (l & 1u);
    uint shift = l < 2u ? 0u : 4u;
    uint a = rw(w, qb);
    uint b = rw(w, qb + 4u);
    uint n0 = (a >> shift) & 15u;
    uint n1 = (a >> (8u + shift)) & 15u;
    uint n2 = (a >> (16u + shift)) & 15u;
    uint n3 = (a >> (24u + shift)) & 15u;
    uint n4 = (b >> shift) & 15u;
    uint n5 = (b >> (8u + shift)) & 15u;
    uint n6 = (b >> (16u + shift)) & 15u;
    uint n7 = (b >> (24u + shift)) & 15u;
    v[0] = db * cb9v(n0, c0, c1, c2, c3);
    v[1] = db * cb9v(n1, c0, c1, c2, c3);
    v[2] = db * cb9v(n2, c0, c1, c2, c3);
    v[3] = db * cb9v(n3, c0, c1, c2, c3);
    v[4] = db * cb9v(n4, c0, c1, c2, c3);
    v[5] = db * cb9v(n5, c0, c1, c2, c3);
    v[6] = db * cb9v(n6, c0, c1, c2, c3);
    v[7] = db * cb9v(n7, c0, c1, c2, c3);
}

void dec8rcb(U32 w, U32 grid, uint kind, uint cols, uint row, uint k0, uint part,
             uint c0, uint c1, uint c2, uint c3, out float v[8]) {
    if (KIND_IS(9u)) {
        dec9r(w, cols, row, k0, part, c0, c1, c2, c3, v);
        return;
    }
    dec8r(w, grid, kind, cols, row, k0, part, v);
}

void dec3_words(uint a, uint b, uint shift, float d, float m, out float v[8]) {
    a = a >> shift;
    b = b >> shift;
    v[0] = d * float(a & 15u) - m;
    v[1] = d * float((a >> 8u) & 15u) - m;
    v[2] = d * float((a >> 16u) & 15u) - m;
    v[3] = d * float((a >> 24u) & 15u) - m;
    v[4] = d * float(b & 15u) - m;
    v[5] = d * float((b >> 8u) & 15u) - m;
    v[6] = d * float((b >> 16u) & 15u) - m;
    v[7] = d * float((b >> 24u) & 15u) - m;
}

void dec3r_k(U32 w, uint cols, uint row, uint k0, uint part, out float v[8]) {
    uint j = k0 >> 5;
    uint sb = j >> 3;
    uint s = j & 7u;
    uint base = row * ((cols >> 8) * 36u) + sb * 36u;
    vec2 dm = unpackHalf2x16(w.v[base]);
    uint scv;
    uint mn;
    if (s < 4u) {
        scv = q4k_byte(w, base + 1u, s) & 63u;
        mn = q4k_byte(w, base + 1u, s + 4u) & 63u;
    } else {
        scv = (q4k_byte(w, base + 1u, s + 4u) & 0xFu) | ((q4k_byte(w, base + 1u, s - 4u) >> 6u) << 4u);
        mn = (q4k_byte(w, base + 1u, s + 4u) >> 4u) | ((q4k_byte(w, base + 1u, s) >> 6u) << 4u);
    }
    uint qb = base + 4u + 8u * (s >> 1) + part * 2u;
    uint shift = 4u * (s & 1u);
    dec3_words(w.v[qb] >> shift, w.v[qb + 1u] >> shift, 0u, dm.x * float(scv), dm.y * float(mn), v);
}
