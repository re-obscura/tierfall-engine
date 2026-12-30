// Shared IQ3_S INT8 DP4A helpers (requires GL_EXT_integer_dot_product and tile.glsl).
shared uint cb8[512];

int iq3s_sign4(uint g, uint s4) {
    uint add1 = (s4 & 1u) | ((s4 & 2u) << 7u) | ((s4 & 4u) << 14u) | ((s4 & 8u) << 21u);
    return int((g ^ (add1 * 255u)) + add1);
}

void iq3s_load_sub(U32 w, uint cols, uint row, uint j,
                   out float db, out uint h, out uint q01, out uint q23, out uint sw) {
    uint blk = row * ((cols >> 8) * 110u) + (j >> 3) * 110u;
    uint ib = j & 7u;
    float d = unpackHalf2x16(rh(w, blk)).x;
    uint sc = rb(w, blk + 106u + (ib >> 1));
    db = d * float(1u + 2u * ((ib & 1u) == 0u ? (sc & 15u) : (sc >> 4u)));
    h = rb(w, blk + 66u + ib);
    q01 = rw(w, blk + 2u + 8u * ib);
    q23 = rw(w, blk + 6u + 8u * ib);
    sw = rw(w, blk + 74u + 4u * ib);
}

void iq3s_part_q(uint l, uint h, uint q01, uint q23, uint sw, out int sq0, out int sq1) {
    uint qw = l < 2u ? q01 : q23;
    uint qsh = (l & 1u) * 16u;
    uint lo = cb8[((qw >> qsh) & 0xFFu) | ((h << (8u - 2u * l)) & 256u)];
    uint hi = cb8[((qw >> (qsh + 8u)) & 0xFFu) | ((h << (7u - 2u * l)) & 256u)];
    uint s = (sw >> (8u * l)) & 0xFFu;
    sq0 = iq3s_sign4(lo, s & 0xFu);
    sq1 = iq3s_sign4(hi, s >> 4u);
}
