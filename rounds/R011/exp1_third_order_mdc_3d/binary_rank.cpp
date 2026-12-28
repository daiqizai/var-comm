// Exact RREF over GF(2), reducing eight columns per pass. Input rows have
// ceil(nbits/64) little-endian words, zero padded. Rows are overwritten.
#include <algorithm>
#include <cstdint>
#include <vector>
using Word = std::uint64_t;

extern "C" int reduce_rows(Word *data, int nrows, int nbits, int *units) {
    const int w = (nbits+63)/64;
    std::vector<Word*> rows(nrows);
    for (int i=0; i<nrows; ++i) rows[i] = data+i*w;
    std::vector<Word> table(256*w);
    int rank = 0;
    for (int col=0; col<nbits && rank<nrows; col+=8) {
        const int start=col/64, shift=col%64;
        auto key = [&](const Word *p) { return (p[start] >> shift) & 255u; };
        auto add = [&](Word *p, const Word *q) {
            for (int j=start; j<w; ++j) p[j] ^= q[j];
        };
        int old=rank;
        Word *piv[8]={};
        for (int i=rank; i<nrows && rank-old<8; ++i) {
            Word *p=rows[i];
            for (int k=0; k<8; ++k)
                if (piv[k] && (key(p) & (1u<<k))) add(p, piv[k]);
            if (!key(p)) continue;
            int k=__builtin_ctz(key(p));
            for (auto q:piv) if (q && (key(q) & (1u<<k))) add(q,p);
            piv[k]=p;
            std::swap(rows[i], rows[rank++]);
        }
        if (old==rank) continue;
        // Each lookup cancels just the pivot columns in this byte. A
        // nonpivot column may remain, including in earlier pivot rows.
        for (int mask=1; mask<256; ++mask) {
            int k=__builtin_ctz(mask);
            Word *dst=table.data()+mask*w, *src=table.data()+(mask&(mask-1))*w;
            for (int j=start; j<w; ++j) dst[j]=src[j]^(piv[k]?piv[k][j]:0);
        }
        for (int i=0; i<nrows; ++i) if (i<old || i>=rank) {
            auto code=key(rows[i]);
            if (code) add(rows[i], table.data()+code*w);
        }
    }
    *units=0;
    for (int i=0; i<rank; ++i) {
        int weight=0;
        for (int j=0; j<w; ++j) weight+=__builtin_popcountll(rows[i][j]);
        *units += weight==1;
    }
    return rank;
}
