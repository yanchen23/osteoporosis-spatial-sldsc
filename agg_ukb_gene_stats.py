#!/usr/bin/env python3
"""把 UKB osteoporosis GWAS (GCST90077779, GRCh38) 聚合为 gene-level -log10(p)。
用 FinnGen 同源 gene_position.tsv 做 nearest-gene ±50kb 映射, 与 gene_stats.tsv 同格式。
输出: gene_stats_ukb.tsv
"""
import os, gzip, bisect
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GWAS = os.path.join(HERE, "ukb_GCST90077779.tsv.gz")
POS = os.path.join(HERE, "gene_position.tsv")
OUT = os.path.join(HERE, "gene_stats_ukb.tsv")
WINDOW = 50000

# 位置索引: chrom -> (sorted positions, gene names)
by_chr = defaultdict(list)
with open(POS, encoding="utf-8") as f:
    next(f)
    for line in f:
        g, c, p = line.rstrip("\n").split("\t")
        by_chr[str(c)].append((int(p), g))
for c in by_chr:
    by_chr[c].sort()

def nearest(pos, chrom):
    arr = by_chr.get(str(chrom))
    if not arr:
        return None
    ps = [x[0] for x in arr]
    i = bisect.bisect_left(ps, pos)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(arr) and abs(arr[j][0] - pos) <= WINDOW:
            if best is None or abs(arr[j][0] - pos) < abs(best[0] - pos):
                best = arr[j]
    return best[1] if best else None

best = {}
nsnp = defaultdict(int)
nread = 0
with gzip.open(GWAS, "rt", encoding="utf-8") as f:
    hdr = f.readline().rstrip("\n").split("\t")
    ic, ip, ipval = hdr.index("chromosome"), hdr.index("base_pair_location"), hdr.index("p_value")
    for line in f:
        v = line.rstrip("\n").split("\t")
        if len(v) <= max(ic, ip, ipval):
            continue
        nread += 1
        try:
            chrom, pos, pv = v[ic], int(v[ip]), float(v[ipval])
        except ValueError:
            continue
        if not (0 <= pv <= 1):
            continue
        g = nearest(pos, chrom)
        if not g:
            continue
        neg = -np.log10(max(pv, 1e-300))
        if g not in best or neg > best[g]:
            best[g] = neg
        nsnp[g] += 1

print("SNPs read:", nread, "genes mapped:", len(best))
with open(OUT, "w", encoding="utf-8") as f:
    f.write("gene\tp_value\tneglog10p\tnsnp\n")
    for g in sorted(best):
        f.write("%s\t%.6g\t%.6f\t%d\n" % (g, 10 ** (-best[g]), best[g], nsnp[g]))
print("wrote", OUT, len(best), "genes")
