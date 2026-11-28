#!/usr/bin/env python3
"""标准 S-LDSC enrichment (Finucane 2015): E[chi2]=1+beta_base*L2+beta_c*L_c.
enrichment_c = beta_c/beta_base = (h2_c/M_c)/(h2_total/M).
用官方 HapMap3 L2 + 自算 CoreDE annot LD score (修正 bed 解码: 0->0,2->1,3->2).
22 染色体 jackknife 估富集比 SE.
"""
import os, glob, gzip, json, re
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
PLINK = os.path.join(HERE, "plink_1000g", "1000G_EUR_Phase3_plink")
WEIGHTS = os.path.join(HERE, "ldscores_1000g", "1000G_Phase3_weights_hm3_no_MHC")
N = 483725
BLOCK = 500

def log(*a): print(*a, flush=True)

# 1. official L2 + SNP order per chr
L2_by_chr, snp_by_chr, bp_by_chr = {}, {}, {}
for fn in sorted(glob.glob(os.path.join(WEIGHTS, "*.gz"))):
    m = re.search(r'\.(\d+)\.l2\.ldscore', os.path.basename(fn))
    chrn = int(m.group(1))
    snps, L2, bps = [], [], []
    with gzip.open(fn, "rt") as f:
        next(f)
        for line in f:
            v = line.rstrip("\n").split("\t")
            snps.append(v[1]); L2.append(float(v[3])); bps.append(int(v[2]))
    L2_by_chr[chrn] = np.array(L2, dtype=np.float64)
    snp_by_chr[chrn] = snps
    bp_by_chr[chrn] = np.array(bps, dtype=np.int64)

# 2. GWAS Z
gwas = {}
with gzip.open(os.path.join(HERE, "finngen_R12_M13_OSTEOPOROSIS.ldsc.sumstats.gz"), "rt") as f:
    hdr = next(f).rstrip("\n").split("\t"); i_s, i_z = hdr.index("SNP"), hdr.index("Z")
    for line in f:
        v = line.rstrip("\n").split("\t")
        if len(v) > max(i_s, i_z):
            try: gwas[v[i_s]] = float(v[i_z])
            except ValueError: pass
log("GWAS SNPs", len(gwas))

# 3. CoreDE annot: nearest gene by position
core = json.load(open(os.path.join(HERE, "core_de_genesets.json"), encoding="utf-8"))
core_union = set().union(*[set(v) for v in core.values()])
by_chr = {}
with open(os.path.join(HERE, "gene_position.tsv"), encoding="utf-8") as f:
    next(f)
    for line in f:
        v = line.rstrip("\n").split("\t")
        if len(v) < 3: continue
        try: c, p = int(v[1]), int(v[2])
        except ValueError: continue
        by_chr.setdefault(c, []).append((p, v[0]))
for c in by_chr:
    by_chr[c].sort()
    by_chr[c] = (np.array([x[0] for x in by_chr[c]]), [x[1] for x in by_chr[c]])

def is_core(snp, bp, chrn):
    if chrn not in by_chr: return False
    pos, names = by_chr[chrn]
    i = int(np.searchsorted(pos, bp))
    cands = []
    if i > 0: cands.append((abs(bp - pos[i-1]), names[i-1]))
    if i < len(pos): cands.append((abs(bp - pos[i]), names[i]))
    return bool(cands) and min(cands)[1] in core_union

# 4. per-chr: load bed rows for HapMap3 SNPs, compute annot L_core
def read_dose(bedfile, n_indiv, keep_idx):
    n_per = (n_indiv + 3) // 4
    with open(bedfile, "rb") as f:
        assert f.read(3) == b"\x6c\x1b\x01"
        raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(-1, n_per)
    sub = raw[keep_idx]
    shift = (2 * np.arange(4, dtype=np.uint8)).reshape(1, 1, 4)
    codes = ((sub[:, :, None] >> shift) & 3).reshape(len(keep_idx), -1)[:, :n_indiv]
    return np.where(codes == 3, 2.0, np.where(codes == 2, 1.0,
           np.where(codes == 0, 0.0, np.nan))).astype(np.float32)

def standardize(g):
    mu = np.nanmean(g, axis=1)
    g = np.where(np.isnan(g), mu[:, None], g)
    g -= mu[:, None]
    sd = np.sqrt((g*g).mean(axis=1)) + 1e-6
    return (g/sd[:, None]).astype(np.float32)

def annot_L(g, mask):
    """L(j,core) = sum_{k core} r^2_jk (full chr)."""
    n = g.shape[1]
    gc = g[mask]
    L = np.zeros(g.shape[0], dtype=np.float64)
    if len(gc) == 0: return L
    for s in range(0, g.shape[0], BLOCK):
        e = min(s+BLOCK, g.shape[0])
        r = (g[s:e] @ gc.T) / n
        L[s:e] = (r*r).sum(axis=1)
    return L

chr_data = []
for chrn in sorted(L2_by_chr):
    bed = os.path.join(PLINK, "1000G.EUR.QC.%d.bed" % chrn)
    bim = bed[:-4] + ".bim"; fam = bed[:-4] + ".fam"
    if not os.path.exists(bed): continue
    with open(fam) as f: n_indiv = sum(1 for _ in f)
    rowmap = {}
    with open(bim) as f:
        for i, line in enumerate(f):
            rowmap[line.split("\t")[1]] = i
    keep = [i for i, s in enumerate(snp_by_chr[chrn]) if s in gwas and s in rowmap]
    rows = [rowmap[snp_by_chr[chrn][i]] for i in keep]
    dose = read_dose(bed, n_indiv, np.array(rows))
    g = standardize(dose)
    mask = np.array([is_core(snp_by_chr[chrn][i], bp_by_chr[chrn][i], chrn) for i in keep])
    # need bp: recompute from snp_pos
    if mask.sum() == 0:
        log("chr%d no core annot, skip" % chrn); continue
    Lc = annot_L(g, mask)
    L2 = L2_by_chr[chrn][keep]
    z = np.array([gwas[snp_by_chr[chrn][i]] for i in keep])
    chr_data.append((chrn, L2, Lc, z, int(mask.sum())))
    log("chr%d: %d SNPs, %d core annot, Lc mean %.2f" % (chrn, len(keep), mask.sum(), Lc.mean()))
    del g, dose

# 5. WLS regression with official L2 as baseline
def wls(X, y):
    W = 1.0/(1.0+X[:,1])**2
    A = X*W[:,None]
    return np.linalg.lstsq(A.T@X, A.T@y, rcond=None)[0]

def enrich(blocks):
    X = np.vstack([np.column_stack([np.ones(len(z)), l2, lc]) for _, l2, lc, z, _ in blocks])
    y = np.concatenate([z*z for _, _, _, z, _ in blocks])
    return wls(X, y)

beta = enrich(chr_data)
base, bc = beta[1], beta[2]
enr = bc/base
log("\n=== S-LDSC enrichment (official L2 baseline) ===")
log("intercept %.4f  beta_base %.6g  beta_core %.6g  enrichment %.3fx" % (beta[0], base, bc, enr))

jk = []
for drop in range(len(chr_data)):
    b = enrich([d for i, d in enumerate(chr_data) if i != drop])
    jk.append(b[2]/b[1])
jk = np.array(jk)
k = len(jk)
se = np.sqrt((k-1)/k*((jk-jk.mean())**2).sum())
z = enr/se
p = 2*norm.sf(abs(z))
log("jackknife: enrichment %.3f +- %.3f  z=%.2f  p=%.4g" % (enr, se, z, p))

out = os.path.join(HERE, "sldsc_enrich_results.tsv")
with open(out, "w", encoding="utf-8") as f:
    f.write("annot\tn_annot_snps\tenrichment\tse\tz\tp\n")
    f.write("CoreDE\t%d\t%.4f\t%.4f\t%.3f\t%.4g\n" % (sum(d[4] for d in chr_data), enr, se, z, p))
log("wrote", out)
