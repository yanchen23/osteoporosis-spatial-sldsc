#!/usr/bin/env python3
"""P1: cell-type-specific S-LDSC (Finucane 2015) on FinnGen osteoporosis.
E[chi2] = 1 + beta_base*L2_official + beta_ct*L_ct ; enrichment = beta_ct/beta_base.
Annot: strict cell-type-specific markers from GSE253355 scRNA signature.
Windowed annot LD score (+-1000 SNP) validated against official L2.
CoreDE included as positive-control annot (compare with sldsc_enrich.py 2.476x).
22-chr jackknife SE; BH-FDR across cell types.
"""
import os, glob, gzip, json, re, csv
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
PLINK = os.path.join(HERE, "plink_1000g", "1000G_EUR_Phase3_plink")
WEIGHTS = os.path.join(HERE, "ldscores_1000g", "1000G_Phase3_weights_hm3_no_MHC")
N = 483725
WINDOW = 1000
ANNOT_BLOCK = 100
N_MARKERS = 150
SEED = 20261127

def log(*a): print(*a, flush=True)

# ---------- 1. strict cell-type marker sets from scRNA signature ----------
z = np.load(os.path.join(HERE, "scrna_signature.npz"), allow_pickle=True)
S = z["signature"]           # gene x celltype, mean log-CPM
genes = z["genes"]
cts = list(z["celltypes"])
EXCL_PREFIX = ("RPL", "RPS", "MT-", "HLA-", "HIST", "MTRNR", "RN7SL", "RN7SK", "SNORA", "SNORD", "MALAT1", "NEAT1")

def is_excluded(g):
    gu = g.upper()
    return gu.startswith(EXCL_PREFIX) or gu.startswith("LINC") or gu.startswith("AC0") or gu.startswith("AL6")

marker_sets = {}
for ci, ct in enumerate(cts):
    own = S[:, ci]
    others = np.delete(S, ci, axis=1).max(axis=1)
    score = np.log2((own + 0.25) / (others + 0.25))
    ok = (own > 1.0) & (~np.array([is_excluded(g) for g in genes]))
    idx = np.where(ok)[0]
    idx = idx[np.argsort(-score[idx])][:N_MARKERS]
    marker_sets[ct] = set(genes[idx])
    log("marker %-12s n=%d  top=%s" % (ct, len(idx), ",".join(genes[idx[:5]])))

# positive control: CoreDE union (from prior analysis)
core = json.load(open(os.path.join(HERE, "core_de_genesets.json"), encoding="utf-8"))
marker_sets["CoreDE_posctrl"] = set().union(*[set(v) for v in core.values()])
log("marker CoreDE_posctrl n=%d" % len(marker_sets["CoreDE_posctrl"]))

# gene -> (chr, pos): use all genes in gene_position (unique symbol)
gene_pos = {}
with open(os.path.join(HERE, "gene_position.tsv"), encoding="utf-8") as f:
    next(f)
    for line in f:
        v = line.rstrip("\n").split("\t")
        if len(v) < 3: continue
        try: c, p = int(v[1]), int(v[2])
        except ValueError: continue
        gene_pos.setdefault(v[0], (c, p))

# ---------- 2. official L2 + SNP order + GWAS Z ----------
L2_by_chr, snp_by_chr, bp_by_chr = {}, {}, {}
for fn in sorted(glob.glob(os.path.join(WEIGHTS, "*.gz"))):
    m = re.search(r"\.(\d+)\.l2\.ldscore", os.path.basename(fn))
    chrn = int(m.group(1))
    snps, L2, bps = [], [], []
    with gzip.open(fn, "rt") as f:
        next(f)
        for line in f:
            v = line.rstrip("\n").split("\t")
            snps.append(v[1]); L2.append(float(v[3])); bps.append(int(v[2]))
    L2_by_chr[chrn] = np.array(L2, np.float64)
    snp_by_chr[chrn] = snps
    bp_by_chr[chrn] = np.array(bps, np.int64)

gwas = {}
with gzip.open(os.path.join(HERE, "finngen_R12_M13_OSTEOPOROSIS.ldsc.sumstats.gz"), "rt") as f:
    hdr = next(f).rstrip("\n").split("\t"); i_s, i_z = hdr.index("SNP"), hdr.index("Z")
    for line in f:
        v = line.rstrip("\n").split("\t")
        if len(v) > max(i_s, i_z):
            try: gwas[v[i_s]] = float(v[i_z])
            except ValueError: pass
log("GWAS SNPs", len(gwas))

# gene -> SNP index per chr (nearest TSS within 100kb)
gene_snp = {c: {} for c in L2_by_chr}
for c in L2_by_chr:
    pos = bp_by_chr[c]
    for g, (gc, gp) in gene_pos.items():
        if gc != c: continue
        lo = int(np.searchsorted(pos, gp - 100000))
        hi = int(np.searchsorted(pos, gp + 100000))
        gene_snp[c][g] = list(range(lo, hi))

# ---------- 3. genotype helpers ----------
def read_dose(bedfile, n_indiv, idx):
    n_per = (n_indiv + 3) // 4
    with open(bedfile, "rb") as f:
        assert f.read(3) == b"\x6c\x1b\x01"
        raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(-1, n_per)
    sub = raw[idx]
    shift = (2 * np.arange(4, dtype=np.uint8)).reshape(1, 1, 4)
    codes = ((sub[:, :, None] >> shift) & 3).reshape(len(idx), -1)[:, :n_indiv]
    return np.where(codes == 3, 2.0, np.where(codes == 2, 1.0,
           np.where(codes == 0, 0.0, np.nan))).astype(np.float32)

def standardize(g):
    mu = np.nanmean(g, axis=1)
    g = np.where(np.isnan(g), mu[:, None], g)
    g -= mu[:, None]
    sd = np.sqrt((g*g).mean(axis=1)) + 1e-6
    return (g/sd[:, None]).astype(np.float32)

def annot_ldscore_window(g, annot_rows):
    """L(j,a) = sum_{k in annot} r^2_jk, using +-WINDOW SNP window."""
    n_snp, n = g.shape
    L = np.zeros(n_snp, np.float64)
    if len(annot_rows) == 0: return L
    for s in range(0, len(annot_rows), ANNOT_BLOCK):
        e = min(s + ANNOT_BLOCK, len(annot_rows))
        k = annot_rows[s:e]
        lo, hi = max(0, k.min() - WINDOW), min(n_snp, k.max() + WINDOW + 1)
        r = (g[k] @ g[lo:hi].T) / n
        L[lo:hi] += (r*r).sum(axis=0)
    return L

# ---------- 4. per-chromosome annot L ----------
CHR_KEYS = list(marker_sets.keys())
chr_data = []   # (chrn, L2, z, {key: Lc}, annot counts)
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
    full_to_keep = {fi: ki for ki, fi in enumerate(keep)}
    rows = [rowmap[snp_by_chr[chrn][i]] for i in keep]
    dose = read_dose(bed, n_indiv, np.array(rows))
    g = standardize(dose)
    Lcs, counts = {}, {}
    for key, gs in marker_sets.items():
        local = set()
        for gg in gs:
            if gg in gene_snp[chrn]:
                for fi in gene_snp[chrn][gg]:
                    if fi in full_to_keep:
                        local.add(full_to_keep[fi])
        idx = np.array(sorted(local), dtype=np.int64)
        counts[key] = len(idx)
        Lcs[key] = annot_ldscore_window(g, idx) if len(idx) else np.zeros(len(keep))
    L2 = L2_by_chr[chrn][keep]
    L_all = annot_ldscore_window(g, np.arange(len(keep)))   # same-window baseline (scale-matched)
    z = np.array([gwas[snp_by_chr[chrn][i]] for i in keep])
    chr_data.append((chrn, L2, L_all, z, Lcs, counts))
    log("chr%d: %d SNPs; L_all=%.1f vs L2=%.1f; annot rows %s" %
        (chrn, len(keep), L_all.mean(), L2.mean(), {k: counts[k] for k in CHR_KEYS[:3]}))
    del g, dose

# ---------- 5. LD score validation on chr1 ----------
c0 = chr_data[0]
log("L2 chr1 official mean=%.3f" % c0[1].mean())

# ---------- 6. WLS regression + jackknife per annot ----------
def wls(X, y):
    W = 1.0/(1.0+X[:,1])**2
    A = X*W[:,None]
    return np.linalg.lstsq(A.T@X, A.T@y, rcond=None)[0]

def enrich(blocks, key, baseline):
    # baseline: 1=official L2, 2=same-window L_all
    X = np.vstack([np.column_stack([np.ones(len(b[3])), b[baseline], b[4][key]]) for b in blocks])
    y = np.concatenate([b[3]**2 for b in blocks])
    return wls(X, y)

def run_all(baseline, label):
    results = []
    for key in CHR_KEYS:
        beta = enrich(chr_data, key, baseline)
        enr = beta[2]/beta[1]
        jk = []
        for drop in range(len(chr_data)):
            b = enrich([d for i, d in enumerate(chr_data) if i != drop], key, baseline)
            jk.append(b[2]/b[1])
        jk = np.array(jk); k = len(jk)
        se = np.sqrt((k-1)/k*((jk-jk.mean())**2).sum())
        zv = enr/se; p = 2*norm.sf(abs(zv))
        n_snp = sum(b[5][key] for b in chr_data)
        results.append((key, n_snp, enr, se, zv, p, beta[0]))
        log("[%s] %-16s n_snp=%-6d enr=%7.3f +- %6.3f z=%6.2f p=%.4g intercept=%.4f" %
            (label, key, n_snp, enr, se, zv, p, beta[0]))
    # BH-FDR across 9 cell types (exclude positive control)
    ct_results = [r for r in results if r[0] != "CoreDE_posctrl"]
    pvals = [r[5] for r in ct_results]
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    q = [0.0]*len(pvals); prev = 1.0
    for rank, i in enumerate(reversed(order), 1):
        prev = min(prev, pvals[i]*len(pvals)/(len(pvals)-rank+1)); q[i] = prev
    qmap = {ct_results[i][0]: q[i] for i in range(len(q))}
    out = os.path.join(HERE, "sldsc_celltype_results_%s.tsv" % label)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["annot", "n_annot_snps", "enrichment", "se", "z", "p", "q_bh_9ct", "intercept", "role"])
        for r in results:
            w.writerow([r[0], r[1], "%.4f"%r[2], "%.4f"%r[3], "%.3f"%r[4], "%.4g"%r[5],
                        "%.4g"%qmap[r[0]] if r[0] in qmap else "NA", "%.4f"%r[6],
                        "posctrl" if r[0]=="CoreDE_posctrl" else "celltype"])
    log("wrote", out)
    return results

res_official = run_all(1, "official_L2")
res_matched = run_all(2, "matched_Lall")
