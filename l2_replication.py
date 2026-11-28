#!/usr/bin/env python3
"""L2 独立复制: 用 UKB osteoporosis GWAS (GCST90077779) 重做 Core/Halo 配对效应差。

与 L1 完全相同的空间基因集、统一宇宙、位置匹配箱与配对置换, 只替换 GWAS 统计源:
  FinnGen R12 M13_OSTEOPOROSIS  ->  UKB GCST90077779 (331,754 EUR, 7,730 cases)
检验 L1 的区室特异信号 (HD-04 q=0.023, union q=0.051) 是否独立复制。
输出: l2_ukb_results.tsv, l2_ukb_summary.md
"""
import os, json, csv, gzip
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
N_PERM = 20000
rng = np.random.default_rng(20261128)

# ---------- 1. UKB GWAS gene stats ----------
stats = {}
with open(os.path.join(HERE, "gene_stats_ukb.tsv"), encoding="utf-8") as f:
    next(f)
    for line in f:
        g, p, neg, nsnp = line.rstrip("\n").split("\t")
        stats[g] = (float(neg), int(nsnp))
gene_chrom, gene_pos = {}, {}
with open(os.path.join(HERE, "gene_position.tsv"), encoding="utf-8") as f:
    next(f)
    for line in f:
        g, c, p = line.rstrip("\n").split("\t")
        gene_chrom[g] = c; gene_pos[g] = int(p)

# ---------- 2. 空间数据 + 统一宇宙 (与 L1 一致) ----------
MDIR = os.path.join(HERE, "GSE342703_extracted")
META = {"HD-01": "GSM9936741_meta_hd_01.csv.gz",
        "HD-03": "GSM9936743_meta_hd_03.csv.gz",
        "HD-04": "GSM9936744_meta_hd_04.csv.gz"}

def load_ring(s):
    lab = {}
    with gzip.open(os.path.join(MDIR, META[s]), "rt", encoding="utf-8", errors="ignore") as fh:
        r = csv.reader(fh); hdr = next(r)
        ri = hdr.index("ring") if "ring" in hdr else 3
        for row in r:
            if len(row) > ri:
                lab[row[0].strip().replace("-1", ".1")] = row[ri].strip()
    return lab

mat_by_s, gs_by_s, rg_by_s = {}, {}, {}
for s in META:
    z = np.load(os.path.join(HERE, "spatial_%s.npz" % s), allow_pickle=True)
    mat, gsp, spots = z["matrix"], z["genes"], z["spots"]
    lab = load_ring(s)
    rg_by_s[s] = np.array([lab.get(str(sp), "NA") for sp in spots])
    mat_by_s[s], gs_by_s[s] = mat, np.array([str(g) for g in gsp])

common = set(gs_by_s["HD-01"]) & set(gs_by_s["HD-03"]) & set(gs_by_s["HD-04"])
common = common & set(stats) & set(gene_chrom)
UNIVERSE = sorted(common)
uidx = {g: i for i, g in enumerate(UNIVERSE)}
print("UKB universe: %d genes (L1 was 10417)" % len(UNIVERSE), flush=True)
if len(UNIVERSE) < 5000:
    print("ERROR: universe too small, UKB gene mapping incompatible", flush=True)
    raise SystemExit(1)

vals = np.array([stats[g][0] for g in UNIVERSE])
nsnp = np.array([stats[g][1] for g in UNIVERSE])
chrom = np.array([gene_chrom[g] for g in UNIVERSE])
express = np.zeros(len(UNIVERSE))
for s in META:
    mat, gsp = mat_by_s[s], gs_by_s[s]
    tot = mat.sum(0); tot[tot == 0] = 1
    L = np.log1p(mat / tot * 1e4)
    for j, g in enumerate(gsp):
        if g in uidx:
            express[uidx[g]] += L[j].mean() / len(META)

dec_len = np.digitize(nsnp, np.percentile(nsnp, np.arange(10, 100, 10)))
dec_expr = np.digitize(express, np.percentile(express[express > 0], np.arange(10, 100, 10)))
joint = defaultdict(list)
for i in range(len(UNIVERSE)):
    joint[(chrom[i], min(dec_len[i], 10), min(dec_expr[i], 10))].append(i)
joint = {k: np.array(v) for k, v in joint.items() if len(v) >= 12}

def pool_for(g):
    key = (chrom[g], min(dec_len[g], 10), min(dec_expr[g], 10))
    pool = joint.get(key)
    if pool is None or len(pool) < 2:
        pool = np.where(chrom == chrom[g])[0]
    if len(pool) < 2:
        pool = np.arange(len(UNIVERSE))
    return pool

def paired_delta(idx_a, idx_b, nperm=N_PERM):
    if len(idx_a) < 10 or len(idx_b) < 10:
        return None
    obs_a, obs_b = vals[idx_a].mean(), vals[idx_b].mean()
    obs = obs_a - obs_b
    null_a = np.zeros(nperm); null_b = np.zeros(nperm)
    for gi in idx_a:
        pool = pool_for(gi)
        null_a += vals[pool[rng.integers(len(pool), size=nperm)]]
    null_a /= len(idx_a)
    for gi in idx_b:
        pool = pool_for(gi)
        null_b += vals[pool[rng.integers(len(pool), size=nperm)]]
    null_b /= len(idx_b)
    dn = null_a - null_b
    p_g = (dn >= obs).sum() / nperm
    return dict(n_a=len(idx_a), n_b=len(idx_b), obs_a=obs_a, obs_b=obs_b, delta=obs,
                null_mean=dn.mean(), null_sd=dn.std(), fold_a=obs_a/null_a.mean(),
                fold_b=obs_b/null_b.mean(), p=p_g)

def de_top(mat, gsp, group, compare, k=100):
    tot = mat.sum(0); tot[tot == 0] = 1
    X = np.log1p(mat / tot * 1e4)
    a, b = X[:, group], X[:, compare]
    m1, m0 = a.mean(1), b.mean(1)
    v1, v0 = a.var(1, ddof=1), b.var(1, ddof=1)
    t = (m1 - m0) / np.sqrt(v1/a.shape[1] + v0/b.shape[1] + 1e-6)
    t[np.isnan(t)] = 0
    order = np.argsort(t)[-k:][::-1]
    gl = [str(gsp[i]) for i in order]
    return np.array([uidx[g] for g in gl if g in uidx]), gl

# 复用 L1 已定义的 Core/Halo 基因集 (来自 FinnGen 分析, 与 GWAS 无关)
gs = json.load(open(os.path.join(HERE, "l1_paired_genesets.json"), encoding="utf-8"))
print("reusing L1 genesets:", len(gs), "sets", flush=True)

rows = []
print("\n=== L2: UKB Core vs Halo paired contrast ===", flush=True)
for s in META:
    ic = np.array([uidx[g] for g in gs["%s_Core" % s] if g in uidx])
    ih = np.array([uidx[g] for g in gs["%s_Halo" % s] if g in uidx])
    r = paired_delta(ic, ih)
    if r:
        rows.append((s, "within_sample", "Core", "Halo", r))
        print("  %s Core(n=%d fold=%.3f) vs Halo(n=%d fold=%.3f) delta=%.4f p=%.4g" % (
            s, r["n_a"], r["fold_a"], r["n_b"], r["fold_b"], r["delta"], r["p"]), flush=True)

cu = set().union(*[set(gs["%s_Core" % s]) for s in META])
hu = set().union(*[set(gs["%s_Halo" % s]) for s in META])
icu = np.array([uidx[g] for g in cu if g in uidx]); ihu = np.array([uidx[g] for g in hu if g in uidx])
r = paired_delta(icu, ihu)
if r:
    rows.append(("cross_sample", "union", "CoreDE_union", "HaloDE_union", r))
    print("  union Core(n=%d fold=%.3f) vs Halo(n=%d fold=%.3f) delta=%.4f p=%.4g" % (
        r["n_a"], r["fold_a"], r["n_b"], r["fold_b"], r["delta"], r["p"]), flush=True)

# 输出
out = os.path.join(HERE, "l2_ukb_results.tsv")
with open(out, "w", encoding="utf-8") as f:
    f.write("cohort\ttype\tset_A\tset_B\tn_A\tn_B\tmean_A\tmean_B\tdelta\tnull_mean\tnull_sd\tfold_A\tfold_B\tp_one\n")
    for cohort, typ, na, nb, r in rows:
        f.write("%s\t%s\t%s\t%s\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5g\n" % (
            cohort, typ, na, nb, r["n_a"], r["n_b"], r["obs_a"], r["obs_b"], r["delta"],
            r["null_mean"], r["null_sd"], r["fold_a"], r["fold_b"], r["p"]))

# BH
p = [r[4]["p"] for r in rows]
n = len(p); order = sorted(range(n), key=lambda i: p[i]); q = [0]*n; prev = 1
for rank, i in enumerate(reversed(order), 1):
    prev = min(prev, p[i]*n/(n-rank+1)); q[i] = prev

lines = ["# L2 UKB 独立复制结果", "",
         "GWAS: GCST90077779 (UKB 331,754 EUR, 7,730 cases, GRCh38), 26,246 mapped genes.",
         "空间基因集与配对设计同 L1 (20,000 置换)。UKB universe=%d genes." % len(UNIVERSE), "",
         "| 队列 | fold_Core | fold_Halo | Δ | p | BH q | L1 对应 q |", "|---|---:|---:|---:|---:|---:|---:|"]
l1q = {"HD-01": 0.490, "HD-03": 0.490, "HD-04": 0.023, "cross_sample": 0.051}
for (cohort, typ, na, nb, r), qi in zip(rows, q):
    lines.append("| %s | %.3f | %.3f | %+.4f | %.4g | %.4g | %.3f |" % (
        cohort, r["fold_a"], r["fold_b"], r["delta"], r["p"], qi, l1q.get(cohort, float('nan'))))
lines += ["", "判读: q<0.05 为独立复制成功; 与 L1 方向一致但 L1 阳性项未复制则为部分复制。", ""]
with open(os.path.join(HERE, "l2_ukb_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("wrote", out, "and summary", flush=True)
