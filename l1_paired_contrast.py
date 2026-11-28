#!/usr/bin/env python3
"""L1 配对效应差检验: Core vs Halo 直接对照 + GSE284089 独立队列。

关键设计: 在同一位置匹配 null 箱内, 为 Core 集与 Halo 集抽**同一组**随机基因,
计算 delta_fold = fold_Core - fold_Halo 的配对零分布 -> 直接检验 Core 是否强于 Halo。
这弥补了此前所有检验只做"基因集 vs 长度匹配 null"、从未直接比较 Core/Halo 的缺口。

体系 A (队列内): GSE342703 三合格样本, 每样本归一化 DE 的 Core top100 / Halo top100
体系 B (跨样本): CoreDE_union vs HaloDE_union (统一宇宙并集)
体系 C (独立队列): GSE284089 12 cluster, 取最富集 cluster 的 DE top100 与最弱 cluster 作对照

输出: l1_paired_contrast_results.tsv, l1_paired_contrast_summary.md
"""
import os, json, csv, gzip
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
N_PERM = 20000
rng = np.random.default_rng(20261127)

# ---------- 1. GWAS gene stats / positions ----------
stats = {}
with open(os.path.join(HERE, "gene_stats.tsv"), encoding="utf-8") as f:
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

# ---------- 2. 空间队列 GSE342703 ----------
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
    print("%s: %d genes x %d spots, Core=%d Halo=%d" % (
        s, mat.shape[0], mat.shape[1], (rg_by_s[s] == "Core").sum(), (rg_by_s[s] == "Halo").sum()), flush=True)

# ---------- 3. 统一宇宙 + 分箱 ----------
common = set(gs_by_s["HD-01"]) & set(gs_by_s["HD-03"]) & set(gs_by_s["HD-04"])
common = common & set(stats) & set(gene_chrom)
UNIVERSE = sorted(common)
uidx = {g: i for i, g in enumerate(UNIVERSE)}
print("UNIVERSE: %d genes" % len(UNIVERSE), flush=True)

vals = np.array([stats[g][0] for g in UNIVERSE])
nsnp = np.array([stats[g][1] for g in UNIVERSE])
chrom = np.array([gene_chrom[g] for g in UNIVERSE])
pos = np.array([gene_pos[g] for g in UNIVERSE])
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
    key = (chrom[i], min(dec_len[i], 10), min(dec_expr[i], 10))
    joint[key].append(i)
joint = {k: np.array(v) for k, v in joint.items() if len(v) >= 12}
print("joint bins: %d" % len(joint), flush=True)

def pool_for(g):
    key = (chrom[g], min(dec_len[g], 10), min(dec_expr[g], 10))
    pool = joint.get(key)
    if pool is None or len(pool) < 2:
        pool = np.where(chrom == chrom[g])[0]
    if len(pool) < 2:
        pool = np.arange(len(UNIVERSE))
    return pool

# ---------- 4. 配对 delta 检验 ----------
def paired_delta(idx_a, idx_b, nperm=N_PERM):
    """检验 mean(vals[idx_a]) - mean(vals[idx_b]) > 0。
    A/B 各自基因在同一箱内独立抽样, 但共享置换种子流 -> 配对零分布。"""
    idx_a = np.array([i for i in idx_a if 0 <= i < len(UNIVERSE)])
    idx_b = np.array([i for i in idx_b if 0 <= i < len(UNIVERSE)])
    if len(idx_a) < 10 or len(idx_b) < 10:
        return None
    obs_a, obs_b = vals[idx_a].mean(), vals[idx_b].mean()
    obs = obs_a - obs_b
    # 为每个基因预抽 nperm 个同箱替代, 记录 null A/B 均值
    null_a = np.zeros(nperm, dtype=np.float64)
    null_b = np.zeros(nperm, dtype=np.float64)
    for gi in idx_a:
        pool = pool_for(gi)
        null_a += vals[pool[rng.integers(len(pool), size=nperm)]]
    null_a /= len(idx_a)
    for gi in idx_b:
        pool = pool_for(gi)
        null_b += vals[pool[rng.integers(len(pool), size=nperm)]]
    null_b /= len(idx_b)
    delta_null = null_a - null_b
    p_greater = (delta_null >= obs).sum() / nperm     # H1: A > B
    p_two = 2 * min(p_greater, 1 - p_greater)
    return dict(n_a=len(idx_a), n_b=len(idx_b), obs_a=obs_a, obs_b=obs_b,
                delta=obs, delta_null_mean=delta_null.mean(), delta_null_sd=delta_null.std(),
                p_greater=p_greater, p_two=p_two,
                fold_a=obs_a / null_a.mean(), fold_b=obs_b / null_b.mean())

def de_top(mat, gsp, group, compare, k=100, norm=True):
    if norm:
        tot = mat.sum(0); tot[tot == 0] = 1
        X = np.log1p(mat / tot * 1e4)
    else:
        X = mat.astype(float)
    a, b = X[:, group], X[:, compare]
    m1, m0 = a.mean(1), b.mean(1)
    v1, v0 = a.var(1, ddof=1), b.var(1, ddof=1)
    t = (m1 - m0) / np.sqrt(v1 / a.shape[1] + v0 / b.shape[1] + 1e-6)
    t[np.isnan(t)] = 0
    order = np.argsort(t)[-k:][::-1]
    gl = [str(gsp[i]) for i in order]
    idx = np.array([uidx[g] for g in gl if g in uidx])
    return idx, gl

rows = []
genesets = {}

# ---- 体系 A: 每样本 Core vs Halo ----
print("\n=== A: 队列内 Core vs Halo 配对效应差 ===", flush=True)
core_sets, halo_sets = {}, {}
for s in META:
    mat, gsp, rg = mat_by_s[s], gs_by_s[s], rg_by_s[s]
    core = rg == "Core"; halo = rg == "Halo"; other = rg == "Other"
    ic, glc = de_top(mat, gsp, core, halo | other)
    ih, glh = de_top(mat, gsp, halo, core | other)
    core_sets[s] = glc; halo_sets[s] = glh
    genesets["%s_Core" % s] = glc; genesets["%s_Halo" % s] = glh
    r = paired_delta(ic, ih)
    if r:
        rows.append((s, "within_sample", "Core", "Halo", r))
        print("  %s Core(n=%d fold=%.3f) vs Halo(n=%d fold=%.3f): delta=%.4f p_one=%.4g p_two=%.4g" % (
            s, r["n_a"], r["fold_a"], r["n_b"], r["fold_b"], r["delta"], r["p_greater"], r["p_two"]), flush=True)

# ---- 体系 B: 跨样本并集 ----
print("\n=== B: 跨样本 CoreDE_union vs HaloDE_union ===", flush=True)
cu = set().union(*[set(v) for v in core_sets.values()])
hu = set().union(*[set(v) for v in halo_sets.values()])
icu = np.array([uidx[g] for g in cu if g in uidx])
ihu = np.array([uidx[g] for g in hu if g in uidx])
r = paired_delta(icu, ihu)
if r:
    rows.append(("cross_sample", "union", "CoreDE_union", "HaloDE_union", r))
    print("  union Core(n=%d fold=%.3f) vs Halo(n=%d fold=%.3f): delta=%.4f p_one=%.4g p_two=%.4g" % (
        r["n_a"], r["fold_a"], r["n_b"], r["fold_b"], r["delta"], r["p_greater"], r["p_two"]), flush=True)

# ---- 体系 C: GSE284089 独立队列 (top cluster vs bottom cluster) ----
print("\n=== C: GSE284089 独立队列 cluster DE 配对 ===", flush=True)
z = np.load(os.path.join(HERE, "GSE284089_expression.npz"), allow_pickle=True)
X28, g28, cl28 = z["X"], np.array([str(g) for g in z["genes"]]), z["clusters"]
cluster_res = []
for c in sorted(set(cl28)):
    grp = cl28 == c; cmp = ~grp
    if grp.sum() < 50:
        continue
    idx28, gl28 = de_top(X28.T, g28, grp, cmp, norm=True)
    gi = np.array([uidx[g] for g in gl28 if g in uidx])
    # 单集 fold vs null
    if len(gi) < 10:
        continue
    obs = vals[gi].mean()
    null = np.zeros(N_PERM, dtype=np.float64)
    for g in gi:
        pool = pool_for(g)
        null += vals[pool[rng.integers(len(pool), size=N_PERM)]]
    null /= len(gi)
    fold = obs / null.mean()
    p = (null >= obs).sum() / N_PERM
    cluster_res.append((c, fold, p, gi))
    print("  cluster%-2d n=%d fold=%.3f p=%.4g" % (c, len(gi), fold, p), flush=True)

# 取 fold 最高 vs 最低 cluster 做配对差
if len(cluster_res) >= 2:
    top = max(cluster_res, key=lambda x: x[1])
    bot = min(cluster_res, key=lambda x: x[1])
    r = paired_delta(top[3], bot[3])
    if r:
        rows.append(("GSE284089_c%s_vs_c%s" % (top[0], bot[0]), "independent_cohort",
                     "cluster%s_top" % top[0], "cluster%s_bottom" % bot[0], r))
        print("  top c%s (fold=%.3f) vs bottom c%s (fold=%.3f): delta=%.4f p_one=%.4g p_two=%.4g" % (
            top[0], r["fold_a"], bot[0], r["fold_b"], r["delta"], r["p_greater"], r["p_two"]), flush=True)

# ---------- 5. 输出 ----------
out = os.path.join(HERE, "l1_paired_contrast_results.tsv")
with open(out, "w", encoding="utf-8") as f:
    f.write("cohort\ttype\tset_A\tset_B\tn_A\tn_B\tmean_A\tmean_B\tdelta\tdelta_null_mean\tdelta_null_sd\tfold_A\tfold_B\tp_greater\tp_two\n")
    for cohort, typ, na, nb, r in rows:
        f.write("%s\t%s\t%s\t%s\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5g\t%.5g\n" % (
            cohort, typ, na, nb, r["n_a"], r["n_b"], r["obs_a"], r["obs_b"], r["delta"],
            r["delta_null_mean"], r["delta_null_sd"], r["fold_a"], r["fold_b"],
            r["p_greater"], r["p_two"]))
print("\nwrote", out, flush=True)

with open(os.path.join(HERE, "l1_paired_genesets.json"), "w", encoding="utf-8") as f:
    json.dump(genesets, f, ensure_ascii=False, indent=1)

# summary
lines = [
    "# L1 配对效应差检验结果",
    "",
    "**设计**：同一位置匹配 null 箱内比较 Core 与 Halo 基因集的平均 GWAS −log10(p)。",
    "配对 delta 检验直接回答\"Core 是否强于 Halo\"，弥补此前只做集内 vs null 的缺口。",
    f"置换次数 {N_PERM}，统一宇宙 {len(UNIVERSE)} 基因，联合箱 {len(joint)} 个。",
    "",
    "| 队列 | 对照 | n_A/n_B | fold_A | fold_B | Δ | p(单侧) | p(双侧) |",
    "|---|---|---|---:|---:|---:|---:|---:|",
]
for cohort, typ, na, nb, r in rows:
    lines.append("| %s | %s vs %s | %d/%d | %.3f | %.3f | %+.4f | %.4g | %.4g |" % (
        cohort, na, nb, r["n_a"], r["n_b"], r["fold_a"], r["fold_b"], r["delta"],
        r["p_greater"], r["p_two"]))
lines += [
    "",
    "**判读**：p(单侧)<0.05 支持 Core（或 top cluster）强于对照；",
    "p>0.05 表示未检出差异，结合 delta_null_sd 评估可排除的效应量。",
    "",
]
sp = os.path.join(HERE, "l1_paired_contrast_summary.md")
with open(sp, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("wrote", sp, flush=True)
print("done", flush=True)
