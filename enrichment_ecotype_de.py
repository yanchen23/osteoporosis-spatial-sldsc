#!/usr/bin/env python3
"""用「差异表达特异性」重定义空间生态型基因集并重做 4 样本验证。

关键修正: 之前用 Core 区绝对高表达 top100, 捕获的是丰度 (COL1A1 等), 不是
生态型特异性 -> 4 样本交集为 0。这里改用 Core vs 其他环带的 t 统计量排序,
取 Core 方向 top 特异基因, 更符合生态型定义且跨样本更可能复现。

同时:
  - 数据 QC: 排除 per-spot total 异常的样本 (HD-02)
  - 报告各样本 Core 特异基因集的 Jaccard 重叠与富集

输出: enrichment_ecotype_de.tsv + core_de_genesets.json
"""
import os, json, csv, gzip
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_PERM = 10000
rng = np.random.default_rng(20261126)

# ---- GWAS 统计 ----
stats = {}
with open(os.path.join(HERE, "gene_stats.tsv"), encoding="utf-8") as f:
    next(f)
    for line in f:
        g, p, neg, nsnp = line.rstrip("\n").split("\t")
        stats[g] = (float(neg), int(nsnp))
genes = np.array(list(stats.keys()))
vals = np.array([stats[g][0] for g in genes])
nsnp = np.array([stats[g][1] for g in genes])
idx_of = {g: i for i, g in enumerate(genes)}
dec = np.digitize(nsnp, np.percentile(nsnp, np.arange(10, 100, 10)))
bins = [np.where(dec == d)[0] for d in range(11)]
bins = [b for b in bins if len(b) > 50]

MDIR = os.path.join(HERE, "GSE342703_extracted")
META = {
    "HD-01": "GSM9936741_meta_hd_01.csv.gz",
    "HD-03": "GSM9936743_meta_hd_03.csv.gz",
    "HD-04": "GSM9936744_meta_hd_04.csv.gz",
}
SAMPLES = list(META.keys())  # HD-02 因 QC 排除


def load_ring(sample):
    lab = {}
    with gzip.open(os.path.join(MDIR, META[sample]), "rt", encoding="utf-8", errors="ignore") as fh:
        r = csv.reader(fh); hdr = next(r)
        ri = hdr.index("ring") if "ring" in hdr else 3
        for row in r:
            if len(row) > ri:
                lab[row[0].strip().replace("-1", ".1")] = row[ri].strip()
    return lab


def enrich_one(idx):
    if len(idx) < 20:
        return None
    obs = vals[idx].mean()
    set_dec = dec[idx]
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        sampled = np.array([rng.choice(bins[min(d, len(bins)-1)]) for d in set_dec])
        null[i] = vals[sampled].mean()
    p = (null >= obs).sum() / N_PERM
    return len(idx), obs, null.mean(), obs/(null.mean()+1e-9), p


core_de = {}
results = []
# QC 阈值: per-spot total 应在合理范围 (其他样本 ~500-1100)
QC_MAX = 3000
for s in SAMPLES:
    z = np.load(os.path.join(HERE, f"spatial_{s}.npz"), allow_pickle=True)
    mat, gsp, spots = z["matrix"], z["genes"], z["spots"]
    totals = mat.sum(axis=0)
    print(f"\n{s}: {mat.shape[0]}g x {mat.shape[1]}s; spot-total median={np.median(totals):.0f}", flush=True)
    if np.median(totals) > QC_MAX:
        print("  QC FAIL: spot total too high, skip", flush=True)
        continue
    lab = load_ring(s)
    col_rg = np.array([lab.get(str(sp), "NA") for sp in spots])
    core = col_rg == "Core"
    other = np.isin(col_rg, ["Halo", "Other"])
    print(f"  Core={core.sum()} Halo+Other={other.sum()}", flush=True)
    # t 统计量: Core vs 其余, 只取 Core 方向 (t>0)
    a = mat[:, core]; b = mat[:, other]
    m1, m0 = a.mean(1), b.mean(1)
    v1, v0 = a.var(1, ddof=1), b.var(1, ddof=1)
    t = (m1 - m0) / np.sqrt(v1/a.shape[1] + v0/b.shape[1] + 1e-6)
    t[np.isnan(t)] = 0
    top = np.argsort(t)[-100:][::-1]  # 最正的 t = Core 特异高表达
    gl = [str(gsp[i]) for i in top]
    core_de[s] = gl
    print(f"  Core-DE top5: {[(str(gsp[i]), round(float(t[i]),2)) for i in top[:5]]}", flush=True)
    idx = np.array([idx_of[g] for g in gl if g in idx_of])
    r = enrich_one(idx)
    if r:
        results.append((f"EcoDE_{s}_Core",) + r)
        print("  ENRICH fold=%.3f p=%.4g (n=%d)" % (r[3], r[4], r[0]), flush=True)

# ---- 跨样本重叠 ----
print("\n=== Core-DE 跨样本 Jaccard ===", flush=True)
ss = list(core_de.keys())
for i in range(len(ss)):
    for j in range(i+1, len(ss)):
        a, b = set(core_de[ss[i]]), set(core_de[ss[j]])
        jac = len(a & b) / len(a | b)
        print(f"  {ss[i]} vs {ss[j]}: {jac:.3f} (overlap {len(a&b)})", flush=True)
inter = set.intersection(*[set(v) for v in core_de.values()]) if core_de else set()
union = set.union(*[set(v) for v in core_de.values()]) if core_de else set()
print(f"  union={len(union)} intersection={len(inter)}", flush=True)
if len(union) >= 20:
    idx = np.array([idx_of[g] for g in union if g in idx_of])
    r = enrich_one(idx)
    if r:
        results.append(("EcoDE_CORE_union",) + r)
        print("  ENRICH union fold=%.3f p=%.4g" % (r[3], r[4]), flush=True)
if len(inter) >= 20:
    idx = np.array([idx_of[g] for g in inter if g in idx_of])
    r = enrich_one(idx)
    if r:
        results.append(("EcoDE_CORE_inter",) + r)
        print("  ENRICH inter fold=%.3f p=%.4g" % (r[3], r[4]), flush=True)

out = os.path.join(HERE, "enrichment_ecotype_de.tsv")
with open(out, "w", encoding="utf-8") as f:
    f.write("gene_set\tn_genes\tobs_mean_neglog10p\tnull_mean\tfold\tp_empirical\n")
    for row in results:
        f.write("%s\t%d\t%.4f\t%.4f\t%.4f\t%.5g\n" % row)
print("\nwrote", out, flush=True)
with open(os.path.join(HERE, "core_de_genesets.json"), "w", encoding="utf-8") as f:
    json.dump(core_de, f, ensure_ascii=False, indent=1)
