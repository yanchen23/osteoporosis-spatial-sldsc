#!/usr/bin/env python3
"""抢救 GSE342703 4 个 Visium HD 样本的 count 矩阵。

背景: HD-01/02/04 的 count gz 因并行下载字节错位导致尾部 CRC/length 错误,
但前面约 1.7-1.8 万行基因完整可读。gzip 是流式格式, 逐行读到损坏处为止。

输出: spatial_{HD-01..HD-04}.npz, 每个含:
    matrix   (G x S) float32  基因 x spot 的 count
    genes    (G,)     str     基因符号
    spots    (S,)     str     spot/barcode id (与 header 一致, 保留 .1 形式)
同时打印 meta ring 标注匹配情况。
"""
import os, gzip, csv, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CDIR = os.path.join(HERE, "count_redownload")
MDIR = os.path.join(HERE, "GSE342703_extracted")

COUNT = {
    "HD-01": "GSM9936741_count_hd_01.csv.gz",
    "HD-02": "GSM9936742_count_hd_02.csv.gz",
    "HD-03": "GSM9936743_count_hd_03.csv.gz",
    "HD-04": "GSM9936744_count_hd_04.csv.gz",
}
META = {
    "HD-01": "GSM9936741_meta_hd_01.csv.gz",
    "HD-02": "GSM9936742_meta_hd_02.csv.gz",
    "HD-03": "GSM9936743_meta_hd_03.csv.gz",
    "HD-04": "GSM9936744_meta_hd_04.csv.gz",
}


def load_meta(path):
    """返回 {spot_id(点号形式): ring}"""
    lab = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        r = csv.reader(fh)
        hdr = next(r)
        try:
            ri = hdr.index("ring")
        except ValueError:
            ri = 3
        for row in r:
            if len(row) <= ri:
                continue
            sid = row[0].strip().replace("-1", ".1")
            lab[sid] = row[ri].strip()
    return lab


def recover_count(path):
    genes, rows, spots = [], [], None
    n_bad = 0
    err = None
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            r = csv.reader(fh)
            try:
                hdr = next(r)
                spots = [s.strip().strip('"') for s in hdr[1:]]
            except Exception as e:
                print("  header error:", str(e)[:60])
                return genes, np.empty((0, 0), np.float32), (spots or []), 0
            for row in r:
                if len(row) != len(hdr):
                    n_bad += 1
                    continue
                g = row[0].strip().strip('"')
                try:
                    v = np.array(row[1:], dtype=np.float32)
                except ValueError:
                    n_bad += 1
                    continue
                genes.append(g)
                rows.append(v)
    except (OSError, EOFError, zlib.error) as e:
        # 尾部 CRC/length/invalid-distance 错误: 已读到的完整行保留
        err = str(e)[:50]
    if rows:
        mat = np.vstack(rows)
    else:
        mat = np.empty((0, len(spots or [])), np.float32)
    if err:
        print("  (stream ended early:", err, ")", flush=True)
    return genes, mat, spots, n_bad


def main():
    for sample, cf in COUNT.items():
        cp = os.path.join(CDIR, cf)
        mp = os.path.join(MDIR, META[sample])
        print(f"\n=== {sample} ===", flush=True)
        lab = load_meta(mp)
        rings = {}
        for v in lab.values():
            rings[v] = rings.get(v, 0) + 1
        print("  meta spots:", len(lab), "rings:", rings, flush=True)
        genes, mat, spots, n_bad = recover_count(cp)
        print(f"  count: {mat.shape[0]} genes x {mat.shape[1]} spots, skipped={n_bad}", flush=True)
        matched = sum(1 for s in spots if s in lab)
        print(f"  spot id match meta: {matched}/{len(spots)}", flush=True)
        # ring 分布(在 count 的 spots 上)
        cr = {}
        for s in spots:
            rg = lab.get(s, "NA")
            cr[rg] = cr.get(rg, 0) + 1
        print("  count-spot rings:", cr, flush=True)
        out = os.path.join(HERE, f"spatial_{sample}.npz")
        np.savez_compressed(out, matrix=mat, genes=np.array(genes), spots=np.array(spots))
        print("  saved:", os.path.basename(out), round(os.path.getsize(out)/1e6, 2), "MB", flush=True)


if __name__ == "__main__":
    main()
