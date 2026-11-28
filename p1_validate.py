#!/usr/bin/env python3
"""P1 validation (Codex round-4 requirements):
(a) exact full-chromosome annot LD score for Osteoblast (vs windowed)
(b) top-k sensitivity: k=50/100/150/200/500 Osteoblast markers
Both use the validated A1/A2 plink decoding and same WLS+jackknife.
Exact L(j,a)=sum_{k in a} r^2_jk computed by block matmul over full chr.
"""
import os, glob, gzip, re, csv
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
PLINK = os.path.join(HERE, "plink_1000g", "1000G_EUR_Phase3_plink")
WEIGHTS = os.path.join(HERE, "ldscores_1000g", "1000G_Phase3_weights_hm3_no_MHC")
N = 483725
BLOCK = 400

def log(*a): print(*a, flush=True)

# strict Osteoblast marker ranking
z = np.load(os.path.join(HERE, "scrna_signature.npz"), allow_pickle=True)
S = z["signature"]; genes = z["genes"]; cts = list(z["celltypes"])
ci = cts.index("Osteoblast")
own = S[:, ci]; others = np.delete(S, ci, 1).max(1)
score = np.log2((own+0.25)/(others+0.25))
EXCL = ("RPL","RPS","MT-","HLA-","HIST","MTRNR","RN7SL","RN7SK","SNORA","SNORD","MALAT1","NEAT1","LINC","AC0","AL6")
ok = (own>1.0) & (~np.array([g.upper().startswith(EXCL) for g in genes]))
idx = np.where(ok)[0]; idx = idx[np.argsort(-score[idx])]
ranked = genes[idx]
log("strict Osteoblast ranked genes:", len(ranked))

# gene position -> chr list of SNP indices (±100kb)
gene_pos = {}
with open(os.path.join(HERE,"gene_position.tsv"),encoding="utf-8") as f:
    next(f)
    for line in f:
        v=line.rstrip("\n").split("\t")
        if len(v)<3: continue
        try: c,p=int(v[1]),int(v[2])
        except ValueError: continue
        gene_pos.setdefault(v[0],(c,p))

# official L2 + SNP order
L2_by_chr, snp_by_chr, bp_by_chr = {}, {}, {}
for fn in sorted(glob.glob(os.path.join(WEIGHTS,"*.gz"))):
    m=re.search(r"\.(\d+)\.l2\.ldscore",os.path.basename(fn)); chrn=int(m.group(1))
    snps=[]; L2=[]; bps=[]
    with gzip.open(fn,"rt") as f:
        next(f)
        for line in f:
            v=line.rstrip("\n").split("\t"); snps.append(v[1]); L2.append(float(v[3])); bps.append(int(v[2]))
    L2_by_chr[chrn]=np.array(L2,np.float64); snp_by_chr[chrn]=snps; bp_by_chr[chrn]=np.array(bps,np.int64)

gwas={}
with gzip.open(os.path.join(HERE,"finngen_R12_M13_OSTEOPOROSIS.ldsc.sumstats.gz"),"rt") as f:
    h=next(f).rstrip("\n").split("\t"); si,zi=h.index("SNP"),h.index("Z")
    for line in f:
        v=line.rstrip("\n").split("\t")
        if len(v)>zi:
            try: gwas[v[si]]=float(v[zi])
            except ValueError: pass

def read_dose(bed,n,idx):
    p=(n+3)//4
    with open(bed,"rb") as f:
        assert f.read(3)==b"\x6c\x1b\x01"
        raw=np.frombuffer(f.read(),np.uint8).reshape(-1,p)
    sub=raw[idx]; sh=(2*np.arange(4,dtype=np.uint8)).reshape(1,1,4)
    c=((sub[:,:,None]>>sh)&3).reshape(len(idx),-1)[:,:n]
    return np.where(c==3,2.,np.where(c==2,1.,np.where(c==0,0.,np.nan))).astype(np.float32)
def standardize(g):
    mu=np.nanmean(g,1); g=np.where(np.isnan(g),mu[:,None],g); g-=mu[:,None]
    return (g/(np.sqrt((g*g).mean(1))[:,None]+1e-6)).astype(np.float32)
def exact_L(g, rows):
    """full-chromosome exact annot LD score"""
    n=g.shape[1]; L=np.zeros(g.shape[0],np.float64)
    if len(rows)==0: return L
    gc=g[rows]
    for s in range(0,g.shape[0],BLOCK):
        e=min(s+BLOCK,g.shape[0]); r=(g[s:e]@gc.T)/n; L[s:e]=(r*r).sum(1)
    return L
def window_L(g, rows, W=1000):
    n=g.shape[1]; L=np.zeros(g.shape[0],np.float64)
    for s in range(0,len(rows),100):
        k=rows[s:s+100]; lo=max(0,k.min()-W); hi=min(len(g),k.max()+W+1)
        r=(g[k]@g[lo:hi].T)/n; L[lo:hi]+=(r*r).sum(0)
    return L

KS=[50,100,150,200,500]
# per chr load genotype once, compute L for each k, both exact & window
blocks=[]
for chrn in sorted(L2_by_chr):
    bed=os.path.join(PLINK,"1000G.EUR.QC.%d.bed"%chrn)
    if not os.path.exists(bed): continue
    fam=bed[:-4]+".fam"; bim=bed[:-4]+".bim"
    with open(fam) as f: ni=sum(1 for _ in f)
    rowmap={}
    with open(bim) as f:
        for i,line in enumerate(f): rowmap[line.split("\t")[1]]=i
    keep=[i for i,s in enumerate(snp_by_chr[chrn]) if s in gwas and s in rowmap]
    f2k={fi:ki for ki,fi in enumerate(keep)}
    g=standardize(read_dose(bed,ni,np.array([rowmap[snp_by_chr[chrn][i]] for i in keep])))
    pos=bp_by_chr[chrn]
    Ls={k:{"exact":None,"window":None} for k in KS}
    # gene -> annot rows (keep-index)
    grows={}
    for gg in ranked[:max(KS)]:
        if gg not in gene_pos or gene_pos[gg][0]!=chrn: continue
        gp=gene_pos[gg][1]
        lo=int(np.searchsorted(pos,gp-100000)); hi=int(np.searchsorted(pos,gp+100000))
        rows={f2k[fi] for fi in range(lo,hi) if fi in f2k}
        grows[gg]=np.array(sorted(rows),dtype=np.int64)
    # cumulative annot rows for k=50,100,150,200,500
    cum=[]
    for gg in ranked[:max(KS)]:
        if gg in grows: cum.append(grows[gg])
        else: cum.append(np.array([],dtype=np.int64))
    for k in KS:
        rows=np.unique(np.concatenate(cum[:k])) if cum[:k] else np.array([],dtype=np.int64)
        Ls[k]["exact"]=exact_L(g,rows)
        Ls[k]["window"]=window_L(g,rows)
    L2=L2_by_chr[chrn][keep]
    z=np.array([gwas[snp_by_chr[chrn][i]] for i in keep])
    blocks.append((chrn,L2,z,Ls,len(keep)))
    log("chr%d %d SNPs done"%(chrn,len(keep)))
    del g

def wls(X,y):
    W=1/(1+X[:,1])**2; A=X*W[:,None]
    return np.linalg.lstsq(A.T@X,A.T@y,rcond=None)[0]
def regress(key,method):
    X=np.vstack([np.column_stack([np.ones(b[4]),b[1],b[3][key][method]]) for b in blocks])
    y=np.concatenate([b[2]**2 for b in blocks])
    beta=wls(X,y); enr=beta[2]/beta[1]
    jk=[]
    for drop in range(len(blocks)):
        bb=wls(np.vstack([np.column_stack([np.ones(b[4]),b[1],b[3][key][method]]) for i,b in enumerate(blocks) if i!=drop]),
               np.concatenate([b[2]**2 for i,b in enumerate(blocks) if i!=drop]))
        jk.append(bb[2]/bb[1])
    jk=np.array(jk); k=len(jk)
    se=np.sqrt((k-1)/k*((jk-jk.mean())**2).sum()); zv=enr/se
    return enr,se,zv,2*norm.sf(abs(zv)),beta[0],sum(len(b[3][key][method])>0 for b in blocks)

out=os.path.join(HERE,"p1_validate_results.tsv")
with open(out,"w",encoding="utf-8",newline="") as f:
    w=csv.writer(f,delimiter="\t")
    w.writerow(["annot","method","k","enrichment","se","z","p","intercept"])
    for method in ["exact","window"]:
        for k in KS:
            enr,se,zv,p,ic,nchr=regress(k,method)
            w.writerow(["Osteoblast",method,k,"%.4f"%enr,"%.4f"%se,"%.3f"%zv,"%.4g"%p,"%.4f"%ic])
            log("%-6s k=%3d enr=%7.3f +- %6.3f z=%6.2f p=%.4g intercept=%.4f"%(method,k,enr,se,zv,p,ic))
log("wrote",out)
