# Analysis scripts: spatial and cell-type analysis of osteoporosis GWAS signals

Scripts supporting the manuscript "Cell-type and spatial-compartment analysis of osteoporosis GWAS signals" (PLOS ONE submission).

## Requirements

Python 3 with numpy, pandas, scipy, scikit-learn and matplotlib.

## Data sources

- FinnGen R12 M13_OSTEOPOROSIS summary statistics (access requires application): https://www.finngen.fi/en/access_results
- UK Biobank osteoporosis GWAS GCST90077779: https://www.ebi.ac.uk/gwas/studies/GCST90077779
- Spatial transcriptomics GSE342703, scRNA-seq GSE253355, femoral spatial atlas GSE284089 (GEO)
- 1000 Genomes Phase 3 EUR HapMap3 LD reference: Zenodo 10.5281/zenodo.7768714

Raw GWAS summary statistics and plink LD reference files are not redistributed here; obtain them from the sources above.

## Scripts

| Script | Purpose |
|---|---|
| `recover_spatial.py` | Stream recovery of corrupted spatial count gzip files |
| `enrichment_ecotype_de.py` | Compartment-differential expression and matched competitive enrichment |
| `sldsc_enrich.py` | Standard S-LDSC with annot-specific LD scores |
| `sldsc_celltype.py` | Cell-type-specific S-LDSC using scRNA marker annotations |
| `p1_validate.py` | Exact vs window LD-score validation and top-k sensitivity |
| `l1_paired_contrast.py` | Paired Core-minus-Halo effect contrast (discovery) |
| `agg_ukb_gene_stats.py` | UK Biobank SNP-to-gene aggregation for replication |
| `l2_replication.py` | Independent replication of paired contrasts in UK Biobank |

## License

MIT
