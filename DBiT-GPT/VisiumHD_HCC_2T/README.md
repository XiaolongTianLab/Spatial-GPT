# HCC_2T Visium HD analysis: code

Scripts used to process the two Visium HD sections of tumour HCC-2T (HCC_2T_4, adjacent to the DBiT-GPT section; HCC_2T_1, three sections further) and to compare them with DBiT-GPT. All steps were run on the Yale McCleary cluster (Slurm). Scripts are the versions that produced the figures. Changes for sharing: a two-line header in each file, and the project path read from `HCC_BASE` instead of being hard-coded.

## Setup

All paths are set in one place. Copy `config.example.sh` to `config.sh`, edit the two paths, and load it before running any script:

```bash
cp config.example.sh config.sh     # then edit HCC_BASE and GRCH38_REF in config.sh
source config.sh
```

- `HCC_BASE`: the project folder (raw data, DBiT-GPT .rds files; outputs are written here).
- `GRCH38_REF`: the 10x GRCh38-2020-A reference, needed only for the Space Ranger step.

If a variable is missing, each script stops with a message pointing here. Python environment: `conda env create -f environment/visiumhd_env.yml`. The Space Ranger scripts use the McCleary module `SpaceRanger/4.0.1-GCC-12.2.0` and Slurm account `fan`; change these lines on another cluster.

## Quick start

```bash
source config.sh
sbatch 01_spaceranger/run_spaceranger_HCC_2T_4.sbatch      # and _HCC_2T_1
python 02_qc_50um/02a_spatial_qc_50um.py
python 03_clustering/03a_cluster_50um.py
Rscript 04_dbit_import/04a_export_dbit_rds.R
python 04_dbit_import/04b_dbit_to_h5ad_pseudobulk_similarity.py   # run from inputs_derived/
python 05_registration/05a_register_dbit_to_visium.py            # run where the two DBiT H&E images are
python 05_registration/05b_grid_refinement_spot_correlation.py
python 06_region_matching/06a_cluster2_subclustering_similarity.py
python 06_region_matching/06b_region_mapping_agreement.py        # needs dbit_ROI_HE.png in the working folder
python 07_figures/07a_panel_H_gene_maps.py
python 07_figures/07b_panels_I_J_K_section4.py /path/to/dbit_ROI_HE.png
python 02_qc_50um/02b_export_bin_nUMI_nGene.py
```

Steps 02-07 used up to 64 GB memory; on a cluster, submit them as batch jobs rather than on a login node.

## Panels and the scripts that produce them

| Panel | Content | Script (final step) | Depends on |
|---|---|---|---|
| G (Visium HD part) | Per-bin UMI and gene counts, 50 um bins | 02_qc_50um/02b_export_bin_nUMI_nGene.py (table; violins drawn separately) | 01, 02a, 05a |
| H | ALB (and other genes) DBiT-GPT vs Visium HD maps, r at 200 um | 07_figures/07a_panel_H_gene_maps.py | 01-05 |
| I | HCC_2T_4 spatial regions (DBiT palette), DBiT ROI box | 07_figures/07b_panels_I_J_K_section4.py (panel_d output) | 01-06 |
| J | HCC_2T_4 UMAP coloured by matched DBiT region | 07_figures/07b_panels_I_J_K_section4.py | 01-06 |
| K | HCC_2T_4 DEG heatmap by region | 07_figures/07b_panels_I_J_K_section4.py | 01-06 |

## Run order

1. **01_spaceranger**: `sbatch run_spaceranger_HCC_2T_{4,1}.sbatch`. Space Ranger 4.0.1, GRCh38-2020-A, Visium Human Transcriptome Probe Set v2.0, both sequencing runs per library (`--sample=X-1,X-2`), `--custom-bin-size=50`. Run with 32 CPUs and 170 GB memory (`--localcores=32 --localmem=160`).
2. **02a_spatial_qc_50um.py**: reads `square_050um` outputs; writes per-bin QC tables and `{sample}_square_050um_raw.h5ad`.
3. **03a_cluster_50um.py**: filters bins (>=500 UMIs, >=200 genes), normalises, 3,000 HVGs, PCA, 15-NN graph on 30 PCs, UMAP, Leiden (0.3/0.5/0.8; 0.5 used). Writes `HCC_2T_joint_50um_clustered.h5ad`. `03b` redraws the cluster figure.
4. **04a_export_dbit_rds.R** (R 4.4.1, Seurat 5.1.0): exports counts, metadata and coordinates from the two DBiT-GPT .rds files. **04b** builds `dbit_mRNA.h5ad`, `dbit_totalRNA_gene.h5ad` (exon features collapsed to genes) and computes pseudobulk similarity. It cross-checks DBiT labels against the PPT-digitised grids in `inputs_derived/`.
5. **05a_register_dbit_to_visium.py**: registers the DBiT whole-section H&E to each Visium H&E and writes the DBiT ROI polygon. The ROI position in the whole H&E (`ROI_FRAC`) was found by template matching of the ROI image (NCC 0.67). **05b** refines the DBiT grid alignment (shift, rotation, scale) and computes per-gene spatial correlations.
6. **06a**: sub-clusters Visium cluster 2 (resolution 0.3); **06b**: maps Visium clusters to DBiT regions and computes bin-level agreement.
7. **07a / 07b**: final panels. `07b` takes the DBiT ROI H&E image path as its first argument.
8. **02b**: exports the per-bin nUMI/nGene table used for panel G.

## External inputs (not included)

- Raw FASTQs, CytAssist and H&E images: `raw/2026.10.13.10X_visium_HD_HCC_2T/Rawdata/HCC_2T_{1,4}/`
- DBiT-GPT objects: `dbit/HCC-2T_mRNA_res0.2_dims7.rds`, `dbit/HCC-2T_totalRNA_SpatialUMAP_res0.15_dims12.rds`
- DBiT H&E images extracted from `2026.10.14 HCC-2T DBiT data.pptx` (`ppt/media`): whole section (image4) saved as `dbit_HCC2T_whole_HE.jpg`, ROI (image5) saved as `dbit_ROI_HE.png`, placed in the working directory of 05a.

## Software

Space Ranger 4.0.1; Python 3.11.17 with scanpy 1.10.4, anndata 0.12.19, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, scikit-image 0.26.0, matplotlib 3.11.2, leidenalg 0.12.0, python-igraph 1.0.0 (full environment: `environment/visiumhd_env.yml`); R 4.4.1 with Seurat 5.1.0.

## Methods text

Visium HD data analysis. Each library was sequenced in two runs, and both runs were processed together with Space Ranger v4.0.1 (GRCh38-2020-A reference; Visium Human Transcriptome Probe Set v2.0). CytAssist and H&E images were used for alignment, and counts were aggregated into 50 µm bins (--custom-bin-size 50). Bins under tissue with ≥500 UMIs and ≥200 genes were analysed in Scanpy v1.10.4. Counts were normalised to 10,000 per bin and log-transformed. The 3,000 most variable genes were used for PCA, a 15-nearest-neighbour graph (30 PCs), UMAP and Leiden clustering (resolution 0.5); cluster 2 was sub-clustered at resolution 0.3. To compare with DBiT-GPT, we located the DBiT region of interest on the adjacent Visium HD section (HCC_2T_4) by registering the H&E images, and assigned each Visium HD bin to the overlapping DBiT-GPT pixel. For each gene, spatial agreement was the Pearson correlation between DBiT-GPT and Visium HD expression after 2 × 2 pixel aggregation. Visium HD clusters were matched to DBiT-GPT regions by spatial overlap, pseudobulk expression correlation and marker genes. Differentially expressed genes between regions were identified with the Wilcoxon rank-sum test (adjusted P < 0.01, log2 fold change > 0.5).
