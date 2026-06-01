# Spatial-GPT 

#### Spatial Glycome–Proteome–Transcriptome Co-sequencing with DBiT-GPT and Glycome–Proteome Co-imaging with CODEX-GP

This repository provides code for raw data processing, downstream analysis, and visualization of DBiT-GPT and CODEX-GP datasets. It includes workflows for sequencing-based spatial glycome–proteome–transcriptome analysis with DBiT-GPT, as well as imaging-based glycome–proteome analysis with CODEX-GP.

## Schematic workflow

<p><img src="https://github.com/XiaolongTianLab/Spatial-GPT/blob/main/Schematic_workflow_of_DBiT-GPT.png" alt="foo bar" title="train &amp; tracks" /></p>

## DBiT-GPT

### 1 Pixel identification

- Crop the microscope image to the exact DBiT-GPT capture area using Adobe Photoshop or equivalent software.
- Convert the cropped image into a binary mask, with tissue shown in black and background shown in white.
- Run the MATLAB script `pixel_identification.m`.
- The script will generate a `position.txt` file containing the coordinates of tissue-covered pixels for downstream analysis.
For detailed instructions, please refer to: https://github.com/edicliuyang/DBiT-seq_FFPE



### 2. Raw FASTQ data processing

For DBiT-GPT, two sequencing libraries are generated: the **glycome/proteome library** and the **transcriptome library**. Both libraries are sequenced on an Illumina NovaSeq 6000 platform using paired-end 150 bp sequencing (PE150).

#### FASTQ read structure

The raw DBiT-GPT FASTQ files are structured as follows:
- **Read 1 (`sample_1.fq.gz`)**: contains the glycan/protein barcode sequence or cDNA sequence.
- **Read 2 (`sample_2.fq.gz`)**: contains spatial Barcode A, spatial Barcode B, and the UMI.

#### Reformat FASTQ Read 2
Read 2 needs to be reformatted to extract and concatenate the spatial barcodes and UMI before running the downstream analysis.

For the **glycome/proteome library**, run:

```
python fastq_process.py \
    --input sample_2.fastq.gz \
    --output sample_R2_processed.fastq.gz
```

For the **mRNA library** (transcripts without non-coding RNA), run: ```sh fastq_process.sh```

For the **total transcriptome library**, no separate FASTQ reformatting step is required. ASTRO v1.1 allows users to specify the barcode and UMI positions in Read 2 directly in the configuration file.


### 3. Sequence alignment
For the **glycans_proteins**, lectin-derived tags and antibody-derived tags are counted using CITE-seq-Count: ```sh citeseq_count.sh```

For the mRNA, reads are aligned and counted using the ST pipeline: `sh st_pipeline.sh`
After ST pipeline processing, convert Ensembl IDs to gene names using: `sh convert_ensembl_to_gene_names.sh`

For the total transcripts, reads are processed using ASTRO v1.1. First, download and prepare the modified GTF file, and then run ASTRO with the configuration file: ASTRO `astro.json`


### 4. Glycome, proteome, and transcriptome clustering and visualization

First, generate the glycan and protein expression matrix for downstream analysis with `generate_glycan_protein_expression_matrix.R`
For the glycome data, clustering and visualization are performed using: 
`glycome_clustering.Rmd`
For the proteome data, clustering and visualization are performed using:
`proteome_clustering.Rmd`

For the transcriptome data, clustering and visualization are performed using:
`transcriptome_clustering.Rmd`


### 5. Spatial transcriptome pseudotime analysis

The code for spatial transcriptome pseudotime analysis is provided in:
`pseudotime_analysis.Rmd`

### 6. Integration of spatial transcriptome data with scRNA-seq and snRNA-seq datasets

The code used to integrate the spatial transcriptomic data generated in this study with relevant published single-cell RNA-seq and single-nucleus RNA-seq datasets is provided in: `build_merged_RDS.R`



## CODEX-GP

The CODEX-GP analysis functions are documented in `codex_gp_functions.md`. This file provides an overview of the data model, expected input table structure, major analysis modules, and a figure-to-function map for the CODEX-GP imaging analyses.

The reusable Python functions are provided in `codex_gp_functions.py`. This script can be imported into analysis notebooks or scripts to perform CODEX-GP downstream analyses, including intensity preprocessing, single-cell table generation, clustering, spatial interaction analysis, IHC–CODEX co-registration, subcellular glycan distribution analysis, pseudo-bulk glycan-class profiling, and multimodal classification.























