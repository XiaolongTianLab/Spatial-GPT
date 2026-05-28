#!/bin/bash
#SBATCH --partition=<partition_name>
#SBATCH --job-name=convert_ensembl_to_gene_names
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=1:00:00


module load miniconda
conda activate <your_environment>

# Input and output files
INPUT_TSV="sample_stdata.tsv"
OUTPUT_TSV="sample_stdata_gene_names.tsv"

# Gene annotation file
ANNOTATION_GTF="/path/to/gencode.v37.annotation.gtf"

mkdir -p logs

convertEnsemblToNames.py \
  "${INPUT_TSV}" \
  --annotation "${ANNOTATION_GTF}" \
  --output "${OUTPUT_TSV}"