#!/bin/bash
#SBATCH --partition=<partition_name>
#SBATCH --job-name=citeseq_count
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your_email>
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=10G
#SBATCH --time=8:00:00


module load miniconda
conda activate <your_environment>

# Input and output folders
INPUT_FOLDER="/path/to/fastq_folder"
OUTPUT_FOLDER="/path/to/output_folder"

# Reference files
TAG_LIST="/path/to/tag_list.csv"
WHITELIST="/path/to/whitelist.csv"

# FASTQ files
R1_RAW="${INPUT_FOLDER}/sample_1.fastq.gz"
R1_PROCESSED="${OUTPUT_FOLDER}/sample_R1_processed.fastq.gz"
R2_PROCESSED="${INPUT_FOLDER}/sample_R2_processed.fastq.gz"

# Parameters
THREADS=5
EXPECTED_CELLS=2500

mkdir -p "${OUTPUT_FOLDER}" logs

# Copy R1 as the processed read file
cp "${R1_RAW}" "${R1_PROCESSED}"

# CITE-seq-Count inputs:
# -R1: processed barcode/UMI read
# -R2: raw or processed feature/tag read
FW="${R2_PROCESSED}"
RV="${R1_PROCESSED}"

CITE-seq-Count \
  -R1 "${FW}" \
  -R2 "${RV}" \
  -t "${TAG_LIST}" \
  -trim 21 \
  -cbf 1 \
  -cbl 16 \
  -umif 17 \
  -umil 26 \
  -cells "${EXPECTED_CELLS}" \
  -wl "${WHITELIST}" \
  -o "${OUTPUT_FOLDER}" \
  -T "${THREADS}"