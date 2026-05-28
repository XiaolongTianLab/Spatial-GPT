#!/bin/bash
#SBATCH --partition=<your_partition_name>
#SBATCH --job-name=<your_sample_name>_stpipeline
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your_email>
#SBATCH --output=stpipeline.%j.out
#SBATCH --error=stpipeline.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=10:00:00


# Load required modules and activate conda environment
module load miniconda
conda activate <your_conda_environment>

SAMPLE=<your_sample_name>

# Set project and data directories
# RAW_PARENT_DIR should contain one subfolder per sample.
PROJECT_DIR=/path/to/your/project
RAW_PARENT_DIR=${PROJECT_DIR}/RawData
RAW_DIR=${RAW_PARENT_DIR}/${SAMPLE}

# FASTQ reads
# Modify the file names here if your FASTQ naming format is different.
FW=${RAW_DIR}/${SAMPLE}.R1.fastq.gz
RV=${RAW_DIR}/${SAMPLE}.R2.fastq.gz

# References for genome mapping and gene annotation
REF_DIR=/path/to/your/reference/GRCh38
MAP=${REF_DIR}/StarIndex/
ANN=${REF_DIR}/gencode.v37.annotation.gtf
CONT=${REF_DIR}/ncRNA/

# Spatial barcode file
ID=/path/to/your/reference/spatial_barcode_50x50.xls

# Output and temporary folders
OUTPUT=${RAW_DIR}/stpipeline_output/
TMP_ST=${OUTPUT}/tmp

mkdir -p ${OUTPUT}
mkdir -p ${TMP_ST}

# Run ST Pipeline
st_pipeline_run.py \
  --output-folder ${OUTPUT} \
  --ids ${ID} \
  --ref-map ${MAP} \
  --ref-annotation ${ANN} \
  --expName ${SAMPLE} \
  --htseq-features gene \
  --verbose \
  --log-file ${OUTPUT}/${SAMPLE}_log.txt \
  --temp-folder ${TMP_ST} \
  --no-clean-up \
  --umi-start-position 16 \
  --umi-end-position 26 \
  --min-length-qual-trimming 10 \
  ${FW} ${RV}