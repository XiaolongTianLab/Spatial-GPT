#!/bin/bash
#SBATCH --partition=<your_partition_name>
#SBATCH --job-name=<your_project_name>
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your_email>
#SBATCH --output=fastq_process.%j.out
#SBATCH --error=fastq_process.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=10G
#SBATCH --time=10:00:00

# Load required modules and activate conda environment
module load miniconda
conda activate <your_conda_environment>

# Set project directory
PROJECT_DIR=/path/to/your/project

# Define input and output directories
INDIR=${PROJECT_DIR}/RawData
OUTDIR=${PROJECT_DIR}/RawData

# Define the FASTQ file prefix, without read suffixes or file extensions.
# For example, if the input files are:
#   sample_1.fastq.gz and sample_2.fastq.gz
# then set:
#   FASTQ_PREFIX=sample
FASTQ_PREFIX=<your_fastq_file_prefix>

# Run FASTQ processing
perl ${PROJECT_DIR}/fastq_process.pl \
  -indir ${INDIR} \
  -outdir ${OUTDIR} \
  -insertsize ${FASTQ_PREFIX}
