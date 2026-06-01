module load miniconda
conda activate <your_environment>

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
