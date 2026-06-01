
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
