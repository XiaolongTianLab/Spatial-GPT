#!/bin/bash
# HCC_2T Visium HD analysis | step 01 | Space Ranger 4.0.1 count, HCC_2T_1 (both sequencing runs, 50 um custom bins)
# Original filename: run_spaceranger_HCC_2T_1.sbatch. Set HCC_BASE to the project directory before running (see README).
#SBATCH --job-name=sr_HCC_2T_1
#SBATCH --partition=week
#SBATCH --account=fan
#SBATCH --cpus-per-task=32
#SBATCH --mem=170G
#SBATCH --time=2-00:00:00
# Space Ranger 4.0.1 count for biological sample HCC_2T_1
# Both sequencing runs (original -1, supplementary -2) of the SAME library are passed
# via native multi-prefix --sample; FASTQs are read in place (not copied or concatenated).
set -euo pipefail
: "${HCC_BASE:?set HCC_BASE to the project directory}"; : "${GRCH38_REF:?set GRCH38_REF to refdata-gex-GRCh38-2020-A}"
module load SpaceRanger/4.0.1-GCC-12.2.0
SR=$(dirname $(readlink -f $(which spaceranger)))
RAW=${HCC_BASE}/raw/2026.10.13.10X_visium_HD_HCC_2T/Rawdata/HCC_2T_1
OUT=${HCC_BASE}/spaceranger
mkdir -p "$OUT" && cd "$OUT"
spaceranger --version
spaceranger count \
  --id=HCC_2T_1 \
  --transcriptome=${GRCH38_REF} \
  --probe-set=$SR/../probe_sets/Visium_Human_Transcriptome_Probe_Set_v2.0_GRCh38-2020-A.csv \
  --fastqs=$RAW \
  --sample=HCC_2T_1-1,HCC_2T_1-2 \
  --cytaimage=$RAW/HCC_2T_1.Cytassist.tif \
  --image=$RAW/HCC_2T_1.HE.jpg \
  --slide=H1-ZFBGWNZ --area=A1 \
  --custom-bin-size=50 \
  --create-bam=false \
  --localcores=32 --localmem=160
