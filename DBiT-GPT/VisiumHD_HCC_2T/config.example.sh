# Copy this file to config.sh, edit the two paths, then run:  source config.sh
# Every script reads these variables; no script needs to be edited.

# Project folder. It must contain:
#   raw/2026.10.13.10X_visium_HD_HCC_2T/Rawdata/HCC_2T_1/ and .../HCC_2T_4/   (FASTQs, CytAssist .tif, H&E .jpg)
#   dbit/   (HCC-2T_mRNA_res0.2_dims7.rds, HCC-2T_totalRNA_SpatialUMAP_res0.15_dims12.rds)
# The scripts create spaceranger/ and analysis/ inside it.
export HCC_BASE=/path/to/HCC_2T_project

# 10x human reference used by Space Ranger (step 01 only).
# Download "refdata-gex-GRCh38-2020-A" from the 10x Genomics website and give its folder here.
export GRCH38_REF=/path/to/refdata-gex-GRCh38-2020-A
