# Spatial-GPT

This repository provides code for raw data processing, downstream analysis, and visualization of DBiT-GPT and CODEX-GP datasets. It includes workflows for sequencing-based spatial glycome–proteome–transcriptome analysis with DBiT-GPT, as well as imaging-based glycome–proteome analysis with CODEX-GP.

## Schematic workflow

<p><img src="https://github.com/XiaolongTianLab/Spatial-GPT/blob/main/Schematic_workflow_of_DBiT-GPT.png" alt="foo bar" title="train &amp; tracks" /></p>

## DBiT-GPT

1 Pixel identification

1. Crop the microscope image to the exact DBiT-GPT capture area using Adobe Photoshop or equivalent software.
2. Convert the cropped image into a binary mask, with tissue shown in black and background shown in white.
3. Run the MATLAB script `pixel_identification.m`.
4. The script will generate a `position.txt` file containing the coordinates of tissue-covered pixels for downstream analysis.
For detailed instructions, please refer to: https://github.com/edicliuyang/DBiT-seq_FFPE
