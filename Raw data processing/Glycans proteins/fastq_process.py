#!/usr/bin/env python3

"""
Extract spatial barcodes and UMI from R2 FASTQ reads.

This script extracts:
- BC2: positions 22–30
- BC1: positions 60–68
- UMI: positions 98–108

The extracted sequences are concatenated as:
BC2 + BC1 + UMI

Example:
python extract_R2_barcodes.py \
    --input sample_2.fastq.gz \
    --output sample_R2_processed.fastq.gz
"""

import argparse
import gzip
from Bio import SeqIO


def extract_barcode_umi(input_fastq: str, output_fastq: str) -> None:
    """Extract BC2, BC1, and UMI from gzipped FASTQ reads and write gzipped output."""
    with gzip.open(input_fastq, "rt") as input_handle, gzip.open(output_fastq, "wt") as output_handle:
        for record in SeqIO.parse(input_handle, "fastq"):
            # Python slicing is 0-based and end-exclusive.
            bc2 = record[22:30]
            bc1 = record[60:68]
            umi = record[98:108]

            processed_record = bc2 + bc1 + umi
            SeqIO.write(processed_record, output_handle, "fastq")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract BC2, BC1, and UMI from R2 FASTQ reads."
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input gzipped R2 FASTQ file, e.g., sample_2.fastq.gz",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output processed gzipped FASTQ file, e.g., sample_R2_processed.fastq.gz",
    )

    args = parser.parse_args()
    extract_barcode_umi(args.input, args.output)


if __name__ == "__main__":
    main()