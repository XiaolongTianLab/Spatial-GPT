library(Seurat)
library(readxl)
  
# Set working directory
setwd("path/to/working_directory")
  
# Read glycan/protein UMI count matrix
my_data1 <- Seurat::Read10X(data.dir = "path/to/umi_count_folder/", gene.column = 1)
  
my_data1 <- as.matrix(my_data1)
my_data1 <- t(my_data1)
  
my_df <- as.data.frame(my_data1)
my_df <- data.frame(X = rownames(my_df), my_df)
  
# Read barcode lookup table
look <- read_excel("path/to/spatial_barcode_50x50.xls", col_names = FALSE)
  
# Replace original barcodes with spatial barcodes
my_list <- my_df$X
new <- look$...2[match(my_list, look$...1)]
my_df$X <- new
  
# Export glycan/protein expression matrix
write.table(my_df, file = "glycans_proteins_expression_matrix.tsv", sep = "\t", col.names = TRUE, row.names = FALSE, quote = FALSE)  
