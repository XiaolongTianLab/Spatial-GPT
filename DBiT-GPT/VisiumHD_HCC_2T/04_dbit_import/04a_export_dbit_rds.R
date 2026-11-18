# HCC_2T Visium HD analysis | step 04a | Export DBiT-GPT Seurat objects (counts, metadata, coordinates) for Python
# Original filename: export_dbit_rds_spatial.R. Set HCC_BASE to the project directory before running (see README).
## Inspect the two DBiT-GPT Seurat objects and export counts / metadata / coordinates for Python.
if (Sys.getenv("HCC_BASE") == "") stop("HCC_BASE is not set. Run `source config.sh` first (see README).")
suppressPackageStartupMessages({ok <- requireNamespace("Seurat", quietly=TRUE); library(Matrix)})
cat("Seurat available:", ok, "\n"); if (!ok) quit(status=3)
suppressPackageStartupMessages(library(Seurat)); cat("Seurat", as.character(packageVersion("Seurat")), "SeuratObject", as.character(packageVersion("SeuratObject")), "\n")
D <- file.path(Sys.getenv("HCC_BASE"), "dbit"); O <- file.path(D, "export"); dir.create(O, showWarnings=FALSE)
for (f in c("HCC-2T_mRNA_res0.2_dims7.rds", "HCC-2T_totalRNA_SpatialUMAP_res0.15_dims12.rds")) {
  tag <- sub("\\.rds$", "", f); cat("\n==========", f, "\n")
  o <- readRDS(file.path(D, f)); cat("class:", class(o), "\n"); print(o)
  cat("assays:", Assays(o), " default:", DefaultAssay(o), "\n")
  for (a in Assays(o)) { x <- o[[a]]; cat(" assay", a, class(x), "dim", dim(x), "\n")
    if (inherits(x, "Assay5")) cat("  layers:", Layers(x), "\n") }
  cat("reductions:", Reductions(o), "\n"); cat("images:", tryCatch(Images(o), error=function(e) "none"), "\n")
  md <- o@meta.data; cat("meta.data columns:\n"); print(colnames(md)); print(head(md, 3))
  cat("Idents table:\n"); print(table(Idents(o)))
  for (cn in grep("snn_res|cluster|seurat_clusters", colnames(md), value=TRUE)) { cat(" table", cn, "\n"); print(table(md[[cn]])) }
  cat("first cell names:", head(colnames(o), 5), "\n"); cat("first features:", head(rownames(o), 10), "\n")
  coords <- NULL
  if (length(Images(o)) > 0) { coords <- tryCatch(GetTissueCoordinates(o[[Images(o)[1]]]), error=function(e) NULL); cat("image class:", class(o[[Images(o)[1]]]), "\n"); print(head(coords)) }
  da <- "Spatial"; cnt <- LayerData(o, assay=da, layer="counts")
  cat("counts dim", dim(cnt), " total UMI", sum(cnt), " median nCount", median(colSums(cnt)), " median nFeature", median(colSums(cnt > 0)), "\n")
  writeMM(as(cnt, "CsparseMatrix"), file.path(O, paste0(tag, "_Spatial_counts.mtx")))
  writeLines(rownames(cnt), file.path(O, paste0(tag, "_Spatial_features.txt"))); writeLines(colnames(cnt), file.path(O, paste0(tag, "_Spatial_barcodes.txt")))
  md$ident <- as.character(Idents(o))
  if (!is.null(coords)) { coords <- coords[colnames(o), , drop=FALSE]; md <- cbind(md, img_ = coords) }
  for (r in Reductions(o)) { e <- Embeddings(o, r)[, 1:min(2, ncol(Embeddings(o, r))), drop=FALSE]; colnames(e) <- paste0(r, "_", 1:ncol(e)); md <- cbind(md, e) }
  write.csv(md, file.path(O, paste0(tag, "_metadata.csv")))
  mk <- tryCatch(o@misc, error=function(e) NULL); if (length(mk)) { cat("misc slots:", names(mk), "\n") }
}
