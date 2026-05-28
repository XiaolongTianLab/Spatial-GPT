library(Seurat)
library(ggplot2)
library(harmony)
library(loupeR)
library(ggpointdensity)
library(pheatmap)
library(cowplot)
library(Cairo)
library(harmony)
library(SingleR)
library(org.Mm.eg.db)
library(clusterProfiler)
library(scuttle)
library(DESeq2)
library(SeuratDisk)
options(future.globals.maxSize = 15e9)
library(data.table)
library(ggsci)
library(presto)

###########################
#Section 1, merge datasets to a seurat

data2 = readRDS('data/GSE202379_SeuratObject_AllCells.rds')
data2 = CreateSeuratObject(counts = data2@assays$RNA@counts, meta.data = data2@meta.data)

metadatain = fread("data/GSE149614_HCC.metadata.updated.txt.gz")
first_line <- fread("data/GSE149614_HCC.scRNAseq.S71915.count.txt.gz", nrows = 1, header = FALSE)
col_names <- c("gene", as.character(unlist(first_line)))
matin <- fread("data/GSE149614_HCC.scRNAseq.S71915.count.txt.gz", skip = 1, header = FALSE, col.names = col_names)
genenames = unname(unlist(matin[,1]))
matin = as.sparse(matin[,-1])
rownames(matin) = genenames
data3 = CreateSeuratObject(counts = matin, meta.data = metadatain)

rdslist = c(
  "cache/rds/S17_17155_01_05_totalRNA_res0.25_dims10.rds",
  "cache/rds/S17_19647_02_02_mRNA_res0.25_dims10.rds",
  "cache/rds/S17_21173_01_07_totalRNA_res0.1_dims4.rds",
  "cache/rds/S17_23707_02_01_totalRNA_res0.3_dims7.rds",
  "cache/rds/S17_30114_01_04_totalRNA_res0.15_dims12.rds",
  "cache/rds/S17_30114_01_05_mRNA_res0.1_dims5.rds",
  "cache/rds/S18_08118_02_03_mRNA_res0.3_dims7.rds",
  "cache/rds/S19_17554_02_07_mRNA_res0.1_dims3.rds",
  "cache/rds/S20_24167_01_02_mRNA_res0.3_dims8.rds",
  "cache/rds/S22_00810_05_06_mRNA_res0.2_dims4.rds",
  "cache/rds/S23_19701_01_01_mRNA_res0.3_dims12.rds",
  "cache/rds/S23_23636_02_03_mRNA_res0.2_dims3.rds"
)

sample_names = c(
  "S17_17155_01_05",
  "S17_19647_02_02",
  "S17_21173_01_07",
  "S17_23707_02_01",
  "S17_30114_01_04",
  "S17_30114_01_05",
  "S18_08118_02_03",
  "S19_17554_02_07",
  "S20_24167_01_02",
  "S22_00810_05_06",
  "S23_19701_01_01",
  "S23_23636_02_03"
)
allgenenames =  lapply(rdslist, FUN =function(pathin){
  rdsin = readRDS(pathin)
  mat <- GetAssayData(rdsin, assay = "Spatial", layer = "counts")
  out = unique(gsub('--.*', '', rownames(mat)))
  out
})
common.genes <- Reduce(union, allgenenames[c(2,6:12)])
common.genes = unique(common.genes)


rdss <- lapply(rdslist, FUN =function(pathin){
  rdsin = readRDS(pathin)
  mat <- GetAssayData(rdsin, assay = "Spatial", layer = "counts")
  newrownames <- gsub("--.*", "", rownames(mat))
  mat_reduce <- rowsum(as.matrix(mat), group = newrownames)
  mat_reduce = mat_reduce[intersect(rownames(mat_reduce),common.genes),]
  datain = CreateSeuratObject(counts = mat_reduce, meta.data = rdsin@meta.data)
})
rdss[['sc']] = data3


datain <- merge(data2, y = rdss, add.cell.ids = c('scNONtumor', sample_names, 'SCtumor'))
datain@meta.data$dataset = gsub('_HCC+.*$','',gsub('_[ACGT]+.*$','',gsub('_[0-9]+x[0-9]+$', '', colnames(datain))))
datain@meta.data$dataset = ifelse(datain@meta.data$dataset == 'scNONtumor', datain@meta.data$orig.ident, datain@meta.data$dataset)
datain@meta.data$dataset = ifelse(datain@meta.data$dataset == 'SCtumor', datain@meta.data$sample, datain@meta.data$dataset)
datain@meta.data$dataset0 = gsub('_HCC+.*$','',gsub('_[ACGT]+.*$','',gsub('_[0-9]+x[0-9]+$', '', colnames(datain))))
datain@meta.data$dataset0 = gsub('.*_.*','spatialglyco',datain@meta.data$dataset0)
datain@images <- list()
datain = subset(x = datain, subset = nCount_RNA >= 1000)
datain@meta.data$old_clusters = ifelse(is.na(datain@meta.data$seurat_clusters), datain@meta.data$res.3, datain@meta.data$seurat_clusters)




########################### saveRDS(datain,'cache/scANDspatial_count.rds') #not saved this intermediate result
### datain = readRDS('cache/scANDspatial_count.rds')
#Section 2, do SCT to seurat object
datain <- JoinLayers(object = datain, assay = "RNA")
datain = CreateSeuratObject(counts = GetAssayData(datain,assay = 'RNA',layer = 'counts'), meta.data = datain@meta.data)
datain[["RNA"]] <- split(datain[["RNA"]], f = datain$dataset)
datain <- SCTransform(datain, assay = 'RNA', verbose = FALSE)
datain <- RunPCA(datain, assay = "SCT", npcs = 50, verbose = FALSE)
ElbowPlot(datain, ndims = 50)
datain <- FindNeighbors(datain, reduction = "pca", dims = 1:20)
datain <- FindClusters(datain, resolution = 1)
#datain <- RunUMAP(datain, reduction = "pca", dims = 1:25)
datain <- RunUMAP(datain, dims = 1:25, reduction = "pca", n.neighbors = 10, min.dist = 0.03, repulsion.strength = 3)
DimPlot(datain, label = TRUE)
DimPlot(datain, group.by = 'dataset', label = TRUE)


########################### #saveRDS(datain,'cache/scANDspatial_nojoin_SCT.rds')
#Section 3, do harmony to seurat object
set.seed(9)
colors <- c(pal_npg("nrc")(10), pal_aaas("default")(10), pal_lancet("lanonc")(9), pal_jco("default")(10), pal_nejm("default")(8))
###
datain@meta.data$dataset = gsub('_HCC+.*$','',gsub('_[ACGT]+.*$','',gsub('_[0-9]+x[0-9]+$', '', colnames(datain))))
datain@meta.data$dataset = ifelse(datain@meta.data$dataset == 'scNONtumor', datain@meta.data$orig.ident, datain@meta.data$dataset)
###
datain@meta.data$dataset0 = gsub('_HCC+.*$','',gsub('_[ACGT]+.*$','',gsub('_[0-9]+x[0-9]+$', '', colnames(datain))))
datain@meta.data$dataset0 = gsub('.*_.*','spatialglyco',datain@meta.data$dataset0)
###
datain@meta.data$dataset_alldivide = gsub('_HCC+.*$','',gsub('_[ACGT]+.*$','',gsub('_[0-9]+x[0-9]+$', '', colnames(datain))))
datain@meta.data$dataset_alldivide = ifelse(datain@meta.data$dataset_alldivide == 'scNONtumor', datain@meta.data$orig.ident, datain@meta.data$dataset)
datain@meta.data$dataset_alldivide = ifelse(datain@meta.data$dataset_alldivide == 'SCtumor', datain@meta.data$sample, datain@meta.data$dataset)
###
datain <- RunHarmony(datain, group.by.vars = 'dataset', dim = 1:25, max_iter = 100, reduction.use = "pca")
datain <- RunUMAP(datain, reduction = "harmony", reduction.key = "UMAP", dim=1:25, seed.use = 42)
ElbowPlot(datain, reduction = "harmony", ndims = 25)
datain <- FindNeighbors(datain, reduction="harmony", dims = 1:15)
datain <- FindClusters(datain, resolution = 0.2)

DimPlot(datain, reduction = 'umap', group.by = 'dataset_alldivide') + NoLegend()
#
umapclusters = DimPlot(datain, reduction = 'umap', cols = colors[1:21], label = F) + theme_minimal() + theme(axis.title = element_text(size = 13, face = "bold"), axis.text = element_text(size = 11), plot.title = element_text(size = 16, face = "bold", hjust = 0.5), legend.title = element_blank(), legend.text = element_text(size = 10), panel.grid = element_blank())
umapbatch = DimPlot(datain, reduction = 'umap', group.by = 'dataset0', cols = colors[1:3], label = F) + theme_minimal() + theme(axis.title = element_text(size = 13, face = "bold"), axis.text = element_text(size = 11), plot.title = element_text(size = 16, face = "bold", hjust = 0.5), legend.title = element_blank(), legend.text = element_text(size = 10), panel.grid = element_blank())

DefaultAssay(datain) = 'RNA'
datain <- NormalizeData(datain)
datain <- JoinLayers(object = datain, assay = "RNA")




# get manual_type
cluster2tumor = read.table('data/tx_cluster2tumor.txt')
datain@meta.data$dataset_alldivide_clus = paste0(datain@meta.data$dataset_alldivide, '-', datain@meta.data$old_clusters)
cluster2tumorvec = cluster2tumor[,2]
names(cluster2tumorvec) = cluster2tumor[,1]
##
manual_type = ifelse(!is.na(cluster2tumorvec[datain@meta.data$dataset_alldivide_clus]), cluster2tumorvec[datain@meta.data$dataset_alldivide_clus], datain@meta.data$dataset0)
manual_type = ifelse(manual_type == 'scNONtumor', datain@meta.data$Disease.status, manual_type)
sc_tumor_normal = ifelse(grepl('N$',datain@meta.data$sample), 'scNormal', 'scTumor')
manual_type = ifelse(manual_type == 'SCtumor', sc_tumor_normal, manual_type)
datain@meta.data$manual_type = manual_type
saveRDS(datain, file = "cache/scANDspatial_join_LOGNORandSCT_harmony.rds")
