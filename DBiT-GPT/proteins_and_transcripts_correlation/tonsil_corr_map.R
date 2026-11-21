suppressMessages({library(Seurat);
  library(data.table);
  library(ggplot2)});
options(warn = -1)

name <- "tonsil"; main <- "Tonsil, Spatial-CITE-seq"
fP <- "data/public_data/GSE213264/GSM6578071_humantonsil_protein.tsv.gz";
fG <- "data/public_data/GSE213264/GSM6578062_humantonsil_RNA.tsv.gz"

# loading data
rd <- \(f) { d <- if (grepl("gz$", f)) fread(cmd = paste("gzip -dc", shQuote(f))) else fread(f); m <- as.matrix(d[, -1]); rownames(m) <- d[[1]]; m }
P <- rd(fP)
G <- rd(fG)

# 2. protein to gens
bl  <- read.csv("data/antibody_gene_table.csv")
map <- data.frame(protein = make.unique(sub("^human_mouse\\.", "", sub("\\.[ACGT]{10,}$", "", colnames(P)))), barcode = sub("^.*\\.", "", colnames(P)))
map$gene <- bl$Gene.Name[match(map$barcode, bl$Barcode)]; map$gene[map$gene == ""] <- NA
map[is.na(map[,3]),1] <- "unmapped"
map[is.na(map[,3]),3] <- "unmapped"

colnames(P) <- map$protein
G <- t(rowsum(t(G), sub("__.*", "", colnames(G))))     
colnames(G) <- sub("^HLA\\.", "HLA-", colnames(G))                                      
s <- intersect(rownames(P), rownames(G)); P <- P[s, ]; G <- G[s, ]
ok <- rowSums(G) > 0 & rowSums(P) > 0; P <- P[ok, ]; G <- G[ok, ]
P <- P[, colnames(P) != "unmapped"]



# remove strips

xy <- matrix(as.integer(unlist(strsplit(rownames(G), "x"))), ncol = 2, byrow = TRUE)
z  <- \(v, k) { 
  m <- tapply(v, k, median); abs(m - median(m)) / mad(m)
}
sl <- \(k) { a <- pmax(z(log10(rowSums(G)), k), z(log10(rowSums(P)), k))
as.integer(names(a)[a > 1.5])
}

bx <- sl(xy[, 1])
by <- sl(xy[, 2])
st <- xy[, 1] %in% bx | xy[, 2] %in% by


Pn <- P[!st, ]
G <- G[!st, ]
depth <- rowSums(G)
sets <- split(map$gene, map$protein)
sets <- lapply(sets[names(sets) %in% colnames(Pn)], 
               \(g) { g <- unique(unlist(strsplit(g, ";")));
               g[g %in% colnames(G)] })

sets <- sets[lengths(sets) > 0]
GP <- sapply(sets, \(g) rowSums(G[, g, drop = FALSE]))

#ps <- colnames(GP)[colSums(GP) > 0] 
ps <- colnames(GP)[colSums(GP) >= 80]
# normalization
lg  <- \(m) log1p(m / pmax(rowSums(m), 1) * 1e4)
clr <- \(m) log1p(m / exp(rowMeans(log1p(m))))
Gc <- lg(G)
Pc <- clr(Pn)
Rc <- log1p(GP[, ps] / depth * 1e4)

# clustering
o <- CreateSeuratObject(t(round(exp(Gc))))
o[["RNA"]]$data <- as(t(Gc), "dgCMatrix")
VariableFeatures(o) <- names(sort(apply(Gc, 2, var), decreasing = TRUE))[1:2000]
o <- ScaleData(o, verbose = FALSE)
o = RunPCA(o, npcs = 20, verbose = FALSE)
o = FindNeighbors(o, dims = 1:20, verbose = FALSE)
o = FindClusters(o, resolution = 2, verbose = FALSE)
f <- o$seurat_clusters


cm <- \(M) rowsum(M, f) / as.vector(table(f))
#R <- cm(Rc); Pm <- cm(Pc[, colnames(Rc)])
R <- log1p(rowsum(GP[, ps], f) / as.vector(rowsum(depth, f)) * 1e4); Pm <- clr(rowsum(Pn, f))[, colnames(R)]   # pseudobulk


# heatmap





C <- cor(R, Pm, method = "spearman")
#pn <- colnames(C); o <- order(toupper(sub("[0-9].*", "", pn)), suppressWarnings(as.numeric(sub("^[^0-9]*([0-9]+).*", "\\1", pn))), toupper(pn)); C <- C[o, o]
o <- hclust(as.dist(1 - (C + t(C)) / 2), "average")$order
C <- C[o, o]
genes <- sapply(sets[ps], \(g) if (length(g) > 3) paste0(g[1], " +", length(g) - 1) else paste(g, collapse = "+"))[o]   # 行名：基因名

n <- nrow(C); lim <- 1; fs <- min(8, 800 / n)
L <- data.frame(i = as.vector(row(C)), j = as.vector(col(C)), rho = as.vector(C)); L <- L[L$i <= L$j, ]
H <- L[L$i == L$j & L$rho >= .5, ]; H$lab <- colnames(C)[H$j] 
p <- ggplot(L, aes(j, i, fill = pmax(pmin(rho, lim), -lim))) + geom_tile(color = "white", linewidth = .05) +
  geom_tile(data = H, fill = NA, color = "black", linewidth = .5) +
  geom_text(data = H, aes(x = j - .9, label = lab), hjust = 1, size = fs * .45, fontface = "bold") +
  coord_fixed(expand = FALSE, clip = "off") +
  scale_y_reverse(breaks = 1:n, labels = genes, position = "right") + scale_x_continuous(breaks = 1:n, labels = colnames(C), position = "top") +
  scale_fill_gradientn(colours = c("#2166AC", "white", "white", "#B2182B"), values = scales::rescale(c(-lim, 0, .5, lim)), limits = c(-lim, lim), breaks = c(-1, -.5, 0, .5, 1),
                       labels = \(x) sprintf("%.2f", x), name = "Spearman rho") +
  labs(x = "protein", y = "mRNA", title = main, caption = "black box: matched protein-mRNA pair with Spearman rho >= 0.5") + theme_minimal(base_size = 13) +
  theme(panel.grid = element_blank(), axis.text.y = element_text(size = fs), axis.text.x.top = element_text(size = fs, angle = 90, hjust = 0, vjust = .5),
        legend.position = "inside", legend.position.inside = c(.15, .2), legend.key.height = unit(1.2, "cm"),
        plot.margin = margin(5, 5, 5, 90), plot.title = element_text(face = "bold"))
ggsave(paste0(name, "_corr_map.pdf"), p, width = 15, height = 14.5, bg = "white")
