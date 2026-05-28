# CODEX-GP analysis functions

## Table of contents

- [Data model](#data-model)
- [Section 1 — Marker and label utilities](#section-1-marker-and-label-utilities)
- [Section 2 — Intensity preprocessing and normalization](#section-2-intensity-preprocessing-and-normalization)
- [Section 3 — TMA core isolation from whole-slide cell tables](#section-3-tma-core-isolation-from-whole-slide-cell-tables)
- [Section 4 — Segmentation mask to single-cell intensity table](#section-4-segmentation-mask-to-single-cell-intensity-table)
- [Section 5 — Clustering helpers](#section-5-clustering-helpers)
- [Section 6 — Colour palettes for cross-modality cluster display](#section-6-colour-palettes-for-cross-modality-cluster-display)
- [Section 7 — Cross-modality cluster alignment and granularity agreement](#section-7-cross-modality-cluster-alignment-and-granularity-agreement)
- [Section 8 — Per-marker contribution to spatial phenotypes](#section-8-per-marker-contribution-to-spatial-phenotypes)
- [Section 9 — Spatial proximity interactome](#section-9-spatial-proximity-interactome)
- [Section 10 — IHC / CODEX co-registration and validation](#section-10-ihc-codex-co-registration-and-validation)
- [Section 11 — Subcellular distribution and conditional VAE](#section-11-subcellular-distribution-and-conditional-vae)
- [Section 12 — Pseudo-bulk glycan-class profiles by disease](#section-12-pseudo-bulk-glycan-class-profiles-by-disease)
- [Section 13 — Core-level feature engineering and multimodal classification](#section-13-core-level-feature-engineering-and-multimodal-classification)
- [Section 14 — Glycan signature metrics across disease and cell type](#section-14-glycan-signature-metrics-across-disease-and-cell-type)
- [Section 15 — PCA covariate-adjusted disease / stage associations](#section-15-pca-covariate-adjusted-disease-stage-associations)
- [Figure-to-function map](#figure-to-function-map)
- [Section 16 — Additional utilities](#section-16-additional-utilities)
- [Data schema note](#data-schema-note)

`codex_gp_analysis.py` collects the project-specific routines behind the
CODEX-GP (multiplexed lectin + antibody immunofluorescence) analyses in the
spatial-GPT study. It backs **Figure 4** (single-cell lectin/antibody imaging),
**Figure 5** (the multi-disease tissue-microarray cohort) and the related
supplementary panels **S13** and **S14**.

The module is definitions only. There is no plotting, no Google Drive mounting,
and no data loading at import time; the figure notebooks import these functions,
load the parquet/imaging data themselves, and do the matplotlib / plotly
rendering on top. Operations that are already standard library calls — UMAP,
silhouette / Davies–Bouldin / Calinski–Harabasz / adjusted-Rand scores, Delaunay
triangulation, mutual information — are not re-implemented; only the custom glue
lives here.

---

## Data model

Almost everything operates on a **single-cell table**: one row per segmented
cell, built upstream by the segmentation-to-table and core-isolation steps. The
canonical columns are:

| column | type | meaning |
| --- | --- | --- |
| `CellID` | int | global cell label from the segmentation mask |
| `CoreID` | int | TMA core index within a slide (nullable) |
| `Absolute_CoreID` | str | slide-unique core id (`SourceFile` + `CoreID`) |
| `SourceFile` | str | originating slide / parquet |
| `centerX`, `centerY` | float | cell centroid in pixels |
| `Area`, `Eccentricity`, `Solidity` | float | region geometry |
| `KmeansCluster` | int | unsupervised cluster id |
| `CellType` | str | manual cell-type annotation |
| `<marker>` | float | per-cell mean intensity for each lectin / antibody |

Marker columns appear in three flavours that downstream code keys off of: the
raw mean intensity (e.g. `CONA`), a per-slide batch-corrected copy
(`CONA_Global`), and a per-core baseline-subtracted z-score (`CONA_ZScore`).

A handful of routines instead take raw inputs directly: multichannel QPTIFF
channel images (2-D `float32` arrays), integer label masks from Mesmer/DeepCell
(2-D `int` arrays, pixel value *k* = cell *k*, `0` = background), or compact
per-core `(n_cells, n_markers)` design matrices.

Optional accelerators (CuPy, cuML, XGBoost, harmonypy, mahotas, torch) are
imported lazily, so the CPU-only paths import cleanly without them.
`install_dependencies(gpu=...)` returns the pip commands used to provision a
runtime.

---

## Section 1 — Marker and label utilities

Small helpers that make the rest of the module robust to inconsistent column
spellings across the many slides and parquet exports.

- **`normalize_token`** — upper-cases a marker name and strips non-alphanumerics,
  so `PHA-L`, `PHA_L` and `phal` all resolve to `PHAL`.
- **`strip_metric_suffix`** — removes a trailing processing suffix
  (`_Global`, `_ZScore`, `_MeanIntensity`, …) so the same canonical marker
  resolves regardless of which pipeline stage produced the column.
- **`classify_marker`** — labels a marker `Lectin/Glycan` or `Antibody/Protein`
  against the 30-lectin panel. Drives the colour-coding of the antibody-vs-lectin
  Spearman correlation map (**Fig. 4D**) and the marker annotations in the
  classification feature tables.
- **`choose_identifier_column`, `resolve_marker_columns`,
  `split_protein_glycan_columns`** — fuzzy-match canonical names onto real
  dataframe columns (preferring the batch-corrected `_Global` variant) and split
  the marker set into the protein and glycan panels used everywhere downstream.
- **`harmonize_pathology`** — crosswalks a free-text pathologist diagnosis to one
  of `Normal, Steatosis/FLD, Hepatitis, Fibrosis, Cirrhosis, HCC, CCA, HCC-CC`
  (or `None` for excluded lesions). Order matters: clear-cell and cholangio
  variants are caught before the generic HCC rule, and inflammatory/fibrotic
  diagnoses take precedence over steatosis modifiers. Underlies the disease
  grouping of every Figure 5 panel.

## Section 2 — Intensity preprocessing and normalization

Every CODEX clustering / correlation step uses the same conditioning recipe with
different switches thrown, so the duplicated `log1p` / `arcsinh` / z-score /
winsorize code from the original notebooks is collapsed into one entry point.

- **`preprocess_intensities`** — the single conditioning pipeline for a
  `(cells × markers)` matrix. Optional, fixed-order steps: clip negatives →
  lower-tail winsorization → arcsinh (all columns, or `"auto"` only on skewed
  columns) → `log1p` → column z-score → column min-max. The Spearman map
  (**Fig. 4D**) uses `log1p` + a core-wise z-score; the K-means clustering
  (**Fig. 4G/4H, Fig. 5**) uses winsorize + `log1p` + z-score; per-sample
  normalization adds the skew-gated arcsinh.
- **`winsorize_lower_tail`** — per-marker bottom-tail winsorization (subtract the
  lower quantile, clip negatives to zero), pulling each channel's non-specific
  autofluorescence floor to zero without touching the specific bright tail.
- **`compute_right_skew_mask`** — flags strongly right-skewed channels for the
  conditional arcsinh step.
- **`zscore_columns`** — column standardization with a variance floor.
- **`baseline_zscore_by_group`** — per-group (`Absolute_CoreID`) `log1p` + z-score
  baseline subtraction, producing the `<marker>_ZScore` columns. This is the
  conditioning behind the antibody/lectin Spearman correlation heatmap
  (**Fig. 4D**), where it floats each core's background to zero.
- **`normalize_per_sample`** — applies the full recipe independently within each
  slide so absolute staining differences between slides do not dominate the
  pooled embedding.
- **`apply_harmony_batch_correction`** — Harmony batch integration of a
  `(cells × features)` matrix; used to produce the batch-corrected `_Global`
  marker columns.

## Section 3 — TMA core isolation from whole-slide cell tables

Reconstructs individual tissue cores out of a whole-slide CODEX scan that
contains hundreds of physically separate cores plus scattered debris. This is
the `tma_isolator` data-building stage (input to Figure 5).

- **`segment_tma_cores_watershed`** — assigns each cell to a raw core id by
  rasterizing centroids into a 2-D histogram, closing the occupied mask,
  smoothing its distance transform, seeding a watershed at local maxima, and
  mapping cells back to the bin label they fall in.
- **`merge_oversplit_cores`** — repairs cores the watershed broke into adjacent
  fragments: the typical inter-core spacing is the median nearest-neighbour
  distance, any centroids closer than a fraction of that spacing are linked with
  a graph, and connected components become merged cores.
- **`clean_circular_core`** — removes satellite/speckle cells from one core with a
  DBSCAN density filter (keep the dominant cluster) followed by a robust radial
  cut at `median + k·MAD` of the core centre; drops cores below a minimum cell
  count.
- **`clean_core_edges`** — a gentler, edge-only radial trim that never runs DBSCAN,
  so sparse core centres are fully preserved; used as a final speck removal on
  already-validated cores.
- **`filter_small_cores`** — drops entire cores whose cell count is below a
  threshold before any per-core statistics are computed.

## Section 4 — Segmentation mask to single-cell intensity table

Turns a Mesmer/DeepCell label mask plus QPTIFF channels into the canonical
single-cell table. This is the `segmentation_to_table` data-building stage.

- **`stitch_tiled_label_mask`** — reassembles a tiled DeepCell label stack into one
  slide-sized mask, offsetting each tile's labels by the running maximum so cell
  ids stay globally unique. Reused by the subcellular pipeline.
- **`build_tissue_mask`** — detects tissue area from a grayscale projection
  (downsample → percentile floor-fill → morphological open/close → binarize →
  hole-fill → light dilation → upscale) so background labels can be discarded.
- **`apply_tissue_mask_to_segmentation`** — zeroes segmentation labels outside the
  tissue mask.
- **`extract_morphology_features`** — per-cell `CellID`, centroid, `Area`,
  `Eccentricity`, `Solidity` via region properties (CPU, so the convex-hull–based
  solidity is available).
- **`extract_cell_mean_intensities`** — per-cell mean intensity per channel via a
  label `bincount` (sum ÷ pixel count), iterating one channel at a time so the
  full stack is never resident; optional CuPy path.
- **`clean_mask_using_cell_centers`** — keeps only mask labels confirmed by an
  exported per-cell centre table, removing artifact labels that survived
  segmentation but never produced a measured cell.

## Section 5 — Clustering helpers

- **`fit_predict_kmeans`** — K-means labels, GPU (cuML) when available else
  scikit-learn CPU. The unsupervised clustering used for cell-type and glyco-code
  partitions throughout Figures 4 and 5.
- **`choose_best_k`** — sweeps a range of *k* and returns the cluster count with
  the highest Calinski–Harabasz score (read from scikit-learn, not
  re-implemented). Sets the per-panel cluster granularity in **Fig. 4G/4H**.
- **`relabel_clusters_stably`** — renumbers cluster labels deterministically by
  descending size so figures and colour maps are reproducible between runs.

## Section 6 — Colour palettes for cross-modality cluster display

Custom colour logic that lets the figures show how lectin clusters relate to
antibody clusters.

- **`make_distinct_palette`** — a list of *n* visually distinct RGB triples
  (tab20 → Set3 → Dark2 → husl), optionally shuffled with a seed.
- **`blend_with_white` / `blend_with_black`** — lighten / darken a colour toward
  white / black by a given amount.
- **`generate_family_colors`** — a shade family around a base hue (alternating
  lighter and darker tints) so several glycan sub-clusters that map to the same
  protein parent share a recognisable colour family.

## Section 7 — Cross-modality cluster alignment and granularity agreement

The core custom logic for **Fig. 4G/4H** and **Fig. S13**: a hybrid of Hungarian
matching and spatial parent-tracing that aligns the independently-computed lectin
clusters to the antibody clusters and classifies, per cell, which modality
subdivides the other.

- **`compute_f1_overlap_matrix`** — per-pair F1 of the cluster confusion matrix, a
  size-robust label-overlap score.
- **`compute_spatial_similarity_matrix`** — cosine similarity of each cluster
  pair's spatial footprints over a coarse tile grid, so clusters occupying the
  same region of a core score highly even when labelled independently.
- **`build_alignment`** — the alignment itself. A hybrid score
  (`0.70 · F1 + 0.30 · spatial`, averaged across samples) feeds the Hungarian
  algorithm for a one-to-one `strict_match_map` (extra query clusters get fresh
  display ids) and a many-to-one `parent_map` (each query cluster's best-overlap
  reference parent), plus the per-cell display/parent label vectors.
- **`build_hungarian_color_map`** — colours query clusters by their one-to-one
  Hungarian partner; unmatched clusters draw fresh colours.
- **`build_parent_only_color_map`** — colours every query cluster with its parent's
  colour.
- **`build_hybrid_color_map`** — the hybrid colouring used in the figures: query
  clusters sharing a parent inherit successive shades of the parent colour,
  conveying both lineage and how many glycan sub-states subdivide each protein
  cluster.
- **`classify_granularity_status`** — the per-cell agreement code that produces the
  green/blue/red granularity map: `0` agreement, `1` protein subdivides glycan
  (blue), `2` glycan subdivides protein (red), with a conditional-fraction
  tie-break.
- **`summarize_alignment`** — diagnostics: parent fan-out per reference cluster and
  the list of unmatched query clusters.

## Section 8 — Per-marker contribution to spatial phenotypes

Quantifies which lectins drive cell-type versus pathology separation
(**Fig. 4F**, **Fig. S13F**).

- **`random_forest_feature_importance`** — trains a random forest to predict a
  categorical target (cell type or tissue pathology) from single-cell marker
  intensities and returns the sorted Gini importances.
- **`marker_mutual_information`** — model-free mutual-information ranking to
  complement the random forest.
- **`weighted_relative_entropy`** — cluster-size-weighted KL divergence of each
  feature's per-cluster histogram versus the global histogram; the "relative
  entropy" that colours the marker-importance bars and ranks subcellular features.
- **`cross_modality_conditional_entropy`** — per-cluster Shannon entropy of one
  partition conditioned on the other, measuring how far each modality's cluster
  is spread across the other modality's clusters.

## Section 9 — Spatial proximity interactome

Counts physical cell–cell contacts into cluster-by-cluster matrices and converts
them to enrichment over a spatial-randomness null. Backs the chord diagram
(**Fig. 4C**) and the log2-odds interactome network (**Fig. 5F**).

- **`build_contact_interaction_matrices`** — for each core a cKDTree finds every
  cell pair within a contact radius; contacts are tallied into a symmetric
  protein–protein matrix, a symmetric glycan–glycan matrix, and an asymmetric
  protein–glycan matrix.
- **`symmetric_log_odds` / `asymmetric_log_odds`** — log2 observed/expected
  enrichment under the configuration null (`deg_i · deg_j / total`, with a +1
  pseudocount), for the homotypic and heterotypic graphs respectively.
- **`build_interactome_network`** — assembles a weighted graph from one or more
  log-odds matrices, keeping only edges above a threshold and stripping
  self-loops and isolated nodes; produces the network where strongly enriched
  cluster adjacencies (the immune-evasion, T-cell-exhaustion and steato-fibrotic
  niches) are drawn.
- **`estimate_window_area`** — convex-hull (or bounding-box fallback) area of a
  cell point cloud, to normalize Ripley's statistics.
- **`compute_ripleys_l`** — variance-stabilized Ripley's `L(r) − r`; positive =
  clustered, negative = dispersed. Describes how the green/blue/red
  granularity-agreement populations are spatially distributed (**Fig. 4H**).

## Section 10 — IHC / CODEX co-registration and validation

Registers an adjacent HepPar-1 IHC section onto the post-lectin CODEX HepPar-1
channel to prove lectin staining does not block subsequent antibody binding
(**Fig. 4B**, **Fig. S13**).

- **`isolate_tissue_mask`** — boolean tissue mask from a downsampled, inverted
  grayscale image via morphology + background-aware intensity thresholding +
  small-object pruning.
- **`extract_dab_signal`** — DAB (brown chromogen) concentration map by HED
  colour-deconvolution, so the IHC signal reflects the antibody chromogen rather
  than nuclear darkness.
- **`get_otsu_threshold` / `otsu_normalize`** — Otsu thresholding and
  Otsu-floor/percentile-ceiling rescaling used throughout the comparison.
- **`create_codex_mask`** — rasterizes CODEX centroids into a filled tissue
  footprint, the registration target.
- **`get_bbox` / `pad_to_center`** — bounding box and centred zero-padding helpers
  for the alignment canvas.
- **`compute_iou`** — intersection-over-union of two tissue masks, the coarse
  rigid-alignment objective.
- **`apply_rigid_transform`** — rescale + rotate + translate the IHC section into
  CODEX coordinates.
- **`refine_registration_phase_correlation`** — sub-pixel translation refinement by
  FFT phase cross-correlation after the coarse IoU alignment.
- **`compute_overlap_metrics`** — Manders M2, Dice and Spearman between a CODEX
  channel and the IHC DAB map.
- **`differentiation_heatmap`** — the subtractive-RGB agreement map (blue =
  IHC-only, red = CODEX-only, green = concordant) shown in **Fig. S13**.

## Section 11 — Subcellular distribution and conditional VAE

Decomposes each prototype cell into compartments and radial rings, builds
relative-localization features, and trains the conditional VAE that produces
archetypal per-cell-type glycan layouts (**Fig. 4I/4J**, **Fig. S13F**).

- **`allocate_budget_proportionally`** — splits the ~1,000,000-cell global
  prototype budget across slides in proportion to size, guaranteeing every slide
  at least one cell and preserving the exact total (largest-remainder method).
- **`sample_labels_stratified_by_area`** — area-stratified subsample of cell labels
  so the left-skewed area distribution does not systematically drop the smallest
  cells.
- **`relabel_subset_to_contiguous`** — keeps the sampled labels, renumbers them
  `1..N`, and returns a `cell_id → original_cell_id` map.
- **`distance_transform_safe`** — Euclidean distance transform of a binary mask.
- **`dilate_cell_mask`** — slightly expands a cell mask (radius scaled to cell size)
  so membrane-proximal signal is not clipped before radial profiling / cVAE crops.
- **`infer_zone_and_ring_maps`** — partitions a whole-cell mask into
  nucleus / cytoplasm / membrane zones (from the distance transform) and into
  concentric radial rings (from centroid to edge); the basis of every subcellular
  feature.
- **`grouped_mean_by_label`** — label-wise mean via `bincount`, the workhorse for
  compartment / ring intensity extraction.
- **`extract_compartment_means_for_marker`** — per-cell whole-cell, nucleus,
  cytoplasm, membrane and ring means for one marker channel.
- **`compute_marker_polarity`** — off-centre displacement of a marker's
  intensity-weighted centre of mass (0 = centred/uniform, 1 = strongly polarized).
- **`compute_haralick_contrast_entropy`** — Haralick contrast and entropy of a
  cell crop (high = punctate/aggregated, low = diffuse); uses optional `mahotas`.
- **`normalize_subcellular_to_wholecell`** — divides compartment/ring means by the
  whole-cell mean so the features describe relative localization rather than
  absolute abundance.
- **`resize_and_center_to_square`, `align_single_channel_crop`,
  `align_mask_crop`** — rotate each cell so its major axis is horizontal, tightly
  crop, normalize and centre into a fixed square; produce the multi-channel glycan
  crops and the binary mask channel fed to the cVAE.
- **`ConditionalVAE`** — the conditional VAE (four conv encoder blocks 64→4,
  16-D condition embedding on the broad antibody-defined cell type, 32-D latent,
  mirrored transposed-conv decoder; binary mask concatenated at the input).
- **`cvae_loss_fn`** — mask-weighted reconstruction (cell body up-weighted vs
  background) plus a β-scaled KL term.
- **`sample_archetype`** — decodes many latent draws for one cell type and reduces
  them to one archetypal multi-channel glycan image; the stochastic reconstruction
  shown in **Fig. 4J**.
- **`find_nearest_real_exemplar_indices`** — real cells whose latent codes sit
  closest to a cell type's latent centroid, shown alongside the archetypes.

## Section 12 — Pseudo-bulk glycan-class profiles by disease

The core-level glycan-class summaries for **Fig. 5G** and the PCA loadings
(**Fig. 5M**).

- **`aggregate_core_glycan_means`** — collapses the single-cell table to one row
  per TMA core by averaging each marker across the core's cells.
- **`zscore_to_reference_group`** — z-scores core means against the mean/SD of the
  `Normal` cores, so a core reads as standard deviations from healthy baseline
  regardless of a marker's absolute intensity.
- **`compute_glycan_class_scores`** — averages the z-scored lectins within each of
  the seven glycan-binding classes (Mannose, Fucose, Sialic acid, GlcNAc,
  Galactose, GalNAc, Complex N-glycan), giving one class score per core.

## Section 13 — Core-level feature engineering and multimodal classification

Disease classification is done at the core level (**Fig. 5H**, **Fig. S14**).

- **`build_core_feature_table`** — per-core feature vectors: each marker's mean
  intensity plus the fraction of the core's cells above a global per-marker
  positivity threshold.
- **`compute_classification_metrics`** — macro/weighted one-versus-rest AUROC and
  average precision plus per-class scores from held-out fold predictions.
- **`bootstrap_augment_training`** — class-balancing bootstrap oversample of a
  training fold (to the per-class median or max), with optional feature-scaled
  jitter.
- **`fit_predict_logreg`** — elastic-net multinomial logistic regression
  (impute + scale + fit), returning probabilities and mean-absolute-coefficient
  importances.
- **`fit_predict_extratrees`** — extremely-randomized-trees classifier; its Gini
  importances back the global feature-driver bars (**Fig. S14E**).
- **`fit_predict_xgboost`** — gradient-boosted trees with an internal
  early-stopping split and automatic GPU→CPU fallback.
- **`TabularMLP`** — the two-hidden-layer feedforward classifier (batch-norm +
  ReLU + dropout), the deep-learning member of the four-architecture benchmark.

The four panels — antibody-only, lectin-only and combined — are run through these
classifiers under stratified k-fold cross-validation; the comparison shows
lectins reaching AUROCs within ~10% of antibodies and the lectin+antibody
combination performing best for CCA.

## Section 14 — Glycan signature metrics across disease and cell type

Quantifies how strongly and how coherently a glycan tracks disease progression
once cores are split by antibody-defined cell type (**Fig. 5I**).

- **`zscore_series`** — z-score a numeric series (constant series → zeros).
- **`rank_pct_within_core`** — within-core percentile rank of a marker.
- **`topk_mean`** — row-wise mean of the top-*k* values across selected columns,
  for robust multi-lectin signatures.
- **`signature_score`** — geometric-mean signature `√(top1 · top-k mean)`,
  rewarding signatures that are both peaked and broadly supported.
- **`mean_disease_spearman`** — average Spearman correlation of a glycan's
  per-disease means against disease order, a monotonic-progression score.
- **`pairwise_celltype_shape_divergence`** — mean pairwise divergence of cell-type
  progression shapes; high values mean the glycan behaves cell-type-specifically,
  low values a shared global shift.

## Section 15 — PCA covariate-adjusted disease / stage associations

Tests whether glycan-class PC scores carry disease/stage/grade signal beyond age
and sex (**Fig. 5N/5O**).

- **`build_design_matrix`** — assembles an OLS design from continuous (age) and
  dummy-coded categorical (disease, stage, grade, sex) terms with an intercept.
- **`fit_ols`** — least-squares fit returning SSE, R², residual df, AIC and BIC,
  guarding rank-deficient designs.
- **`nested_f_test`** — the incremental F-test driving the figure: fits a
  nuisance-only reduced model (age + sex) and a full model (reduced + the
  biological factor) on the same rows, and reports the partial F, its p-value, the
  partial R² and ΔR². This is how the analysis attributes most disease-specific
  glycan variation to broad global changes (PC1), largely independent of age/sex,
  while showing stage/grade carry significant explanatory power within HCC.
- **`stepwise_select_terms`** — bidirectional BIC stepwise selection of the minimal
  model best explaining each PC score.

Multiple-testing control (Benjamini–Hochberg FDR q-values, Bonferroni) is applied
by the notebook on top of the per-test p-values returned here.

---


## Section 16 — Additional utilities

These helpers are merged from the lighter `codex_gp_functions.py` module and are intentionally kept as compatibility utilities. The Claude analysis module remains the primary implementation; where an existing base function already covers the same task, the merged function is a thin wrapper or convenience API rather than a replacement.

### `_validate_2d_array`, `_mad_robust`, `_safe_standardize_cols`
Small private helpers used by the compatibility wrappers in this section.

| Input | Type | Notes |
| --- | --- | --- |
| `array` / `X` / `values` | `np.ndarray` | Numeric arrays passed to downstream utilities |
| Output | scalar or `np.ndarray` | Validated array, median absolute deviation, or column-wise standardized matrix |
| Use case | helper | Internal validation and robust summary utilities for normalization, PCA, and feature-ranking wrappers |

### `normalize_intensity_matrix`
Single-call intensity normalization dispatcher.

| Input | Type | Notes |
| --- | --- | --- |
| `intensity_matrix` | `np.ndarray` | Cell-by-marker intensity matrix |
| `method` | `str` | One of `zscore_minmax`, `log1p`, `arcsinh`, `zscore`, `corewise_zscore`, `winsorize` |
| `arcsinh_cofactor` | `float` | Cofactor for arcsinh compression |
| `winsor_limits` | `tuple[float, float]` | Lower and upper quantiles for the winsorizing mode |
| `**kwargs` | varies | `core_labels` required for `corewise_zscore` |
| Output | `np.ndarray` | Normalized matrix with the same shape as the input |
| Use case | normalization | Convenient for one-off transforms; the composable Section 2 primitives remain the preferred pipeline API |

### `corewise_zscore_normalize`
DataFrame wrapper for per-core marker normalization.

| Input | Type | Notes |
| --- | --- | --- |
| `master_df` | `pd.DataFrame` | Cell-level table |
| `marker_cols` | `list[str]` | Marker columns to normalize |
| `core_col` | `str` | Core identifier column, default `Absolute_CoreID` |
| Output | `pd.DataFrame` | Copy of the input with appended `<marker>_ZScore` columns |
| Use case | batch correction | Convenience wrapper around `baseline_zscore_by_group` when working directly with a pooled cell table |

### `blend_zscore`
Average global and within-group Z-scores for display-ready matrices.

| Input | Type | Notes |
| --- | --- | --- |
| `df` | `pd.DataFrame` | Cell-level table containing the marker columns |
| `marker_cols` | `list[str]` | Markers to transform |
| `group_col` | `str` | Grouping column for the within-group component |
| `clip_range` | `tuple[float, float]` | Bounds applied to the blended score |
| Output | `np.ndarray` | `(n_cells, n_markers)` blended Z-score matrix |
| Use case | heatmaps | Produces a compact matrix that preserves both global dynamic range and intra-group contrast |

### `pca_equalize`
Symmetric PCA projection for protein and glycan matrices.

| Input | Type | Notes |
| --- | --- | --- |
| `X_prot`, `X_glyc` | `np.ndarray` | Protein and glycan feature matrices |
| `n_components` | `int` | Target principal-component count per modality |
| `random_state` | `int` | PCA seed |
| Output | `tuple[np.ndarray, np.ndarray]` | PCA embeddings with matched dimensionality constraints |
| Use case | multimodal clustering | Brings both modalities to comparable latent dimensionality before cross-modality alignment |

### `align_clusters_max_overlap`
Greedy cluster-label alignment by maximum overlap.

| Input | Type | Notes |
| --- | --- | --- |
| `labels_a` | `np.ndarray` | Reference labels |
| `labels_b` | `np.ndarray` | Labels to remap |
| Output | `np.ndarray` | Remapped copy of `labels_b` in the label space of `labels_a` |
| Use case | cluster comparison | Fast alignment for exploratory comparisons when the full Section 7 alignment workflow is unnecessary |

### `assign_granularity_status_entropy`
Entropy-based agreement classifier.

| Input | Type | Notes |
| --- | --- | --- |
| `labels_a` | `np.ndarray` | Reference cluster labels |
| `labels_b_aligned` | `np.ndarray` | Already aligned comparison labels |
| `conf_mat` | `np.ndarray` | Cluster-by-cluster confusion matrix |
| Output | `np.ndarray` | Integer codes marking agreement or directional splitting |
| Use case | granularity diagnostics | Alternative to `classify_granularity_status` when only aligned labels and a confusion matrix are available |

### `build_cluster_color_map`
Assign cluster IDs to reproducible hex colours.

| Input | Type | Notes |
| --- | --- | --- |
| `cluster_ids` | array-like | Cluster labels to color |
| `palette` | `str` | Matplotlib colormap name |
| `seed` | `int`, optional | If supplied, colors are sampled randomly but reproducibly |
| Output | `dict[int, str]` | Cluster-to-color mapping |
| Use case | plotting support | Quick palette creation for exploratory cross-modality plots |

### `compute_spatial_features_per_core`
Per-core radial and local-neighborhood summaries.

| Input | Type | Notes |
| --- | --- | --- |
| `cell_df` | `pd.DataFrame` | One core's cell-level table |
| `marker_cols` | `list[str]` | Marker columns to summarize |
| `center_x_col`, `center_y_col` | `str` | Coordinate columns |
| `inner_radius_frac` | `float` | Threshold defining the inner radial compartment |
| `k_neighbors` | `int` | Number of neighbors for local autocorrelation |
| Output | `dict[str, float]` | Marker-wise `radial_delta`, `weighted_radius`, and `local_autocorr` features |
| Use case | spatial feature engineering | Converts single-cell spatial layouts into compact per-core descriptors for modeling or ranking |

### `build_spatial_contact_graph`
Lightweight contact-matrix builder with explicit cluster indexing.

| Input | Type | Notes |
| --- | --- | --- |
| `df` | `pd.DataFrame` | Cell-level table with coordinates, clusters, and core IDs |
| `radius` | `float` | Contact radius in pixel units |
| `protein_cluster_col`, `glycan_cluster_col` | `str` | Cluster-label columns |
| `core_col` | `str` | Core identifier column |
| `k_prot`, `k_glyc` | `int`, optional | Explicit output matrix dimensions |
| Output | `tuple[np.ndarray, np.ndarray, np.ndarray]` | Protein-protein, glycan-glycan, and cross-modality observed contact matrices |
| Use case | interactome prototyping | Convenience API; `build_contact_interaction_matrices` in Section 9 remains the primary figure-facing implementation |

### `compute_spatial_log_odds`
Mode-dispatch wrapper for contact-enrichment matrices.

| Input | Type | Notes |
| --- | --- | --- |
| `obs_matrix` | `np.ndarray` | Observed contact count matrix |
| `mode` | `str` | `symmetric` or `asymmetric` |
| Output | `np.ndarray` | Log-odds enrichment matrix |
| Use case | interactome scoring | Thin wrapper that forwards to `symmetric_log_odds` or `asymmetric_log_odds` |

### `compute_rf_and_mi_importance`
Dual-target feature ranking with random forests and mutual information.

| Input | Type | Notes |
| --- | --- | --- |
| `X` | `np.ndarray` | Feature matrix |
| `y_celltype`, `y_pathology` | `np.ndarray` | Target label vectors |
| `feature_names` | `list[str]` | Names aligned to feature columns |
| `n_estimators`, `max_depth`, `random_state`, `n_jobs` | scalar | Random-forest settings |
| Output | `dict[str, dict[str, float]]` | Per-feature RF and MI scores for both targets |
| Use case | feature ranking | Summarizes feature relevance jointly for cell identity and pathology prediction |

### `build_core_feature_matrix`
Distribution-only aggregation from cells to cores.

| Input | Type | Notes |
| --- | --- | --- |
| `cell_df` | `pd.DataFrame` | Cell-level table |
| `marker_cols` | `list[str]` | Marker columns to aggregate |
| `core_col` | `str` | Core identifier column |
| `stats` | `tuple[str, ...]` | Any of `mean`, `median`, `std`, `q90`, `iqr` |
| Output | `pd.DataFrame` | One row per core, one column per marker-statistic combination |
| Use case | feature engineering | Simpler companion to `build_core_feature_table`, which also computes positive-cell fractions |

### `fit_xgb_classifier`
Compatibility wrapper for XGBoost prediction.

| Input | Type | Notes |
| --- | --- | --- |
| `X_train`, `y_train`, `X_test` | arrays | Training data, labels, and held-out features |
| `feature_names` | `list[str]` | Feature names |
| `n_classes` | `int` | Number of target classes |
| `seed`, `use_gpu` | scalar | Wrapper settings mirrored from the donor version |
| Output | `tuple[np.ndarray, pd.DataFrame]` | Predicted class probabilities and feature-importance table |
| Use case | classification | Retains the donor calling convention while delegating to `fit_predict_xgboost` from Section 13 |

### `stratify_cores_by_agreement`
Quantile-based tier assignment for core-level agreement scores.

| Input | Type | Notes |
| --- | --- | --- |
| `metrics_df` | `pd.DataFrame` | Core-level summary table |
| `agreement_col` | `str` | Continuous agreement metric |
| `n_tiers` | `int` | Number of bins |
| `labels` | `list[str]`, optional | Tier labels |
| Output | `pd.DataFrame` | Copy of the input with a categorical `Tier` column |
| Use case | cohort stratification | Useful for splitting cores into low / medium / high agreement tiers before downstream comparisons |

### `aggregate_pathology_to_group`
Broad-grouping dispatcher for raw diagnosis strings.

| Input | Type | Notes |
| --- | --- | --- |
| `diagnosis_str` | `str` | Raw pathology text |
| `scheme` | `str` | `standard` for broad classes, `detailed` for harmonized labels |
| Output | `str` or `None` | Pathology group label |
| Use case | metadata cleanup | Wraps `harmonize_pathology` and then collapses labels into broader analysis groups |

### `sample_cells_fourth_root`
Fourth-root downsampling across strata.

| Input | Type | Notes |
| --- | --- | --- |
| `df` | `pd.DataFrame` | Cell-level table |
| `group_col` | `str` | Sampling strata column |
| `max_samples` | `int` | Largest allocated sample size |
| `random_state` | `int` | Seed for sampling and shuffling |
| Output | `pd.DataFrame` | Downsampled copy of the input |
| Use case | class balancing | Preserves representation from small groups without letting very large groups dominate |

### `pairwise_shape_divergence`
Pairwise divergence between disease- or cell-type-level deviation profiles.

| Input | Type | Notes |
| --- | --- | --- |
| `delta_mat` | `pd.DataFrame` or `np.ndarray` | Rows are profiles, columns are markers or features |
| Output | `np.ndarray` | Symmetric pairwise divergence matrix |
| Use case | profile comparison | Uses Jensen-Shannon divergence where possible and falls back to Euclidean distance on finite values |

### `harmonize_pathology_label`
Compatibility alias for pathology harmonization.

| Input | Type | Notes |
| --- | --- | --- |
| `dx` | `str` | Raw diagnosis string |
| Output | `str` or `None` | Harmonized study label |
| Use case | backward compatibility | Mirrors older notebooks that imported `harmonize_pathology_label` instead of `harmonize_pathology` |

## Figure-to-function map

| Figure / panel | Functions |
| --- | --- |
| 4B (IHC↔CODEX QC) | `isolate_tissue_mask`, `extract_dab_signal`, `create_codex_mask`, `get_bbox`, `pad_to_center`, `compute_iou`, `apply_rigid_transform`, `refine_registration_phase_correlation`, `compute_overlap_metrics` |
| 4C (chord / density) | `build_contact_interaction_matrices`, `symmetric_log_odds`, `build_interactome_network` |
| 4D (marker correlation) | `baseline_zscore_by_group`, `preprocess_intensities`, `classify_marker` |
| 4E (protein UMAP + heatmap) | `fit_predict_kmeans`, `zscore_series` |
| 4F (RF importance + rel. entropy) | `random_forest_feature_importance`, `marker_mutual_information`, `compute_rf_and_mi_importance`, `weighted_relative_entropy` |
| 4G/4H (granularity agreement) | `preprocess_intensities`, `choose_best_k`, `build_alignment`, `build_hybrid_color_map`, `classify_granularity_status`, `compute_ripleys_l`, `summarize_alignment` |
| 4I (subcellular localization) | `infer_zone_and_ring_maps`, `extract_compartment_means_for_marker`, `normalize_subcellular_to_wholecell` |
| 4J (cVAE archetypes) | `allocate_budget_proportionally`, `sample_labels_stratified_by_area`, `align_single_channel_crop`, `ConditionalVAE`, `cvae_loss_fn`, `sample_archetype`, `find_nearest_real_exemplar_indices` |
| 5C (Sankey) | `harmonize_pathology`, `fit_predict_kmeans` |
| 5F (interactome network) | `build_contact_interaction_matrices`, `asymmetric_log_odds`, `build_interactome_network` |
| 5G/5M (glycan-class box / PCA) | `aggregate_core_glycan_means`, `zscore_to_reference_group`, `compute_glycan_class_scores` |
| 5H, S14 (classification) | `build_core_feature_table`, `build_core_feature_matrix`, `compute_spatial_features_per_core`, `bootstrap_augment_training`, `fit_predict_logreg`, `fit_predict_extratrees`, `fit_predict_xgboost`, `fit_xgb_classifier`, `TabularMLP`, `compute_classification_metrics` |
| 5I (cell-type glycan profiles) | `signature_score`, `topk_mean`, `sample_cells_fourth_root`, `mean_disease_spearman`, `pairwise_celltype_shape_divergence`, `pairwise_shape_divergence` |
| 5N/5O (covariate-adjusted regression) | `build_design_matrix`, `fit_ols`, `nested_f_test`, `stepwise_select_terms` |
| S13 (granularity tiers / diff. heatmap) | `build_alignment`, `build_hybrid_color_map`, `classify_granularity_status`, `assign_granularity_status_entropy`, `stratify_cores_by_agreement`, `differentiation_heatmap`, `weighted_relative_entropy` |
| Data building (TMA cores) | `segment_tma_cores_watershed`, `merge_oversplit_cores`, `clean_circular_core`, `clean_core_edges`, `filter_small_cores` |
| Data building (mask → table) | `stitch_tiled_label_mask`, `build_tissue_mask`, `apply_tissue_mask_to_segmentation`, `extract_morphology_features`, `extract_cell_mean_intensities`, `clean_mask_using_cell_centers` |


## Data schema note
All cell-level tables are assumed to contain one row per segmented cell. The minimal expected columns are `centerX`, `centerY`, and one or more marker intensity columns; most workflows also rely on morphology columns such as `Area`, `Eccentricity`, and `Solidity`, plus optional grouping fields such as `CoreID`, `Absolute_CoreID`, protein cluster labels, glycan cluster labels, and harmonized pathology annotations. Core-level tables are derived by aggregating these cell-level records, with one row per TMA core or tissue region.
