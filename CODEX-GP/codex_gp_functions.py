"""
codex_gp_analysis.py
====================

Reusable analysis functions for the CODEX-GP (multiplexed lectin + antibody
immunofluorescence) arm of the spatial-GPT study. This module backs the
single-cell and tissue-microarray analyses shown in main-text Figures 4 and 5
and in supplementary Figures S13-S14.

Scope
-----
Function and class *definitions only*. There is intentionally no plotting, no
file or drive mounting, and no data loading at module scope. The figure
notebooks import these primitives and supply the data and the matplotlib /
plotly rendering on top.

Data model
----------
Most functions operate on a single-cell table -- one row per segmented cell --
that is produced upstream by the segmentation-to-table and core-isolation steps
(see ``stitch_tiled_label_mask``, ``extract_cell_mean_intensities`` and the
``segment_tma_cores_watershed`` family below). The canonical columns are:

    CellID            int    global cell label from the segmentation mask
    CoreID            int    TMA core index within a slide (nullable)
    Absolute_CoreID   str    slide-unique core identifier (SourceFile + CoreID)
    SourceFile        str    originating slide / parquet name
    centerX, centerY  float  cell centroid in pixel coordinates
    Area              float  segmented area in pixels
    Eccentricity      float  region eccentricity
    Solidity          float  region solidity
    KmeansCluster     int    unsupervised cluster id
    CellType          str    manual cell-type annotation
    <marker>          float  per-cell mean intensity for each lectin / antibody

Marker columns appear in three flavours that downstream code keys off of:
the raw mean intensity (e.g. ``CONA``), a per-slide batch-corrected copy
(``CONA_Global``), and a per-core baseline-subtracted z-score (``CONA_ZScore``).

A handful of routines instead take raw inputs: multichannel QPTIFF channel
images (2-D ``float32`` arrays), integer label masks (2-D ``int`` arrays), or
small per-core ``(n_cells, n_markers)`` design matrices.

Optional accelerators (CuPy, cuML, XGBoost, harmonypy, mahotas, torch) are
imported lazily so the module still imports cleanly on a CPU-only host.

Author: spatial-GPT analysis team
"""

from __future__ import annotations

import math
import re
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# --- scientific / imaging stack ------------------------------------------------
from scipy import ndimage as ndi
from scipy.ndimage import shift as ndi_shift, rotate as ndi_rotate, uniform_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree, ConvexHull
from scipy.stats import entropy as scipy_entropy, spearmanr
from scipy.stats import f as scipy_f

from skimage.color import rgb2hed, rgb2gray
from skimage.exposure import rescale_intensity
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import (
    closing,
    opening,
    dilation,
    disk,
    remove_small_objects,
    binary_dilation,
)
from skimage.measure import regionprops, regionprops_table
from skimage.segmentation import watershed
from skimage.transform import resize

# --- machine learning ----------------------------------------------------------
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import networkx as nx

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =============================================================================
# Optional / accelerated back-ends
# =============================================================================
# These are imported lazily because the figure pipelines run both on GPU Colab
# instances (CuPy / cuML / XGBoost) and on plain CPU workstations.

def _try_import_cupy():
    try:
        import cupy as cp  # noqa: F401
        return cp
    except Exception:
        return None


def _try_import_cuml_kmeans():
    try:
        from cuml.cluster import KMeans as cuKMeans
        return cuKMeans
    except Exception:
        return None


def _try_import_xgb():
    try:
        import xgboost as xgb
        return xgb
    except Exception:
        return None


def _try_import_harmonypy():
    try:
        import harmonypy as hm
        return hm
    except Exception:
        return None


def _try_import_mahotas():
    try:
        import mahotas
        return mahotas
    except Exception:
        return None


def install_dependencies(gpu: bool = False) -> List[str]:
    """Return the pip install commands used to provision an analysis runtime.

    The strings are returned rather than executed so that callers stay in
    control of their environment. On a GPU Colab instance the typical sequence
    is::

        for cmd in install_dependencies(gpu=True):
            subprocess.run(cmd.split(), check=True)

    GPU packages (CuPy / cuCIM / cuML) must be matched to the local CUDA
    toolkit; the commands below target the CUDA 12.x wheels used in this study.
    """
    base = [
        "pip install numpy pandas scipy scikit-image scikit-learn networkx",
        "pip install tifffile zarr imagecodecs pyarrow",
        "pip install mahotas harmonypy xgboost torch",
    ]
    if gpu:
        base += [
            "pip install cupy-cuda12x cucim-cu12 cuml-cu12 "
            "--extra-index-url=https://pypi.nvidia.com",
        ]
    return base


# =============================================================================
# 1. Marker- and label-name utilities
# =============================================================================
# CODEX panels arrive with inconsistent column spelling across slides (case,
# punctuation, and metric suffixes such as ``_Global`` / ``_MeanIntensity``).
# These helpers normalise tokens and resolve the canonical marker name to the
# physical column that actually carries the signal.

# The 30-lectin glycan panel used throughout the study (canonical spellings).
GLYCAN_PANEL: Tuple[str, ...] = (
    "CONA", "LTL", "LEL", "STL", "DSL", "MPL", "RCAI", "NPL", "Jacalin", "AAL",
    "PHAE", "WGA", "LCA", "PHAL", "VVL", "GNL", "GSLIB4", "MALI", "MALII", "PNA",
    "DBA", "PSA", "WFA", "BPL", "GSLII", "ECL", "GSLI", "SBA", "SNA", "UEAI",
)

# Lectins grouped by dominant binding specificity for pseudo-bulk class scoring.
GLYCAN_CLASS_MAP: Dict[str, List[str]] = {
    "Mannose": ["CONA", "LCA", "PSA"],
    "Fucose": ["AAL", "UEAI", "LTL"],
    "Sialic Acid": ["SNA", "MALI", "MALII"],
    "GlcNAc": ["WGA", "LEL"],
    "Galactose": ["PNA", "ECL", "BPL", "GSLI"],
    "GalNAc": ["SBA", "VVL", "DBA", "WFA", "MPL", "Jacalin"],
    "Complex N-Glyc": ["PHAE", "PHAL"],
}

_METRIC_SUFFIXES = (
    "GLOBAL", "MEANINTENSITY", "MEAN", "MEDIAN", "INTENSITY",
    "CORRECTED", "RAW", "ZSCORE", "ZSCORED",
)


def normalize_token(name: str) -> str:
    """Uppercase a marker/label string and strip all non-alphanumeric characters."""
    return re.sub(r"[^A-Z0-9]+", "", str(name).upper())


def strip_metric_suffix(col_name: str) -> str:
    """Strip a trailing metric suffix (e.g. ``_Global``) from a normalised token."""
    token = normalize_token(col_name)
    for suffix in _METRIC_SUFFIXES:
        if token.endswith(suffix) and len(token) > len(suffix) + 1:
            return token[: -len(suffix)]
    return token


def classify_marker(marker: str, glycan_panel: Sequence[str] = GLYCAN_PANEL) -> str:
    """Label a marker as a lectin/glycan probe or an antibody/protein probe."""
    return "Lectin/Glycan" if marker in glycan_panel else "Antibody/Protein"


def choose_identifier_column(
    columns: Sequence[str],
    candidates: Sequence[str],
    allow_contains: bool = True,
) -> Optional[str]:
    """Resolve a metadata column by exact normalised match, then substring match."""
    norm_to_col = {normalize_token(c): c for c in columns}
    for cand in candidates:
        norm = normalize_token(cand)
        if norm in norm_to_col:
            return norm_to_col[norm]
    if allow_contains:
        for cand in candidates:
            norm = normalize_token(cand)
            hits = [c for c in columns if norm in normalize_token(c)]
            if hits:
                return sorted(hits, key=lambda x: (len(x), x))[0]
    return None


def resolve_marker_columns(
    columns: Sequence[str],
    canonical_markers: Sequence[str],
) -> Dict[str, str]:
    """Map each canonical marker name to its best-matching physical column.

    Columns ending in ``_Global`` (the per-slide batch-corrected copy) are
    preferred, then exact matches, then any other suffixed variant. Returns a
    ``{canonical_marker: column_name}`` dict containing only resolved markers.
    """
    resolved: Dict[str, str] = {}
    for marker in canonical_markers:
        target = normalize_token(marker)
        scored: List[Tuple[int, int, str]] = []
        for col in columns:
            if strip_metric_suffix(col) == target or normalize_token(col) == target:
                norm_col = normalize_token(col)
                score = 0
                if norm_col == target + "GLOBAL":
                    score += 10
                if norm_col.endswith("GLOBAL"):
                    score += 4
                if norm_col == target:
                    score += 3
                if "CORRECTED" in norm_col:
                    score += 1
                scored.append((score, -len(col), col))
        if scored:
            resolved[marker] = sorted(scored, reverse=True)[0][2]
    return resolved


def split_protein_glycan_columns(
    columns: Sequence[str],
    glycan_panel: Sequence[str] = GLYCAN_PANEL,
    exclude_bases: Sequence[str] = (
        "Area", "Eccentricity", "Solidity", "KmeansCluster",
        "Universal_Cell_Cluster", "Tissue_State_Cluster",
        "Glyco_Cell_Cluster", "Glyco_Tissue_Cluster", "Phenotype_Cluster",
    ),
) -> Tuple[List[str], List[str]]:
    """Partition feature columns into (protein_columns, glycan_columns).

    Operates on ``*_Global`` batch-corrected marker columns and ignores
    structural / metadata bases.
    """
    glycan_tokens = {normalize_token(g) for g in glycan_panel}
    exclude_tokens = {normalize_token(b) for b in exclude_bases}
    global_cols = [c for c in columns if c.endswith("_Global")]

    glycan_cols, protein_cols = [], []
    for col in global_cols:
        base_token = normalize_token(col.replace("_Global", ""))
        if base_token in exclude_tokens:
            continue
        if base_token in glycan_tokens:
            glycan_cols.append(col)
        else:
            protein_cols.append(col)
    return protein_cols, glycan_cols


def harmonize_pathology(diagnosis: str) -> Optional[str]:
    """Collapse a free-text pathologist diagnosis onto a harmonised disease group.

    Returns one of {Normal, Steatosis/FLD, Hepatitis, Fibrosis, Cirrhosis, HCC,
    CCA, HCC-CC} or ``None`` for diagnoses that are intentionally excluded from
    the liver-disease analysis (cysts, metastases, benign tumours, etc.). Ordering
    of the checks matters: more specific / dominant diagnoses are matched first.
    """
    s = re.sub(r"\s+", " ", str(diagnosis).strip().lower())

    if "clear cell" in s:
        return "HCC-CC"
    if any(tok in s for tok in (
        "cholangiocellular carcinoma", "cholangiocarcinoma",
        "hepatocholangiocarcinoma",
        "mixed hepatocellular carcinoma and cholangiocellular carcinoma",
    )):
        return "CCA"
    if any(tok in s for tok in ("hepatocellular carcinoma", "mash-hepatocellular carcinoma")):
        return "HCC"
    if "cirrhosis" in s:
        return "Cirrhosis"
    if ("fibrosis" in s) and ("fibrous tissue and blood vessel" not in s):
        return "Fibrosis"
    if "hepatitis" in s:
        return "Hepatitis"
    if any(tok in s for tok in (
        " steatosis", "steatosis ", "nafld", "masld",
        " mash", "mash ", "fatty liver", "fatty degeneration",
    )):
        return "Steatosis/FLD"
    if "edema" in s:
        return None
    if any(tok in s for tok in (
        "normal liver tissue", "liver tissue", "cancer adjacent liver tissue",
    )):
        return "Normal"
    # Explicit non-target / metastatic / benign exclusions.
    if any(tok in s for tok in (
        "leiomyosarcoma", "metastatic adenocarcinoma", "malignant melanoma",
        "pheochromocytoma", "hemangioma", "cyst", "echinococcosis",
    )):
        return None
    return None


# =============================================================================
# 2. Intensity preprocessing & normalization
# =============================================================================
# CODEX mean-intensity values are heavy-tailed and slide-dependent. A single
# configurable transform consolidates the variants used across the figure
# pipelines (lower-tail winsorization, skew-gated arcsinh, log1p, z-score,
# min-max). Group-wise baseline subtraction and Harmony batch correction are
# provided separately because they need the cell table, not just the matrix.

def winsorize_lower_tail(X: np.ndarray, quantile: float = 0.10) -> np.ndarray:
    """Subtract the per-column lower quantile and clip negatives to zero.

    This pins per-marker background to zero (the CODEX images carry a positive
    intensity floor) without touching the upper tail that encodes real signal.
    """
    X = np.asarray(X, dtype=np.float32)
    q = np.quantile(X, quantile, axis=0).astype(np.float32)
    return np.clip(X - q[None, :], a_min=0.0, a_max=None).astype(np.float32, copy=False)


def compute_right_skew_mask(X: np.ndarray, skew_threshold: float = 2.0) -> np.ndarray:
    """Boolean mask of columns whose distribution is right-skewed beyond a threshold.

    Used to decide, per marker, whether an arcsinh compression should be applied
    before log1p (markers with a long bright tail benefit; symmetric ones do not).
    """
    X = np.asarray(X, dtype=np.float64)
    centered = X - X.mean(axis=0, keepdims=True)
    m2 = np.mean(centered ** 2, axis=0)
    m3 = np.mean(centered ** 3, axis=0)
    skewness = np.zeros(X.shape[1], dtype=np.float64)
    valid = m2 > 1e-12
    skewness[valid] = m3[valid] / np.power(m2[valid], 1.5)
    return skewness > float(skew_threshold)


def zscore_columns(X: np.ndarray) -> np.ndarray:
    """Per-column z-score with a guard against zero-variance columns."""
    X = np.asarray(X, dtype=np.float32)
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std < 1e-8] = 1.0
    return ((X - mean[None, :]) / std[None, :]).astype(np.float32, copy=False)


def preprocess_intensities(
    X: np.ndarray,
    *,
    clip_negative: bool = True,
    winsorize_lower_quantile: Optional[float] = None,
    arcsinh: bool = False,
    arcsinh_skew_threshold: float = 2.0,
    log1p: bool = False,
    zscore: bool = False,
    minmax: bool = False,
) -> np.ndarray:
    """Configurable intensity transform pipeline.

    All steps are optional and applied in a fixed, sensible order so that any
    subset reproduces a specific figure's normalization. The order is:

        1. clip negatives to zero (instrument floor / batch-correction residuals)
        2. lower-tail winsorization at ``winsorize_lower_quantile``
        3. arcsinh compression -- ``True`` applies it to every column, ``"auto"``
           restricts it to right-skewed columns selected by ``compute_right_skew_mask``
        4. log1p
        5. column z-score
        6. column min-max scaling to [0, 1]

    Reproduces the variants documented in the methods, e.g. the single-cell
    CODEX clustering uses ``winsorize_lower_quantile=0.10, log1p=True,
    zscore=True``; the per-sample normalization uses ``winsorize_lower_quantile
    =0.10, arcsinh="auto", log1p=True, zscore=True``; the segmentation-to-table
    K-means uses ``zscore=True, minmax=True``.
    """
    X = np.asarray(X, dtype=np.float32)
    if clip_negative:
        X = np.clip(X, a_min=0.0, a_max=None)

    if winsorize_lower_quantile is not None:
        X = winsorize_lower_tail(X, quantile=float(winsorize_lower_quantile))

    if arcsinh == "auto":
        skew_mask = compute_right_skew_mask(X, skew_threshold=arcsinh_skew_threshold)
        if np.any(skew_mask):
            X = X.copy()
            X[:, skew_mask] = np.arcsinh(X[:, skew_mask]).astype(np.float32)
    elif arcsinh:
        X = np.arcsinh(X).astype(np.float32)

    if log1p:
        X = np.log1p(X).astype(np.float32)

    if zscore:
        X = zscore_columns(X)

    if minmax:
        X = MinMaxScaler().fit_transform(X).astype(np.float32)

    return X.astype(np.float32, copy=False)


def baseline_zscore_by_group(
    df: pd.DataFrame,
    marker_cols: Sequence[str],
    group_col: str = "Absolute_CoreID",
    log1p: bool = True,
    suffix: str = "_ZScore",
) -> pd.DataFrame:
    """Per-group (per-core) baseline-subtracted z-score for each marker.

    For each marker the values are optionally log1p-transformed, then centered
    and scaled within each group so that per-core background sits at zero. This
    is the normalization that precedes the protein-glycan Spearman correlation
    map. New ``<marker><suffix>`` columns are appended in place and the frame is
    returned.
    """
    out = df.copy()
    grouper = out[group_col]
    for m in marker_cols:
        vals = pd.to_numeric(out[m], errors="coerce").astype(np.float32)
        if log1p:
            vals = np.log1p(vals)
        means = vals.groupby(grouper).transform("mean")
        stds = vals.groupby(grouper).transform("std").replace(0, 1)
        out[f"{m}{suffix}"] = ((vals - means) / stds).astype(np.float32)
    return out


def normalize_per_sample(
    df: pd.DataFrame,
    marker_cols: Sequence[str],
    sample_col: str = "SourceFile",
) -> np.ndarray:
    """Full per-sample CODEX normalization returned as a dense matrix.

    For every slide independently: clip negatives, lower-tail winsorize at the
    10th percentile, skew-gated arcsinh, log1p, then column z-score. Rows are
    written back in their original positions so the output aligns with ``df``.
    """
    X_out = np.zeros((len(df), len(marker_cols)), dtype=np.float32)
    positions = np.arange(len(df))
    for _, idx in df.groupby(sample_col, sort=False).groups.items():
        rows = positions[df.index.get_indexer(list(idx))]
        X = df.iloc[rows][list(marker_cols)].fillna(0).to_numpy(np.float32)
        X = preprocess_intensities(
            X,
            clip_negative=True,
            winsorize_lower_quantile=0.10,
            arcsinh="auto",
            log1p=True,
            zscore=True,
        )
        X_out[rows, :] = X
    return X_out


def apply_harmony_batch_correction(
    X: np.ndarray,
    batch_df: pd.DataFrame,
    batch_key: str = "SourceFile",
    seed: int = 42,
) -> np.ndarray:
    """Harmony batch correction wrapper that returns a cells-by-features matrix.

    Requires ``harmonypy``. The input is sanitised (NaN/inf -> 0, small positive
    offset) before correction; the corrected embedding is transposed back to
    ``(n_cells, n_features)``.
    """
    hm = _try_import_harmonypy()
    if hm is None:
        raise ImportError("harmonypy is required for batch correction.")
    X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) + 1e-5
    ho = hm.run_harmony(X.T, batch_df[[batch_key]], batch_key, random_state=seed, verbose=False)
    Z = ho.Z_corr
    out = Z.astype(np.float32) if Z.shape[1] == X.shape[1] else Z.T.astype(np.float32)
    if out.shape[0] != X.shape[0]:
        raise ValueError(f"Harmony output shape mismatch: input={X.shape}, output={out.shape}")
    return out


# =============================================================================
# 3. TMA core isolation from whole-slide cell tables
# =============================================================================
# A whole-slide CODEX scan of a tissue microarray yields one flat cell table
# spanning hundreds of cores plus debris. These routines recover per-core
# membership purely from cell centroids: a coarse watershed segmentation of the
# centroid density, a merge step that repairs cores split across the watershed,
# and two satellite-cell cleaners that trim the diffuse halo of mis-assigned
# cells around each circular core.

def segment_tma_cores_watershed(
    x: np.ndarray,
    y: np.ndarray,
    resolution: int = 1000,
    closing_radius: int = 5,
    smoothing_sigma: float = 2.0,
    peak_min_distance: int = 15,
) -> np.ndarray:
    """Assign each cell to a TMA core via watershed on the centroid density map.

    A 2-D histogram of cell centroids is binarised and morphologically closed to
    a tissue-occupancy mask. The Euclidean distance transform of that mask is
    smoothed, local maxima seed the watershed, and every cell is mapped back to
    the label of the histogram bin it falls in.

    Parameters
    ----------
    x, y : 1-D arrays of cell centroid coordinates (``centerX`` / ``centerY``).
    resolution : number of histogram bins per axis (the density grid resolution).

    Returns
    -------
    raw_core_id : ``int`` array, one entry per cell; ``0`` denotes background.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    heatmap, xedges, yedges = np.histogram2d(x, y, bins=resolution)
    mask_closed = closing(heatmap > 0, disk(closing_radius))

    distance = ndi.distance_transform_edt(mask_closed)
    distance_smoothed = gaussian(distance, sigma=smoothing_sigma)

    coords = peak_local_max(distance_smoothed, min_distance=peak_min_distance, labels=mask_closed)
    seed_mask = np.zeros(distance.shape, dtype=bool)
    seed_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(seed_mask)

    labels = watershed(-distance_smoothed, markers, mask=mask_closed)

    x_bin = np.clip(np.digitize(x, xedges) - 1, 0, labels.shape[0] - 1)
    y_bin = np.clip(np.digitize(y, yedges) - 1, 0, labels.shape[1] - 1)
    return labels[x_bin, y_bin]


def merge_oversplit_cores(
    df: pd.DataFrame,
    raw_core_col: str = "raw_core_ID",
    x_col: str = "centerX",
    y_col: str = "centerY",
    merge_fraction: float = 0.60,
) -> np.ndarray:
    """Repair single cores that the watershed split into several fragments.

    Fragment centroids are computed, the median nearest-neighbour spacing
    defines the expected core pitch, and fragment pairs closer than
    ``merge_fraction`` of that pitch are merged via connected components. Returns
    a consolidated ``final_core_ID`` array (0 = background) aligned to ``df``.
    """
    tissue = df[df[raw_core_col] > 0]
    centroids = tissue.groupby(raw_core_col)[[x_col, y_col]].mean()
    core_ids = centroids.index.values
    coords = centroids.values

    tree = cKDTree(coords)
    nn_dist = tree.query(coords, k=2)[0][:, 1]
    merge_threshold = float(np.median(nn_dist)) * merge_fraction

    graph = nx.Graph()
    graph.add_nodes_from(core_ids)
    for i, j in tree.query_pairs(r=merge_threshold):
        graph.add_edge(core_ids[i], core_ids[j])

    merge_map: Dict[int, int] = {}
    for new_id, component in enumerate(nx.connected_components(graph), start=1):
        for old_id in component:
            merge_map[old_id] = new_id

    return df[raw_core_col].map(merge_map).fillna(0).astype(int).to_numpy()


def clean_circular_core(
    core_data: pd.DataFrame,
    eps: float = 70.0,
    mad_multiplier: float = 5.0,
    min_cells: int = 100,
    x_col: str = "centerX",
    y_col: str = "centerY",
) -> pd.DataFrame:
    """Density + radial cleanup of a single TMA core.

    A DBSCAN density filter isolates the dominant cluster (dropping detached
    satellite specks), then a radial cutoff at ``median + mad_multiplier * MAD``
    from the robust centre trims the diffuse outer halo. Cores with fewer than
    ``min_cells`` are discarded (returns an empty frame). The original index is
    preserved so the result can be re-assembled with the rest of the slide.
    """
    coords = core_data[[x_col, y_col]].values
    if len(coords) < min_cells:
        return core_data.iloc[0:0]

    labels = DBSCAN(eps=eps, min_samples=10).fit(coords).labels_
    if not np.any(labels != -1):
        return core_data.iloc[0:0]

    uniq, counts = np.unique(labels[labels != -1], return_counts=True)
    main = uniq[np.argmax(counts)]

    main_coords = coords[labels == main]
    cx, cy = np.median(main_coords[:, 0]), np.median(main_coords[:, 1])
    dists = np.sqrt((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2)

    main_dists = dists[labels == main]
    mad = np.median(np.abs(main_dists - np.median(main_dists)))
    radius_limit = np.median(main_dists) + mad_multiplier * mad

    keep = (labels == main) & (dists <= radius_limit)
    return core_data[keep]


def clean_core_edges(
    core_data: pd.DataFrame,
    mad_multiplier: float = 3.5,
    min_cells: int = 100,
    x_col: str = "centerX",
    y_col: str = "centerY",
) -> pd.DataFrame:
    """Pure radial edge trimming of a single core (no density filter).

    Keeps every cell inside ``median + mad_multiplier * MAD`` of the robust
    centre, which preserves sparse core interiors while only shaving the outer
    perimeter smear. Use this when a core is genuinely sparse and DBSCAN would
    erode its centre.
    """
    coords = core_data[[x_col, y_col]].values
    if len(coords) < min_cells:
        return core_data.iloc[0:0]

    cx, cy = np.median(coords[:, 0]), np.median(coords[:, 1])
    dists = np.sqrt((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2)
    median_dist = np.median(dists)
    mad = np.median(np.abs(dists - median_dist))
    return core_data[dists <= median_dist + mad_multiplier * mad]


def filter_small_cores(
    df: pd.DataFrame,
    core_col: str = "CoreID",
    min_cells: int = 100,
) -> pd.DataFrame:
    """Drop cores (and unlabelled specks) below a minimum cell count."""
    assigned = df.dropna(subset=[core_col])
    counts = assigned[core_col].value_counts()
    keep_ids = counts[counts >= min_cells].index
    return assigned[assigned[core_col].isin(keep_ids)]


# =============================================================================
# 4. Segmentation mask -> single-cell intensity table
# =============================================================================
# DeepCell/Mesmer exports a tiled label mask; the QPTIFF carries the raw channel
# images. These routines stitch the tiles into one globally-labelled mask, clean
# it against the exported cell table and a tissue-occupancy mask, then read out
# per-cell mean intensities with bincount-based grouped reductions.

def stitch_tiled_label_mask(tiled_mask: np.ndarray) -> np.ndarray:
    """Reconstruct a ``(n_tiles, h, w)`` label mask into one 2-D label image.

    Tiles are assumed to lie on a square grid in row-major order. Labels are
    offset tile-by-tile so cell IDs remain globally unique after stitching.
    """
    if tiled_mask.ndim == 4:               # DeepCell sometimes emits (n, h, w, 1)
        tiled_mask = tiled_mask[..., 0]
    if tiled_mask.ndim != 3:
        raise ValueError(f"Expected a 3-D tiled mask, got shape={tiled_mask.shape}")

    n_tiles, tile_h, tile_w = tiled_mask.shape
    grid = int(round(math.sqrt(n_tiles)))
    if grid * grid != n_tiles:
        raise ValueError(f"Number of tiles ({n_tiles}) is not a perfect square.")

    canvas = np.zeros((grid * tile_h, grid * tile_w), dtype=np.int32)
    offset = 0
    for idx in range(n_tiles):
        row, col = idx // grid, idx % grid
        tile = tiled_mask[idx].astype(np.int64, copy=True)
        positive = tile > 0
        if positive.any():
            tile[positive] += offset
            offset = int(tile.max())
        r0, c0 = row * tile_h, col * tile_w
        canvas[r0:r0 + tile_h, c0:c0 + tile_w] = tile.astype(np.int32, copy=False)
    return canvas


def build_tissue_mask(
    projection: np.ndarray,
    downsample: int = 10,
    low_percentile: float = 0.01,
    open_close_radius: int = 10,
    binarize_threshold: float = 0.10,
    dilate_fraction: float = 0.002,
) -> np.ndarray:
    """Detect tissue from an intensity projection and return a full-size boolean mask.

    A downsampled copy is floored at its low percentile, morphologically smoothed
    (closing then opening), rescaled, binarised, hole-filled, dilated, and then
    upscaled (nearest-neighbour) back to the original projection size. Working on
    the downsampled image keeps the morphology cheap; dilating before upscaling
    avoids an expensive full-resolution structuring element.
    """
    small = projection[::downsample, ::downsample].astype(np.float32).copy()

    nonzero = np.sort(small[small != 0].ravel())
    if nonzero.size:
        k = int(round(low_percentile * len(nonzero)))
        small[small == 0] = nonzero[k] if k > 0 else nonzero[0]

    es = closing(small, disk(open_close_radius))
    disk_size = max(1, int(round(0.0025 * small.shape[0])))
    es = opening(es, disk(disk_size))
    es = rescale_intensity(es, out_range=(0, 1))

    ks = es > binarize_threshold
    ks = closing(ks, disk(disk_size))
    ks = ndi.binary_fill_holes(ks)

    dilate_radius = max(1, int(round(ks.shape[1] * dilate_fraction)))
    ks = binary_dilation(ks, footprint=disk(dilate_radius))

    return resize(ks, projection.shape, order=0, preserve_range=True, anti_aliasing=False).astype(bool)


def apply_tissue_mask_to_segmentation(
    cell_seg: np.ndarray,
    tissue_mask: np.ndarray,
) -> np.ndarray:
    """Zero out segmentation labels that fall outside the detected tissue mask."""
    out = cell_seg.copy()
    out[~tissue_mask] = 0
    return out


def extract_morphology_features(cell_seg: np.ndarray) -> pd.DataFrame:
    """Per-cell geometry from an integer label mask via region properties.

    Returns a table with ``CellID, centerX, centerY, Area, Eccentricity,
    Solidity``. Computed on the CPU because solidity (convex-hull based) is not
    reliably available in the GPU region-property back-ends.
    """
    props = regionprops_table(
        cell_seg.astype(int),
        properties=("label", "centroid", "area", "eccentricity", "solidity"),
    )
    table = pd.DataFrame(props).rename(columns={
        "label": "CellID", "centroid-0": "centerY", "centroid-1": "centerX",
        "area": "Area", "eccentricity": "Eccentricity", "solidity": "Solidity",
    })
    return table[["CellID", "centerX", "centerY", "Area", "Eccentricity", "Solidity"]]


def extract_cell_mean_intensities(
    cell_seg: np.ndarray,
    channel_images: Sequence[np.ndarray],
    cell_ids: Sequence[int],
    channel_names: Sequence[str],
    use_gpu: bool = False,
) -> pd.DataFrame:
    """Per-cell mean intensity for every channel via grouped bincounts.

    For each channel the per-label intensity sum is divided by the per-label
    pixel count -- equivalent to mean-pooling each cell's pixels but vectorised
    over the whole slide. ``use_gpu=True`` runs the reductions on CuPy when
    available. Returns a table indexed by ``cell_ids`` with one column per
    channel name.
    """
    cp = _try_import_cupy() if use_gpu else None
    use_gpu = use_gpu and cp is not None

    seg_flat = cell_seg.ravel().astype(int)
    valid = seg_flat > 0
    seg_valid = seg_flat[valid]
    max_id = int(seg_valid.max())

    if use_gpu:
        seg_gpu = cp.asarray(seg_valid)
        counts = cp.bincount(seg_gpu, minlength=max_id + 1)
        counts[counts == 0] = 1
    else:
        counts = np.bincount(seg_valid, minlength=max_id + 1)
        counts[counts == 0] = 1

    cell_ids = np.asarray(cell_ids, dtype=int)
    out = {}
    for name, img in zip(channel_names, channel_images):
        flat = img.ravel()[valid].astype(np.float32)
        if use_gpu:
            sums = cp.bincount(seg_gpu, weights=cp.asarray(flat), minlength=max_id + 1)
            means = cp.asnumpy(sums / counts)
        else:
            sums = np.bincount(seg_valid, weights=flat, minlength=max_id + 1)
            means = sums / counts
        out[name] = means[cell_ids]
    return pd.DataFrame(out)


def clean_mask_using_cell_centers(
    mask: np.ndarray,
    centers_df: pd.DataFrame,
    search_radius: int = 1,
    id_col: str = "CellID",
    x_col: str = "centerX",
    y_col: str = "centerY",
) -> np.ndarray:
    """Retain only mask labels validated by an exported per-cell table.

    A label is kept if its ``CellID`` appears in the mask at (or within
    ``search_radius`` of) the recorded centroid. If too few labels validate
    this way the function falls back to intersecting the table's IDs with the
    labels actually present in the mask. Removes artefact labels that survived
    raw segmentation but never produced a valid cell row.
    """
    yy = np.rint(centers_df[y_col].to_numpy(np.float32)).astype(np.int64)
    xx = np.rint(centers_df[x_col].to_numpy(np.float32)).astype(np.int64)
    ids = centers_df[id_col].to_numpy(np.int64)

    in_bounds = (
        (yy >= 0) & (yy < mask.shape[0]) &
        (xx >= 0) & (xx < mask.shape[1]) & (ids > 0)
    )
    yy, xx, ids = yy[in_bounds], xx[in_bounds], ids[in_bounds]

    validated: List[int] = []
    if ids.size:
        center_labels = mask[yy, xx]
        direct = center_labels == ids
        validated.extend(ids[direct].tolist())
        for k in np.flatnonzero(~direct):
            y0, y1 = max(0, yy[k] - search_radius), min(mask.shape[0], yy[k] + search_radius + 1)
            x0, x1 = max(0, xx[k] - search_radius), min(mask.shape[1], xx[k] + search_radius + 1)
            if np.any(mask[y0:y1, x0:x1] == ids[k]):
                validated.append(int(ids[k]))
    validated = np.unique(np.asarray(validated, dtype=np.int64))

    all_ids = np.unique(ids)
    if validated.size < max(25, int(0.50 * len(all_ids))):
        present = np.flatnonzero(np.bincount(mask.ravel())[1:]) + 1
        validated = np.intersect1d(all_ids, present.astype(np.int64))

    if validated.size == 0:
        return np.zeros_like(mask, dtype=np.int32)

    lut = np.zeros(int(mask.max()) + 1, dtype=np.uint8)
    lut[validated] = 1
    return np.where(lut[mask] > 0, mask, 0).astype(np.int32, copy=False)


# =============================================================================
# 5. Clustering helpers
# =============================================================================
# Thin wrappers around K-means used for the per-modality clustering. UMAP,
# silhouette, Davies-Bouldin, Calinski-Harabasz and ARI are taken directly from
# their library implementations and are not re-wrapped here.

def fit_predict_kmeans(
    X: np.ndarray,
    k: int,
    use_gpu: bool = False,
    seed: int = 42,
    n_init: int = 3,
) -> np.ndarray:
    """K-means cluster assignment, dispatched to cuML on GPU when available."""
    if use_gpu:
        cuKMeans = _try_import_cuml_kmeans()
        cp = _try_import_cupy()
        if cuKMeans is not None and cp is not None:
            return cuKMeans(n_clusters=k, random_state=seed, n_init=n_init).fit_predict(cp.asarray(X)).get()
    return KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit_predict(X)


def choose_best_k(
    X: np.ndarray,
    k_min: int,
    k_max: int,
    use_gpu: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Sweep K over ``[k_min, k_max]`` and return labels with the best CH score.

    The Calinski-Harabasz score is used as the selection criterion (cheap to
    evaluate over the sweep); the returned labels correspond to the best K.
    """
    best_score, best_labels = -np.inf, None
    for k in range(k_min, k_max + 1):
        labels = fit_predict_kmeans(X, k, use_gpu=use_gpu, seed=seed)
        score = calinski_harabasz_score(X, labels)
        if score > best_score:
            best_score, best_labels = score, labels
    return best_labels


def relabel_clusters_stably(labels: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    """Deterministically re-index cluster labels by descending size then centroid.

    K-means label ids are arbitrary across runs; this remaps them to ``0..K-1``
    ordered by population (ties broken by the leading centroid coordinates) so
    colours and indices stay stable between modalities and reruns.
    """
    labels = np.asarray(labels, dtype=int)
    X = np.asarray(X, dtype=np.float32)
    stats = []
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        centroid = tuple(np.round(X[idx].mean(axis=0)[: min(5, X.shape[1])], 6).tolist())
        stats.append((int(lab), len(idx), centroid))
    ordered = [lab for lab, _, _ in sorted(stats, key=lambda s: (-s[1], s[2]))]
    mapping = {old: new for new, old in enumerate(ordered)}
    return np.array([mapping[int(l)] for l in labels], dtype=int), mapping


# =============================================================================
# 6. Color palettes for cross-modality cluster display
# =============================================================================
# Glycan-only and combined clusterings are coloured so that shared lineage with
# the protein-only reference is visually obvious. The family-shading scheme
# tints a parent's base colour lighter/darker for each child cluster.

def make_distinct_palette(n: int, seed: Optional[int] = None) -> List[Tuple[float, float, float]]:
    """Build ``n`` visually distinct RGB colours, optionally shuffled by ``seed``.

    Concatenates several qualitative seaborn palettes (tab20, Set3, Dark2, husl)
    in that order so small cluster counts stay maximally separated. Imported
    here to keep seaborn out of the module's hard dependencies.
    """
    import seaborn as sns
    if n <= 0:
        return []
    palette: List = []
    palette += list(sns.color_palette("tab20", min(20, n)))
    if len(palette) < n:
        palette += list(sns.color_palette("Set3", min(12, n - len(palette))))
    if len(palette) < n:
        palette += list(sns.color_palette("Dark2", min(8, n - len(palette))))
    if len(palette) < n:
        palette += list(sns.color_palette("husl", n - len(palette)))
    palette = palette[:n]
    if seed is not None and len(palette) > 1:
        rng = np.random.default_rng(seed)
        palette = [palette[i] for i in rng.permutation(len(palette))]
    return [tuple(c[:3]) for c in palette]


def blend_with_white(rgb, amount: float) -> Tuple[float, float, float]:
    """Tint a colour toward white by ``amount`` in [0, 1]."""
    rgb = np.array(rgb[:3], dtype=float)
    return tuple(np.clip((1 - amount) * rgb + amount * 1.0, 0, 1))


def blend_with_black(rgb, amount: float) -> Tuple[float, float, float]:
    """Shade a colour toward black by ``amount`` in [0, 1]."""
    rgb = np.array(rgb[:3], dtype=float)
    return tuple(np.clip((1 - amount) * rgb + amount * 0.0, 0, 1))


def generate_family_colors(base_rgb, n_members: int) -> List[Tuple[float, float, float]]:
    """Derive ``n_members`` related shades from one base colour.

    The base colour is kept for the dominant child; subsequent children
    alternate between progressively lighter tints and darker shades, so a
    parent cluster's sub-clusters read as one visual family.
    """
    if n_members <= 1:
        return [tuple(base_rgb[:3])]
    colors = [tuple(base_rgb[:3])]
    for i in range(1, n_members):
        step = (i + 1) // 2
        if i % 2 == 1:
            colors.append(blend_with_white(base_rgb, min(0.24 * step, 0.68)))
        else:
            colors.append(blend_with_black(base_rgb, min(0.16 * step, 0.42)))
    return colors


# =============================================================================
# 7. Cross-modality cluster alignment & granularity agreement
# =============================================================================
# The central CODEX-GP comparison: do lectin-only clusters recover, subdivide,
# or get subdivided by antibody-only clusters? Alignment uses a hybrid score
# (per-sample F1 overlap blended with spatial-footprint cosine similarity),
# from which both a one-to-one Hungarian match and a many-to-one parent map are
# derived. The hybrid colour map and granularity status follow from that.

def compute_f1_overlap_matrix(conf: np.ndarray) -> np.ndarray:
    """F1 overlap (harmonic mean of precision and recall) for each cluster pair.

    Given a reference-by-query contingency table, returns an equally-sized
    matrix where entry (p, q) is the F1 agreement between reference cluster p
    and query cluster q. Symmetric in precision/recall so it does not favour the
    larger partition.
    """
    conf = conf.astype(np.float64, copy=False)
    row_sums = conf.sum(axis=1, keepdims=True)
    col_sums = conf.sum(axis=0, keepdims=True)
    precision = np.divide(conf, col_sums, out=np.zeros_like(conf), where=col_sums > 0)
    recall = np.divide(conf, row_sums, out=np.zeros_like(conf), where=row_sums > 0)
    return np.divide(
        2.0 * precision * recall, precision + recall,
        out=np.zeros_like(conf), where=(precision + recall) > 0,
    )


def compute_spatial_similarity_matrix(
    ref_labels: np.ndarray,
    qry_labels: np.ndarray,
    coords: np.ndarray,
    ref_k: int,
    qry_k: int,
    target_bins: int = 64,
) -> np.ndarray:
    """Cosine similarity between the spatial footprints of cluster pairs.

    Each cluster is summarised as a histogram of cell counts over a coarse
    spatial grid; entry (p, q) is the cosine similarity between reference p's and
    query q's tile-occupancy vectors. This rewards alignments where clusters not
    only share cells but occupy the same physical regions of the core.
    """
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0:
        return np.zeros((ref_k, qry_k), dtype=np.float64)

    x, y = coords[:, 0], coords[:, 1]
    if (x.max() - x.min()) <= 0 or (y.max() - y.min()) <= 0:
        return np.zeros((ref_k, qry_k), dtype=np.float64)

    n_side = int(np.clip(np.sqrt(max(16, min(target_bins, len(coords) // 5000 + 16))), 4, 16))
    x_edges = np.linspace(x.min(), x.max() + 1e-6, n_side + 1)
    y_edges = np.linspace(y.min(), y.max() + 1e-6, n_side + 1)
    x_bin = np.clip(np.searchsorted(x_edges, x, side="right") - 1, 0, n_side - 1)
    y_bin = np.clip(np.searchsorted(y_edges, y, side="right") - 1, 0, n_side - 1)
    tile_id = x_bin * n_side + y_bin
    n_tiles = n_side * n_side

    ref_tile = np.zeros((ref_k, n_tiles))
    qry_tile = np.zeros((qry_k, n_tiles))
    for p in range(ref_k):
        m = ref_labels == p
        if np.any(m):
            ref_tile[p] = np.bincount(tile_id[m], minlength=n_tiles)
    for q in range(qry_k):
        m = qry_labels == q
        if np.any(m):
            qry_tile[q] = np.bincount(tile_id[m], minlength=n_tiles)

    ref_norm = np.linalg.norm(ref_tile, axis=1)
    qry_norm = np.linalg.norm(qry_tile, axis=1)
    spatial = np.zeros((ref_k, qry_k))
    for p in range(ref_k):
        if ref_norm[p] <= 0:
            continue
        for q in range(qry_k):
            if qry_norm[q] > 0:
                spatial[p, q] = np.dot(ref_tile[p], qry_tile[q]) / (ref_norm[p] * qry_norm[q])
    return spatial


def build_alignment(
    ref_labels: np.ndarray,
    qry_labels: np.ndarray,
    ref_k: int,
    qry_k: int,
    sample_ids: Optional[np.ndarray] = None,
    coords: Optional[np.ndarray] = None,
    proportional_weight: float = 0.70,
    spatial_weight: float = 0.30,
) -> Dict:
    """Align a query clustering (glycan/combined) to a reference (protein).

    The hybrid score blends per-sample F1 overlap with spatial-footprint cosine
    similarity, averaged across samples. From it we derive:

    * ``strict_match_map`` -- the one-to-one Hungarian assignment of query
      clusters to reference clusters (unmatched query clusters receive fresh
      display ids beyond ``ref_k``);
    * ``parent_map`` -- each query cluster's best-overlap reference parent
      (many-to-one), used for parent-tracing colour inheritance;
    * the per-cell ``strict_display_labels`` and ``parent_labels``.

    This is the alignment behind the granularity-agreement maps and the hybrid
    cluster colouring.
    """
    ref_labels = np.asarray(ref_labels, dtype=int)
    qry_labels = np.asarray(qry_labels, dtype=int)
    full_k = max(ref_k, qry_k)
    conf = confusion_matrix(ref_labels, qry_labels, labels=np.arange(full_k))[:ref_k, :qry_k].astype(np.int64)

    if sample_ids is None:
        sample_ids = np.zeros(len(ref_labels), dtype=object)
    else:
        sample_ids = np.asarray(sample_ids)
    if coords is not None:
        coords = np.asarray(coords, dtype=np.float32)

    per_sample = []
    for s in pd.unique(sample_ids):
        m = sample_ids == s
        if not np.any(m):
            continue
        conf_s = confusion_matrix(ref_labels[m], qry_labels[m], labels=np.arange(full_k))[:ref_k, :qry_k].astype(np.float64)
        f1_s = compute_f1_overlap_matrix(conf_s)
        if coords is not None:
            spatial_s = compute_spatial_similarity_matrix(ref_labels[m], qry_labels[m], coords[m], ref_k, qry_k)
        else:
            spatial_s = np.zeros((ref_k, qry_k))
        per_sample.append(proportional_weight * f1_s + spatial_weight * spatial_s)

    hybrid = np.mean(np.stack(per_sample, 0), 0) if per_sample else compute_f1_overlap_matrix(conf.astype(np.float64))

    row_ind, col_ind = linear_sum_assignment(-hybrid)
    strict_match_map = {int(q): int(r) for r, q in zip(row_ind, col_ind)}
    parent_map = {q: int(np.argmax(hybrid[:, q])) for q in range(qry_k)}
    ref_to_primary_qry = {p: int(np.argmax(hybrid[p, :])) for p in range(ref_k)}
    qry_to_primary_ref = {q: int(np.argmax(hybrid[:, q])) for q in range(qry_k)}

    strict_display_map, next_extra = {}, ref_k
    for q in range(qry_k):
        if q in strict_match_map:
            strict_display_map[q] = strict_match_map[q]
        else:
            strict_display_map[q] = next_extra
            next_extra += 1

    return {
        "conf": conf,
        "hybrid_score": hybrid,
        "strict_match_map": strict_match_map,
        "parent_map": parent_map,
        "ref_to_primary_qry": ref_to_primary_qry,
        "qry_to_primary_ref": qry_to_primary_ref,
        "strict_display_map": strict_display_map,
        "strict_display_labels": np.array([strict_display_map[int(q)] for q in qry_labels], dtype=int),
        "parent_labels": np.array([parent_map[int(q)] for q in qry_labels], dtype=int),
        "row_sums": conf.sum(axis=1).astype(np.float64),
        "col_sums": conf.sum(axis=0).astype(np.float64),
    }


def build_hungarian_color_map(strict_match_map, base_colors, qry_k, seed) -> Dict[int, Tuple]:
    """Colour query clusters by their one-to-one Hungarian partner.

    Matched query clusters inherit the colour of their reference partner;
    unmatched clusters draw fresh distinct colours.
    """
    color_map = {}
    unmatched = [q for q in range(qry_k) if q not in strict_match_map]
    extra = iter(make_distinct_palette(max(len(unmatched), 1), seed=seed))
    for q in range(qry_k):
        color_map[q] = base_colors[strict_match_map[q]] if q in strict_match_map else next(extra)
    return color_map


def build_parent_only_color_map(parent_map, base_colors, qry_k) -> Dict[int, Tuple]:
    """Colour every query cluster by its best-overlap reference parent's colour."""
    return {q: base_colors[parent_map[q]] for q in range(qry_k)}


def build_hybrid_color_map(parent_map, conf_global, base_colors, parent_k, qry_k) -> Tuple[Dict, Dict]:
    """Family-shaded colouring: parent colour + per-child tint.

    Query clusters sharing a reference parent are sorted by overlap strength and
    assigned successive shades of that parent's base colour, so the parent and
    all of its glycan/combined children form a recognisable colour family.
    Returns ``(color_map, rank_within_parent)``.
    """
    color_map, rank_within_parent = {}, {}
    for p in range(parent_k):
        family = [q for q in range(qry_k) if parent_map[q] == p]
        family = sorted(family, key=lambda q: (conf_global[p, q], conf_global[:, q].sum()), reverse=True)
        for rank, (q, color) in enumerate(zip(family, generate_family_colors(base_colors[p], len(family)))):
            color_map[q] = color
            rank_within_parent[q] = rank
    return color_map, rank_within_parent


def classify_granularity_status(ref_labels, qry_labels, alignment) -> np.ndarray:
    """Per-cell agreement status between the two modalities.

    Codes: ``0`` = agree (each cluster is the other's primary partner),
    ``1`` = proteins subdivide glycans (reference is finer here),
    ``2`` = glycans subdivide proteins (query is finer here). Ambiguous cells
    are resolved by comparing the relative overlap fractions. These are the
    green / blue / red categories of the granularity-agreement map.
    """
    conf = alignment["conf"]
    ref_to_primary_qry = alignment["ref_to_primary_qry"]
    qry_to_primary_ref = alignment["qry_to_primary_ref"]
    row_sums, col_sums = alignment["row_sums"], alignment["col_sums"]

    ref_labels = np.asarray(ref_labels, dtype=int)
    qry_labels = np.asarray(qry_labels, dtype=int)
    status = np.zeros(len(ref_labels), dtype=np.int8)

    for i, (p, q) in enumerate(zip(ref_labels, qry_labels)):
        ref_best_q = ref_to_primary_qry[int(p)]
        qry_best_p = qry_to_primary_ref[int(q)]
        if ref_best_q == q and qry_best_p == p:
            status[i] = 0
        elif qry_best_p == p and ref_best_q != q:
            status[i] = 2
        elif ref_best_q == q and qry_best_p != p:
            status[i] = 1
        else:
            row_frac = conf[p, q] / row_sums[p] if row_sums[p] > 0 else 0.0
            col_frac = conf[p, q] / col_sums[q] if col_sums[q] > 0 else 0.0
            status[i] = 1 if row_frac >= col_frac else 2
    return status


def summarize_alignment(alignment, ref_k, qry_k) -> Tuple[pd.Series, List[int]]:
    """Diagnostic counts for an alignment: parent fan-out and unmatched clusters.

    Returns ``(parent_counts, unmatched)`` where ``parent_counts`` is how many
    query clusters map to each reference parent (>1 indicates the reference
    cluster is being subdivided) and ``unmatched`` lists query clusters with no
    one-to-one Hungarian partner.
    """
    parent_counts = (
        pd.Series(alignment["parent_map"]).value_counts()
        .reindex(range(ref_k), fill_value=0).astype(int)
    )
    unmatched = sorted([q for q in range(qry_k) if q not in alignment["strict_match_map"]])
    return parent_counts, unmatched


# =============================================================================
# 8. Per-marker contribution to spatial phenotypes
# =============================================================================
# Which lectins/proteins carry the information that separates cell types versus
# tissue pathologies? Two complementary views: Gini importance from a random
# forest trained to predict cluster membership, and information-theoretic
# measures (mutual information and a weighted KL-divergence relative entropy).

def random_forest_feature_importance(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    n_estimators: int = 100,
    max_depth: int = 12,
    seed: int = 42,
    n_jobs: int = 2,
) -> pd.DataFrame:
    """Gini feature importance from a random forest predicting cluster labels.

    Trains ``RandomForestClassifier`` to predict ``y`` (cell-type or pathology
    labels) from single-cell marker intensities ``X`` and returns a sorted
    ``Feature``/``Importance`` table. The same call is reused, with different
    ``y``, to rank markers for cell-type versus tissue-pathology classification.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=n_jobs
    )
    model.fit(X, y)
    return pd.DataFrame(
        {"Feature": list(feature_names), "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False).reset_index(drop=True)


def marker_mutual_information(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Mutual information between each (continuous) marker and a class label."""
    mi = mutual_info_classif(X, y, discrete_features=False, random_state=seed)
    return pd.DataFrame({"Feature": list(feature_names), "MutualInformation": mi})


def weighted_relative_entropy(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: Sequence[str],
    n_bins: int = 20,
    eps: float = 1e-6,
) -> pd.Series:
    """Cluster-weighted KL divergence of each feature versus its global distribution.

    For every feature, each cluster's binned distribution Q is compared to the
    pooled distribution P via KL(Q||P), and the per-cluster divergences are
    averaged weighted by cluster size. High values flag features whose
    distribution is strongly cluster-specific -- i.e. markers that add genuinely
    new discriminative information. This is the multi-class relative-entropy used
    to colour the feature-importance bars.
    """
    labels = np.asarray(labels, dtype=np.int64)
    unique_labels = np.unique(labels)
    results = {}
    for col in feature_cols:
        values = pd.to_numeric(feature_df[col], errors="coerce").to_numpy(np.float32)
        finite = np.isfinite(values)
        if finite.sum() < 64:
            results[col] = np.nan
            continue
        vals, labs = values[finite], labels[finite]
        lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals)) + 1e-6
        clipped = np.clip(vals, lo, hi)

        global_hist, bin_edges = np.histogram(clipped, bins=n_bins, range=(lo, hi))
        P = global_hist.astype(np.float64) + eps
        P /= P.sum()

        weighted_kl = 0.0
        for c in unique_labels:
            cluster_vals = clipped[labs == c]
            if cluster_vals.size < 8:
                continue
            Q = np.histogram(cluster_vals, bins=bin_edges)[0].astype(np.float64) + eps
            Q /= Q.sum()
            weighted_kl += (cluster_vals.size / clipped.size) * float(np.sum(Q * np.log(Q / P)))
        results[col] = float(weighted_kl)
    return pd.Series(results, name="relative_entropy")


def cross_modality_conditional_entropy(conf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Conditional Shannon entropy of one modality's clusters given the other's.

    From a protein-by-glycan contingency table, returns
    ``(entropy_glycan_given_protein, entropy_protein_given_glycan)`` -- the
    spread of glycan-cluster assignment within each protein cluster, and vice
    versa. Larger values mark clusters that one modality leaves heterogeneous.
    """
    conf = np.asarray(conf, dtype=np.float64)
    row_sums = conf.sum(axis=1, keepdims=True) + 1e-9
    col_sums = conf.sum(axis=0, keepdims=True) + 1e-9
    ent_glyc_given_prot = scipy_entropy(conf / row_sums, axis=1)
    ent_prot_given_glyc = scipy_entropy(conf / col_sums, axis=0)
    return ent_glyc_given_prot, ent_prot_given_glyc


# =============================================================================
# 9. Spatial proximity interactome
# =============================================================================
# Cells within a fixed contact radius are treated as physical neighbours. Their
# cluster co-occurrence is tallied into homotypic (protein-protein,
# glycan-glycan) and heterotypic (protein-glycan) matrices and converted to a
# log2 enrichment over the degree-preserving null. Ripley's L summarises the
# spatial clustering of a cell subset.

def build_contact_interaction_matrices(
    df: pd.DataFrame,
    protein_cluster_col: str,
    glycan_cluster_col: str,
    core_col: str = "Absolute_CoreID",
    x_col: str = "centerX",
    y_col: str = "centerY",
    contact_radius: float = 30.0,
    min_cells_per_core: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tally observed cluster-cluster contacts across all cores.

    Within each core a KD-tree finds every cell pair within ``contact_radius``.
    Contacts are accumulated into three observed-count matrices: protein-protein
    and glycan-glycan (both symmetric) and protein-glycan (asymmetric / cross
    modality). Returns ``(obs_protein, obs_glycan, obs_cross)``.
    """
    graph_df = df.dropna(subset=[core_col, x_col, y_col, protein_cluster_col, glycan_cluster_col]).copy()
    graph_df[protein_cluster_col] = graph_df[protein_cluster_col].astype(int)
    graph_df[glycan_cluster_col] = graph_df[glycan_cluster_col].astype(int)

    k_prot = int(graph_df[protein_cluster_col].max()) + 1
    k_glyc = int(graph_df[glycan_cluster_col].max()) + 1

    obs_prot = np.zeros((k_prot, k_prot))
    obs_glyc = np.zeros((k_glyc, k_glyc))
    obs_cross = np.zeros((k_prot, k_glyc))

    for _, core_df in graph_df.groupby(core_col):
        if len(core_df) < min_cells_per_core:
            continue
        coords = core_df[[x_col, y_col]].values
        prot = core_df[protein_cluster_col].values
        glyc = core_df[glycan_cluster_col].values

        pairs = cKDTree(coords).query_pairs(r=contact_radius)
        if not pairs:
            continue
        pairs = np.array(list(pairs))
        i_idx, j_idx = pairs[:, 0], pairs[:, 1]

        np.add.at(obs_prot, (prot[i_idx], prot[j_idx]), 1)
        np.add.at(obs_prot, (prot[j_idx], prot[i_idx]), 1)
        np.add.at(obs_glyc, (glyc[i_idx], glyc[j_idx]), 1)
        np.add.at(obs_glyc, (glyc[j_idx], glyc[i_idx]), 1)
        np.add.at(obs_cross, (prot[i_idx], glyc[j_idx]), 1)
        np.add.at(obs_cross, (prot[j_idx], glyc[i_idx]), 1)

    return obs_prot, obs_glyc, obs_cross


def symmetric_log_odds(obs_matrix: np.ndarray) -> np.ndarray:
    """Log2 enrichment for a symmetric (homotypic) contact matrix.

    Compares observed contacts to the expectation under a degree-preserving
    configuration null (``outer(degree, degree) / total``). The ``+1`` smoothing
    keeps sparse cluster pairs finite.
    """
    total = np.sum(obs_matrix)
    degree = np.sum(obs_matrix, axis=1)
    expected = np.outer(degree, degree) / total
    return np.log2((obs_matrix + 1) / (expected + 1))


def asymmetric_log_odds(obs_matrix: np.ndarray) -> np.ndarray:
    """Log2 enrichment for an asymmetric (cross-modality) contact matrix.

    Uses separate row and column marginals as the null, appropriate for the
    rectangular protein-by-glycan contact matrix.
    """
    total = np.sum(obs_matrix)
    deg_row = np.sum(obs_matrix, axis=1)
    deg_col = np.sum(obs_matrix, axis=0)
    expected = np.outer(deg_row, deg_col) / total
    return np.log2((obs_matrix + 1) / (expected + 1))


def build_interactome_network(
    log_odds_matrices: Sequence[Tuple[pd.DataFrame, bool]],
    threshold: float = 3.5,
) -> nx.Graph:
    """Assemble a network of strongly enriched cluster-cluster interactions.

    Each ``(matrix_df, is_symmetric)`` entry contributes edges for pairs whose
    log2-odds exceeds ``threshold``; edge weight is the log2-odds value. Symmetric
    matrices avoid duplicate edges, self-loops and isolated nodes are pruned.
    This is the graph behind the Figure 5F interactome.
    """
    graph = nx.Graph()
    for matrix_df, is_symmetric in log_odds_matrices:
        for src in matrix_df.index:
            for tgt in matrix_df.columns:
                weight = matrix_df.loc[src, tgt]
                if weight > threshold:
                    if is_symmetric and graph.has_edge(tgt, src):
                        continue
                    graph.add_edge(src, tgt, weight=weight)
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    graph.remove_nodes_from(list(nx.isolates(graph)))
    return graph


def estimate_window_area(coords: np.ndarray) -> float:
    """Observation-window area for a point set (convex hull, bbox fallback)."""
    coords = np.asarray(coords, dtype=float)
    if len(coords) < 3:
        return 0.0
    try:
        return float(ConvexHull(coords).volume)
    except Exception:
        w = coords[:, 0].max() - coords[:, 0].min()
        h = coords[:, 1].max() - coords[:, 1].min()
        return float(w * h)


def compute_ripleys_l(points: np.ndarray, r_bins: np.ndarray, area: float) -> np.ndarray:
    """Variance-stabilised Ripley's L(r) - r for a labelled cell subset.

    Values above zero indicate spatial clustering at radius ``r``, below zero
    indicate dispersion. Implemented with a KD-tree neighbour count for speed.
    Used to characterise whether agreement / subdivision cells are clustered or
    diffuse.
    """
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n < 3 or area <= 0:
        return np.zeros_like(r_bins, dtype=np.float32)
    density = n / area
    counts = cKDTree(points).count_neighbors(cKDTree(points), r_bins, cumulative=True) - n
    k_r = counts / (density * (n - 1))
    return (np.sqrt(np.maximum(k_r, 0) / np.pi) - r_bins).astype(np.float32)


# =============================================================================
# 10. IHC / CODEX co-registration & validation
# =============================================================================
# To confirm that lectin staining does not block subsequent antibody binding,
# adjacent HepPar-1 IHC sections are co-registered to the post-lectin CODEX
# field and the two HepPar-1 signals compared. DAB is recovered by colour
# deconvolution; agreement is scored with Manders M2, Dice and Spearman; the
# differentiation heatmap encodes IHC-only / CODEX-only / shared signal as
# subtractive RGB.

def isolate_tissue_mask(
    gray_inverted: np.ndarray,
    disksize: float = 0.1,
    threshold: float = 0.5,
    max_radius: int = 50,
) -> np.ndarray:
    """Boolean tissue mask from a downsampled, inverted grayscale image.

    Morphological closing/opening smooths the foreground, an adaptive intensity
    cutoff (blend of background mean and the 50th percentile) removes faint
    haze, small objects are pruned, the result is dilated, and the image border
    is cleared. Structuring-element radii scale with image size but are capped
    to bound memory. Expects tissue to be bright (i.e. pre-inverted).
    """
    dims = gray_inverted.shape
    mean_size = (np.mean(dims) + np.max(dims)) / 2

    es = closing(gray_inverted, disk(max(1, min(int(round(disksize * 10)), max_radius))))
    es = opening(es, disk(max(1, min(int(round(disksize * 0.1 * mean_size)), max_radius))))
    es = rescale_intensity(es, out_range=(0, 1))

    ks = es > threshold
    ks = closing(ks, disk(max(1, min(int(round(disksize * 0.5 * mean_size)), max_radius))))
    ks = ndi.binary_fill_holes(ks)

    bg = gray_inverted[~ks]
    low1 = 0.0 if bg.size == 0 else float(np.mean(bg))
    low2 = float(np.percentile(gray_inverted, 50))
    lowcutoff = 1.05 * np.mean([low2, low1])

    mask = (gray_inverted > lowcutoff) & ks
    mask = remove_small_objects(mask, min_size=2)
    mask = remove_small_objects(mask, min_size=100)
    mask = dilation(mask, disk(max(1, min(int(round(mean_size * 0.0025)), max_radius))))

    margin = 5
    mask[:margin, :] = mask[-margin:, :] = mask[:, :margin] = mask[:, -margin:] = False
    return remove_small_objects(mask, min_size=int(mask.size * 0.01))


def extract_dab_signal(rgb_img: np.ndarray) -> np.ndarray:
    """Recover the DAB (brown chromogen) channel from an RGB IHC image.

    Colour-deconvolves to the haematoxylin/eosin/DAB basis (``rgb2hed``), keeps
    the DAB channel, and robustly rescales it to [0, 1] using the 2nd-99th
    percentiles so a few dark nuclei do not dominate. Grayscale inputs are
    treated as already representing inverted stain density.
    """
    if rgb_img.ndim == 2:
        return 1.0 - (rgb_img.astype(float) / 255.0 if rgb_img.max() > 1 else rgb_img.astype(float))
    if rgb_img.dtype != float:
        denom = 65535.0 if rgb_img.max() > 255 else 255.0
        rgb_float = rgb_img.astype(float) / denom
    else:
        rgb_float = rgb_img
    dab = np.maximum(rgb2hed(rgb_float)[:, :, 2], 0)
    p_low, p_high = np.percentile(dab, (2, 99))
    if p_low >= p_high:
        return np.zeros_like(dab)
    return rescale_intensity(dab, in_range=(p_low, p_high), out_range=(0.0, 1.0))


def get_otsu_threshold(data_array: np.ndarray) -> float:
    """Otsu threshold with a guard for (near-)constant inputs."""
    if len(np.unique(data_array)) <= 1:
        return float(np.max(data_array)) + 1e-9
    return float(threshold_otsu(data_array))


def otsu_normalize(img: np.ndarray, p_high: float = 99.5) -> np.ndarray:
    """Background-subtract an image at its Otsu threshold and rescale to [0, 1]."""
    thresh = get_otsu_threshold(img)
    cleaned = np.maximum(img - thresh, 0.0)
    hi = np.percentile(cleaned, p_high)
    if hi <= 0:
        return np.zeros_like(cleaned)
    return np.clip(cleaned / hi, 0.0, 1.0)


def create_codex_mask(df: pd.DataFrame, factor: float, x_col: str = "centerX", y_col: str = "centerY") -> np.ndarray:
    """Rasterise CODEX cell centroids into a filled binary footprint mask.

    Centroids are downsampled by ``factor`` into a raster, morphologically
    closed and hole-filled to a solid tissue footprint -- the moving/target
    silhouette used to drive tissue-boundary registration.
    """
    import cv2
    x = (df[x_col].values / factor).astype(int)
    y = (df[y_col].values / factor).astype(int)
    w, h = int(np.max(x) * 1.05), int(np.max(y) * 1.05)
    mask = np.zeros((h, w), dtype=np.uint8)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    mask[y[valid], x[valid]] = 1
    ksize = max(3, int(max(h, w) * 0.02))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return ndi.binary_fill_holes(mask).astype(bool)


def get_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Tight bounding box ``(ymin, xmin, ymax, xmax)`` of a boolean mask."""
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return 0, 0, mask.shape[0], mask.shape[1]
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    return ymin, xmin, ymax + 1, xmax + 1


def pad_to_center(img: np.ndarray, canvas_h: int, canvas_w: int) -> Tuple[np.ndarray, int, int]:
    """Centre an image on a zero canvas; returns ``(canvas, top, left)`` offsets."""
    h, w = img.shape
    top, left = (canvas_h - h) // 2, (canvas_w - w) // 2
    canvas = np.zeros((canvas_h, canvas_w), dtype=img.dtype)
    canvas[top:top + h, left:left + w] = img
    return canvas, top, left


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Intersection-over-union of two boolean masks (registration objective)."""
    mask_a, mask_b = mask_a.astype(bool), mask_b.astype(bool)
    union = np.logical_or(mask_a, mask_b).sum()
    return float(np.logical_and(mask_a, mask_b).sum() / union) if union else 0.0


def apply_rigid_transform(
    image: np.ndarray,
    scale: float,
    rotation_deg: float,
    shift_yx: Tuple[float, float],
    interp_order: int = 1,
) -> np.ndarray:
    """Rescale, rotate, then translate an image (rigid-body + isotropic scale).

    The composition used to bring a rescaled IHC crop onto the CODEX field:
    resize by ``scale``, rotate by ``rotation_deg`` about the centre, then shift
    by ``(dy, dx)``. ``interp_order=0`` should be used for binary masks.
    """
    h, w = image.shape
    rescaled = resize(image, (int(round(h * scale)), int(round(w * scale))),
                      order=interp_order, preserve_range=True)
    rotated = ndi_rotate(rescaled, rotation_deg, order=interp_order, reshape=False, cval=0.0)
    return ndi_shift(rotated, shift_yx, order=interp_order, cval=0.0)


def refine_registration_phase_correlation(reference: np.ndarray, moving: np.ndarray) -> Tuple[float, float]:
    """Sub-pixel residual translation between two images via FFT phase correlation.

    After the coarse tissue-boundary (IoU) alignment, ``phase_cross_correlation``
    on the grayscale images refines the residual ``(dy, dx)`` shift. Returned as
    a tuple suitable for ``apply_rigid_transform``'s ``shift_yx``.
    """
    from skimage.registration import phase_cross_correlation
    shift_est, _, _ = phase_cross_correlation(reference, moving, upsample_factor=10)
    return float(shift_est[0]), float(shift_est[1])


def compute_overlap_metrics(
    codex_intensity: np.ndarray,
    ihc_signal: np.ndarray,
    smooth_size: int = 5,
) -> Dict[str, float]:
    """Co-localisation metrics between a registered CODEX channel and IHC DAB.

    The CODEX intensity is locally smoothed and log1p-compressed, both signals
    are Otsu-thresholded to positive masks, and three agreement scores are
    returned: Manders M2 (fraction of CODEX signal inside the IHC-positive
    region), Dice overlap of the positive masks, and the Spearman correlation of
    the two continuous signals.
    """
    ihc_signal = np.asarray(ihc_signal, dtype=np.float32).ravel()
    ihc_pos = ihc_signal > get_otsu_threshold(ihc_signal)

    smoothed = uniform_filter(np.asarray(codex_intensity, dtype=np.float32), size=smooth_size).ravel()
    m_vals = np.log1p(smoothed)
    m_clean = np.maximum(m_vals - get_otsu_threshold(m_vals), 0.0)
    m_pos = m_clean > 0

    m2 = float(np.sum(m_clean[ihc_pos]) / (np.sum(m_clean) + 1e-9))
    intersection = float((ihc_pos & m_pos).sum())
    dice = float(2 * intersection / (ihc_pos.sum() + m_pos.sum() + 1e-9))
    corr, _ = spearmanr(m_clean, ihc_signal)
    return {"Manders_M2": m2, "Dice": dice, "Spearman": float(corr)}


def differentiation_heatmap(norm_ihc: np.ndarray, norm_codex: np.ndarray) -> np.ndarray:
    """Subtractive-RGB map of IHC-only / CODEX-only / shared HepPar-1 signal.

    With both signals normalised to [0, 1], the shared component is their
    elementwise minimum and the exclusive components are the positive parts of
    their difference. Subtractive colour mixing yields: blue = IHC-only,
    red = CODEX-only, green = concordant. Returns an ``(H, W, 3)`` array in
    [0, 1]. This produces the supplementary differentiation heatmaps.
    """
    w_double = np.minimum(norm_ihc, norm_codex)
    w_ihc = np.clip(norm_ihc - norm_codex, 0, 1)
    w_codex = np.clip(norm_codex - norm_ihc, 0, 1)
    R = 1.0 - w_ihc - w_double
    G = 1.0 - w_ihc - w_codex
    B = 1.0 - w_codex - w_double
    return np.clip(np.stack([R, G, B], axis=-1), 0, 1)


# =============================================================================
# 11. Subcellular distribution & conditional VAE
# =============================================================================
# Lectins localise to nuclear, cytoplasmic, membrane or extracellular
# compartments. For a representative budget of prototype cells we infer those
# compartments from the whole-cell mask, extract relative (whole-cell-normalised)
# distribution features and texture, and train a conditional VAE on aligned
# multi-channel glycan crops to learn archetypal subcellular layouts per broad
# cell type.

# Optional torch import for the cVAE (kept lazy so the module imports on CPU-only
# hosts without torch installed).
try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:                                          # pragma: no cover
    torch = None
    _HAS_TORCH = False

    class _TorchShim:
        """Minimal stand-in so the nn.Module-derived classes still *define*.

        Instantiating them raises a clear ImportError (see their ``__init__``);
        this shim only lets the module import on hosts without PyTorch.
        """
        Module = object

    nn = _TorchShim()


# ----- prototype-cell budgeting & subsampling --------------------------------

def allocate_budget_proportionally(counts: np.ndarray, total_budget: int) -> np.ndarray:
    """Split a global prototype-cell budget across slides proportional to cell count.

    Every non-empty slide receives at least one cell, the exact total is
    preserved (largest-remainder rounding, trimming the biggest allocations if
    the min-one rule overshoots). Used to spread a fixed budget (e.g. 1,000,000
    cells) across slides for the subcellular analysis.
    """
    counts = np.asarray(counts, dtype=np.int64)
    positive = counts > 0
    if counts[positive].sum() <= total_budget:
        return counts.copy().astype(int)

    raw = counts / counts.sum() * total_budget
    base = np.minimum(np.floor(raw).astype(int), counts.astype(int))
    for idx in np.where(positive & (base == 0))[0]:
        base[idx] = 1
    base = np.minimum(base, counts.astype(int))

    remainder = int(total_budget - base.sum())
    for idx in np.argsort(-(raw - np.floor(raw))):
        if remainder <= 0:
            break
        if base[idx] < counts[idx]:
            base[idx] += 1
            remainder -= 1

    if base.sum() > total_budget:
        extra = int(base.sum() - total_budget)
        for idx in np.argsort(-base):
            if extra <= 0:
                break
            removable = min(extra, base[idx] - 1)
            base[idx] -= removable
            extra -= removable
    return base.astype(int)


def sample_labels_stratified_by_area(
    mask: np.ndarray,
    n_keep: int,
    n_bins: int = 10,
    random_state: int = 42,
) -> np.ndarray:
    """Area-stratified random subsample of cell labels from a mask.

    Cells are binned by area into ``n_bins`` quantile bins and sampled in
    proportion to bin occupancy, so neither tiny nor giant cells are
    systematically lost. Returns the retained label ids.
    """
    counts = np.bincount(mask.ravel())
    labels = np.flatnonzero(counts[1:]) + 1
    if labels.size <= n_keep:
        return labels.astype(np.int32)

    areas = counts[labels].astype(np.float64)
    rng = np.random.default_rng(random_state)
    edges = np.maximum.accumulate(np.quantile(areas, np.linspace(0, 1, n_bins + 1)))
    edges[-1] += 1e-6
    bin_ids = np.digitize(areas, edges[1:-1], right=False)
    bin_counts = np.bincount(bin_ids, minlength=n_bins)

    target = np.floor(bin_counts / bin_counts.sum() * n_keep).astype(int)
    for bin_id in np.argsort(-bin_counts)[: n_keep - target.sum()]:
        target[bin_id] += 1

    selected, leftovers = [], []
    for b in range(n_bins):
        cand = labels[bin_ids == b]
        if cand.size == 0:
            continue
        k = min(int(target[b]), cand.size)
        chosen = rng.choice(cand, size=k, replace=False)
        selected.append(chosen)
        if k < cand.size:
            leftovers.append(np.setdiff1d(cand, chosen))

    selected = np.concatenate(selected) if selected else np.array([], dtype=np.int32)
    if selected.size < n_keep and leftovers:
        pool = np.concatenate(leftovers)
        extra = rng.choice(pool, size=min(n_keep - selected.size, pool.size), replace=False)
        selected = np.concatenate([selected, extra])
    return np.unique(selected.astype(np.int32))


def relabel_subset_to_contiguous(mask: np.ndarray, keep_labels: np.ndarray) -> Tuple[np.ndarray, pd.DataFrame]:
    """Keep only ``keep_labels`` and relabel them to a contiguous ``1..N`` range.

    Returns the relabelled mask and an id-map (``cell_id`` -> ``original_cell_id``)
    so the prototype subset can be traced back to the full segmentation.
    """
    keep_labels = np.unique(np.asarray(keep_labels, dtype=np.int32))
    if keep_labels.size == 0:
        raise ValueError("No labels were selected for subsampling.")
    lut = np.zeros(int(mask.max()) + 1, dtype=np.int32)
    new_ids = np.arange(1, keep_labels.size + 1, dtype=np.int32)
    lut[keep_labels] = new_ids
    id_map = pd.DataFrame({"cell_id": new_ids, "original_cell_id": keep_labels})
    return lut[mask].astype(np.int32, copy=False), id_map


# ----- compartment inference --------------------------------------------------

def distance_transform_safe(binary_mask: np.ndarray) -> np.ndarray:
    """Euclidean distance transform of a (non-empty) binary mask."""
    return ndi.distance_transform_edt(np.asarray(binary_mask, dtype=bool))


def dilate_cell_mask(cell_mask: np.ndarray, fraction: float = 0.10, min_radius: int = 1) -> np.ndarray:
    """Lightly dilate a cell mask so membrane-proximal signal is not clipped.

    The dilation radius scales with the cell's equivalent radius (``fraction`` of
    it), recovering the thin membrane shell that under-segmentation can shave off
    before compartment inference / crop alignment.
    """
    cell_mask = np.asarray(cell_mask, dtype=bool)
    equiv_radius = math.sqrt(cell_mask.sum() / math.pi) if cell_mask.any() else 0.0
    radius = max(min_radius, int(round(fraction * equiv_radius)))
    return binary_dilation(cell_mask, footprint=disk(radius))


def infer_zone_and_ring_maps(
    cell_mask: np.ndarray,
    centroid_local: Tuple[float, float],
    membrane_width_px: int = 3,
    nucleus_fraction_of_max_dt: float = 0.45,
    min_nucleus_radius_px: float = 2.0,
    n_rings: int = 3,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Partition a whole-cell mask into nucleus / cytoplasm / membrane and radial rings.

    The membrane is the outer ``membrane_width_px`` shell (by distance
    transform), the nucleus is the innermost EDT core, and the cytoplasm is the
    remainder. Independently, ``n_rings`` concentric radial rings are defined
    from the centroid to the cell edge. Returns ``(zone_map, ring_map,
    max_radius_px)`` where the zone map encodes 1=nucleus, 2=cytoplasm,
    3=membrane and the ring map encodes 1..n_rings.
    """
    cell_mask = np.asarray(cell_mask, dtype=bool)
    if not cell_mask.any():
        raise ValueError("infer_zone_and_ring_maps received an empty cell mask.")

    dt = distance_transform_safe(cell_mask)
    max_dt = float(dt.max())
    if max_dt <= 0:
        raise ValueError("Distance transform had zero support inside the cell.")

    membrane = cell_mask & (dt <= float(membrane_width_px))
    if membrane.sum() == 0:
        membrane = cell_mask & ~ndi.binary_erosion(cell_mask, iterations=1, border_value=0)

    nuc_thresh = max(float(min_nucleus_radius_px), nucleus_fraction_of_max_dt * max_dt)
    nucleus = (cell_mask & (dt >= nuc_thresh)) & ~membrane
    if nucleus.sum() == 0:
        nucleus = (cell_mask & (dt >= 0.60 * max_dt)) & ~membrane

    cytoplasm = cell_mask & ~nucleus & ~membrane
    if cytoplasm.sum() == 0:
        cytoplasm = cell_mask & ~nucleus

    zone_map = np.zeros(cell_mask.shape, dtype=np.uint8)
    zone_map[nucleus] = 1
    zone_map[cytoplasm] = 2
    zone_map[membrane] = 3

    yy, xx = np.indices(cell_mask.shape, dtype=np.float32)
    cy, cx = centroid_local
    radial = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_radius = max(float(radial[cell_mask].max()) if cell_mask.any() else 1.0, 1e-6)
    radial_norm = np.zeros_like(radial)
    radial_norm[cell_mask] = radial[cell_mask] / max_radius

    ring_map = np.zeros(cell_mask.shape, dtype=np.uint8)
    for r in range(n_rings):
        lo, hi = r / n_rings, (r + 1) / n_rings
        if r < n_rings - 1:
            ring = cell_mask & (radial_norm >= lo) & (radial_norm < hi)
        else:
            ring = cell_mask & (radial_norm >= lo) & (radial_norm <= hi + 1e-6)
        ring_map[ring] = r + 1
    return zone_map, ring_map, max_radius


# ----- per-marker subcellular features ---------------------------------------

def grouped_mean_by_label(labels: np.ndarray, values: np.ndarray, n_labels: int) -> np.ndarray:
    """Label-wise mean of ``values`` via bincount; empty labels return NaN."""
    labels = np.asarray(labels, dtype=np.int32).ravel()
    values = np.asarray(values, dtype=np.float32).ravel()
    counts = np.bincount(labels, minlength=n_labels + 1)
    sums = np.bincount(labels, weights=values, minlength=n_labels + 1)
    means = np.full(n_labels + 1, np.nan, dtype=np.float32)
    valid = counts > 0
    means[valid] = (sums[valid] / counts[valid]).astype(np.float32)
    return means


def extract_compartment_means_for_marker(
    channel_image: np.ndarray,
    ordered_cell_ids: np.ndarray,
    support_label_map: np.ndarray,
    zone_map_global: np.ndarray,
    ring_map_global: np.ndarray,
    marker_name: str,
    n_rings: int = 3,
) -> pd.DataFrame:
    """Whole-cell / nucleus / cytoplasm / membrane / radial-ring means for one marker.

    All reductions are vectorised over the full slide by masking the flattened
    label map with the zone / ring maps and grouping with bincounts. Columns are
    named ``<marker>__wholecell_mean``, ``__nucleus_mean``, ``__cytoplasm_mean``,
    ``__membrane_mean`` and ``__ring{k}_mean``.
    """
    n_labels = int(support_label_map.max())
    valid = support_label_map > 0
    labels_flat = support_label_map[valid].astype(np.int32).ravel()
    values_flat = channel_image[valid].astype(np.float32).ravel()
    zone_flat = zone_map_global[valid].astype(np.uint8).ravel()
    ring_flat = ring_map_global[valid].astype(np.uint8).ravel()

    out = {
        f"{marker_name}__wholecell_mean": grouped_mean_by_label(labels_flat, values_flat, n_labels)[ordered_cell_ids],
        f"{marker_name}__nucleus_mean": grouped_mean_by_label(labels_flat[zone_flat == 1], values_flat[zone_flat == 1], n_labels)[ordered_cell_ids],
        f"{marker_name}__cytoplasm_mean": grouped_mean_by_label(labels_flat[zone_flat == 2], values_flat[zone_flat == 2], n_labels)[ordered_cell_ids],
        f"{marker_name}__membrane_mean": grouped_mean_by_label(labels_flat[zone_flat == 3], values_flat[zone_flat == 3], n_labels)[ordered_cell_ids],
    }
    for r in range(1, n_rings + 1):
        m = ring_flat == r
        out[f"{marker_name}__ring{r}_mean"] = grouped_mean_by_label(labels_flat[m], values_flat[m], n_labels)[ordered_cell_ids]
    return pd.DataFrame(out)


def compute_marker_polarity(
    intensity_crop: np.ndarray,
    cell_mask: np.ndarray,
    centroid_local: Tuple[float, float],
    max_radius_px: float,
    baseline_percentile: float = 5.0,
) -> float:
    """Radial offset of a marker's intensity centre-of-mass from the cell centroid.

    A per-cell baseline (the 5th percentile) is subtracted before computing the
    intensity-weighted centre of mass; its distance from the geometric centroid,
    normalised by the cell radius, quantifies how polarised the marker is within
    the cell. Returns NaN when there is no positive signal.
    """
    values = intensity_crop[cell_mask]
    if values.size == 0:
        return np.nan
    baseline = float(np.percentile(values, baseline_percentile))
    weights = np.clip(intensity_crop.astype(np.float32) - baseline, 0.0, None)[cell_mask]
    if weights.sum() <= 0:
        return np.nan
    yy, xx = np.indices(intensity_crop.shape, dtype=np.float32)
    com_y = float((yy[cell_mask] * weights).sum() / weights.sum())
    com_x = float((xx[cell_mask] * weights).sum() / weights.sum())
    cy, cx = centroid_local
    return float(np.sqrt((com_y - cy) ** 2 + (com_x - cx) ** 2) / max(max_radius_px, 1e-6))


def compute_haralick_contrast_entropy(
    intensity_crop: np.ndarray,
    cell_mask: np.ndarray,
    levels: int = 32,
) -> Tuple[float, float]:
    """Haralick contrast and entropy of a percentile-quantised cell crop.

    The crop is robustly quantised (1st-99th percentile clip) to ``levels`` gray
    levels before the GLCM is computed, so a few hot pixels cannot dominate.
    Higher contrast / entropy reflects punctate or aggregated staining; lower
    values reflect diffuse signal. Requires ``mahotas``.
    """
    mahotas = _try_import_mahotas()
    if mahotas is None:
        return np.nan, np.nan
    values = intensity_crop[cell_mask]
    if values.size < 16:
        return np.nan, np.nan
    lo, hi = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    if hi <= lo:
        quant = np.zeros_like(intensity_crop, dtype=np.uint8)
        quant[cell_mask] = 1
    else:
        scaled = np.clip((intensity_crop - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        quant = np.round(scaled * (levels - 1)).astype(np.uint8)
        quant[~cell_mask] = 0
    try:
        har = mahotas.features.haralick(quant, distance=1, ignore_zeros=True, return_mean=True)
        return float(har[1]), float(har[8])     # contrast, entropy
    except Exception:
        return np.nan, np.nan


def normalize_subcellular_to_wholecell(
    feature_df: pd.DataFrame,
    marker_names: Sequence[str],
    n_rings: int = 3,
    clip_ratio_max: float = 5.0,
) -> pd.DataFrame:
    """Convert raw compartment/ring means to whole-cell-normalised fractions.

    Each compartment and ring mean is divided by the marker's whole-cell mean so
    the resulting feature describes *where* the marker sits within the cell
    rather than its absolute abundance. Ratios are clipped to ``[0,
    clip_ratio_max]``. New ``<marker>__<compartment>_frac`` columns are returned;
    polarity and Haralick columns are passed through unchanged.
    """
    out = {}
    ratio_specs = [("nucleus_mean", "nucleus_frac"), ("cytoplasm_mean", "cytoplasm_frac"),
                   ("membrane_mean", "membrane_frac")]
    ratio_specs += [(f"ring{r}_mean", f"ring{r}_frac") for r in range(1, n_rings + 1)]

    for marker in marker_names:
        whole_col = f"{marker}__wholecell_mean"
        if whole_col not in feature_df.columns:
            continue
        denom = np.maximum(pd.to_numeric(feature_df[whole_col], errors="coerce").to_numpy(np.float32), 1e-3)
        for raw_suffix, frac_suffix in ratio_specs:
            raw_col = f"{marker}__{raw_suffix}"
            if raw_col in feature_df.columns:
                raw = pd.to_numeric(feature_df[raw_col], errors="coerce").to_numpy(np.float32)
                out[f"{marker}__{frac_suffix}"] = np.clip(raw / denom, 0.0, clip_ratio_max).astype(np.float32)
        for passthrough in ("polarity_score", "haralick_contrast", "haralick_entropy"):
            col = f"{marker}__{passthrough}"
            if col in feature_df.columns:
                out[col] = pd.to_numeric(feature_df[col], errors="coerce").astype(np.float32)
    return pd.DataFrame(out, index=feature_df.index)


# ----- aligned crops & conditional VAE ---------------------------------------

def resize_and_center_to_square(array: np.ndarray, out_size: int, order: int = 1) -> np.ndarray:
    """Resize an array into a square canvas preserving aspect ratio, then centre it."""
    array = np.asarray(array)
    if array.size == 0 or 0 in array.shape:
        return np.zeros((out_size, out_size), dtype=np.float32)
    h, w = map(int, array.shape)
    scale = min(out_size / h, out_size / w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = resize(array, (new_h, new_w), order=order, preserve_range=True,
                     anti_aliasing=(order > 0)).astype(np.float32)
    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    r0, c0 = (out_size - new_h) // 2, (out_size - new_w) // 2
    canvas[r0:r0 + new_h, c0:c0 + new_w] = resized
    return canvas


def align_single_channel_crop(
    intensity_crop: np.ndarray,
    local_cell_mask: np.ndarray,
    rotation_deg: float,
    out_size: int = 64,
    margin_px: int = 4,
    clip_lo: float = 0.0,
    clip_hi: float = 1.0,
) -> np.ndarray:
    """Rotate a cell crop to a canonical orientation, mask, normalise and square-pad.

    The crop is rotated by ``rotation_deg`` (so the cell's major axis is
    horizontal), tightly cropped around the rotated mask, background-zeroed,
    clipped/normalised, and centred in an ``out_size`` square -- one channel of
    the cVAE input tensor.
    """
    intensity_crop = np.asarray(intensity_crop, dtype=np.float32)
    local_cell_mask = np.asarray(local_cell_mask, dtype=bool)
    rotated_img = ndi.rotate(intensity_crop, rotation_deg, reshape=True, order=1, mode="constant", cval=0.0)
    rotated_mask = ndi.rotate(local_cell_mask.astype(np.uint8), rotation_deg, reshape=True, order=0, mode="constant", cval=0) > 0
    if not rotated_mask.any():
        return np.zeros((out_size, out_size), dtype=np.float32)
    rows, cols = np.where(rotated_mask)
    minr, maxr = max(int(rows.min()) - margin_px, 0), min(int(rows.max()) + margin_px + 1, rotated_mask.shape[0])
    minc, maxc = max(int(cols.min()) - margin_px, 0), min(int(cols.max()) + margin_px + 1, rotated_mask.shape[1])
    tight = np.where(rotated_mask[minr:maxr, minc:maxc], rotated_img[minr:maxr, minc:maxc], 0.0)
    scaled = np.clip((tight - clip_lo) / (clip_hi - clip_lo + 1e-6), 0.0, 1.0)
    return resize_and_center_to_square(scaled, out_size=out_size, order=1)


def align_mask_crop(local_cell_mask: np.ndarray, rotation_deg: float, out_size: int = 64, margin_px: int = 4) -> np.ndarray:
    """Rotate, tight-crop and square-pad a binary cell mask (the cVAE mask channel)."""
    local_cell_mask = np.asarray(local_cell_mask, dtype=bool)
    rotated = ndi.rotate(local_cell_mask.astype(np.uint8), rotation_deg, reshape=True, order=0, mode="constant", cval=0) > 0
    if not rotated.any():
        return np.zeros((out_size, out_size), dtype=np.uint8)
    rows, cols = np.where(rotated)
    minr, maxr = max(int(rows.min()) - margin_px, 0), min(int(rows.max()) + margin_px + 1, rotated.shape[0])
    minc, maxc = max(int(cols.min()) - margin_px, 0), min(int(cols.max()) + margin_px + 1, rotated.shape[1])
    squared = resize_and_center_to_square(rotated[minr:maxr, minc:maxc].astype(np.float32), out_size=out_size, order=0)
    return (squared > 0.5).astype(np.uint8)


class ConditionalVAE(nn.Module):
    """Conditional convolutional VAE for aligned multi-channel glycan crops.

    The encoder consumes the glycan channels concatenated with the binary
    cell-mask channel and downsamples 64->32->16->8->4; a learned embedding of
    the broad antibody-defined cell type conditions both the latent bottleneck
    and a mirrored transpose-convolution decoder. Trained per the methods with a
    32-dim latent space, 16-dim condition embedding and beta = 1e-3.
    """

    def __init__(self, in_channels: int, num_classes: int, latent_dim: int = 32,
                 base_channels: int = 32, cond_dim: int = 16):
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required to instantiate ConditionalVAE.")
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        self.cond_embedding = nn.Embedding(num_classes, cond_dim)

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels + 1, base_channels, 4, 2, 1), nn.BatchNorm2d(base_channels), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1), nn.BatchNorm2d(base_channels * 2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1), nn.BatchNorm2d(base_channels * 4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 8, 4, 2, 1), nn.BatchNorm2d(base_channels * 8), nn.LeakyReLU(0.2, inplace=True),
        )
        enc_dim = base_channels * 8 * 4 * 4
        self.fc_mu = nn.Linear(enc_dim + cond_dim, latent_dim)
        self.fc_logvar = nn.Linear(enc_dim + cond_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim + cond_dim, enc_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, 2, 1), nn.BatchNorm2d(base_channels * 4), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1), nn.BatchNorm2d(base_channels * 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1), nn.BatchNorm2d(base_channels), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, in_channels, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x, cond):
        h = self.encoder(x).flatten(1)
        h = torch.cat([h, self.cond_embedding(cond)], dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z, cond):
        h = self.fc_decode(torch.cat([z, self.cond_embedding(cond)], dim=1))
        return self.decoder(h.view(h.shape[0], -1, 4, 4))

    def forward(self, image, mask, cond):
        mu, logvar = self.encode(torch.cat([image, mask], dim=1), cond)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, cond), mu, logvar


def cvae_loss_fn(recon, target, mask, mu, logvar, beta: float = 1e-3):
    """Mask-weighted reconstruction loss plus beta-weighted KL divergence.

    Reconstruction error is up-weighted inside the cell body (weight 0.25 ->
    1.0 across the mask) so the model commits capacity to the cell rather than
    background. Returns ``(total_loss, recon_loss, kl)``.
    """
    weight = 0.25 + 0.75 * mask
    recon_loss = ((recon - target) ** 2 * weight).mean()
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss.detach(), kl.detach()


def sample_archetype(model: "ConditionalVAE", cell_type_id: int, n_samples: int = 32,
                     reduction: str = "mean", device=None) -> np.ndarray:
    """Decode an archetypal multi-channel crop for one broad cell type.

    Draws ``n_samples`` latent vectors from the prior, decodes them conditioned
    on ``cell_type_id``, and reduces (mean or median) to a single
    ``(n_channels, H, W)`` archetype. ``median`` is more robust to outlier draws.
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for cVAE sampling.")
    model.eval()
    device = device or next(model.parameters()).device
    with torch.no_grad():
        z = torch.randn(int(n_samples), model.latent_dim, device=device)
        cond = torch.full((int(n_samples),), int(cell_type_id), dtype=torch.long, device=device)
        decoded = model.decode(z, cond).detach().float().cpu().numpy().astype(np.float32)
    if reduction == "mean":
        return decoded.mean(axis=0)
    if reduction == "median":
        return np.median(decoded, axis=0)
    raise ValueError(f"Unsupported reduction: {reduction}")


def find_nearest_real_exemplar_indices(latent_mu: np.ndarray, cluster_ids: np.ndarray,
                                       target_cell_type: int, n_exemplars: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Real cells whose encoded latent means are closest to a cell type's centroid.

    Used to retrieve representative real crops alongside the smooth cVAE
    archetype (which can wash out punctate textures). Returns ``(indices,
    distances)`` sorted nearest-first.
    """
    candidate_idx = np.flatnonzero(np.asarray(cluster_ids, dtype=np.int64) == int(target_cell_type))
    if candidate_idx.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    centroid = latent_mu[candidate_idx].mean(axis=0, keepdims=True)
    distances = np.linalg.norm(latent_mu[candidate_idx] - centroid, axis=1)
    order = np.argsort(distances)[: int(max(1, n_exemplars))]
    return candidate_idx[order].astype(np.int64), distances[order].astype(np.float32)


# =============================================================================
# 12. Pseudo-bulk glycan-class profiles by disease
# =============================================================================
# Single-cell lectin signals are aggregated to one value per core, normalised
# relative to the Normal group, and grouped into glycan-binding classes for the
# disease box plots.

def aggregate_core_glycan_means(
    df: pd.DataFrame,
    glycan_cols: Sequence[str],
    core_col: str = "Absolute_CoreID",
    disease_col: str = "Disease_Group",
) -> pd.DataFrame:
    """Mean raw intensity of each lectin per core, carrying the disease label.

    Collapses the single-cell table to one row per core (the per-core lectin
    signal matrix) ready for disease-level normalization.
    """
    agg = df.groupby([core_col, disease_col])[list(glycan_cols)].mean().reset_index()
    return agg


def zscore_to_reference_group(
    core_means: pd.DataFrame,
    glycan_cols: Sequence[str],
    disease_col: str = "Disease_Group",
    reference_group: str = "Normal",
) -> pd.DataFrame:
    """Z-score each lectin against the reference (Normal) group's cores.

    For every lectin, the cross-core mean and standard deviation of the
    reference group are used to standardise *all* cores. This places every
    lectin on a common scale where zero is the Normal baseline, independent of
    absolute staining intensity.
    """
    out = core_means.copy()
    ref = out[out[disease_col] == reference_group]
    for g in glycan_cols:
        mu = ref[g].mean()
        sd = ref[g].std(ddof=0)
        sd = sd if (pd.notna(sd) and sd > 0) else 1.0
        out[g] = (out[g] - mu) / sd
    return out


def compute_glycan_class_scores(
    core_zscores: pd.DataFrame,
    glycan_class_map: Dict[str, List[str]] = GLYCAN_CLASS_MAP,
) -> pd.DataFrame:
    """Average the per-lectin z-scores within each glycan-binding class per core.

    Returns one column per class (Mannose, Fucose, Sialic Acid, GlcNAc,
    Galactose, GalNAc, Complex N-Glyc); only lectins present in the table
    contribute to each class mean. These class scores drive the Figure 5G box
    plots and seed the PCA covariate analysis.
    """
    out = core_zscores.copy()
    for class_name, members in glycan_class_map.items():
        present = [m for m in members if m in out.columns]
        if present:
            out[class_name] = out[present].mean(axis=1)
    return out


# =============================================================================
# 13. Core-level feature engineering & multimodal classification
# =============================================================================
# Per-core feature vectors (marker means and positive-cell fractions) feed a
# panel of classifiers benchmarked under stratified cross-validation. The four
# architectures and the metric / augmentation helpers are defined here; the CV
# loop and StratifiedKFold splitting live in the figure notebook.

def build_core_feature_table(
    df: pd.DataFrame,
    marker_cols: Sequence[str],
    core_col: str = "Absolute_CoreID",
    positive_quantile: float = 0.75,
) -> pd.DataFrame:
    """Aggregate single cells into per-core summary statistics.

    For each marker two core-level features are produced: the mean intensity and
    the positive-cell fraction (fraction of cells above the marker's global
    ``positive_quantile`` threshold). Returns one row per core indexed by
    ``core_col`` with ``<marker>_mean`` and ``<marker>_posfrac`` columns.
    """
    thresholds = {m: df[m].quantile(positive_quantile) for m in marker_cols}
    records = []
    for core_id, g in df.groupby(core_col):
        row = {core_col: core_id}
        for m in marker_cols:
            vals = pd.to_numeric(g[m], errors="coerce")
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_posfrac"] = float((vals > thresholds[m]).mean())
        records.append(row)
    return pd.DataFrame(records)


def compute_classification_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: Sequence[str],
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Multiclass performance summary plus a per-class one-versus-rest table.

    Computes accuracy, balanced accuracy, macro/weighted F1, log-loss and
    macro/weighted one-versus-rest AUROC and average precision (AP), and a
    per-disease AUROC/AP table. The per-class AUROC/AP are what the figures
    average across the classifier panel.
    """
    n_classes = len(class_names)
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])
    y_true = np.asarray(y_true, dtype=int)
    y_bin = np.zeros((len(y_true), n_classes), dtype=int)
    y_bin[np.arange(len(y_true)), y_true] = 1
    y_pred = np.argmax(proba, axis=1)

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Log Loss": log_loss(y_true, np.clip(proba, 1e-8, 1 - 1e-8), labels=list(range(n_classes))),
    }
    if n_classes > 2:
        results["Macro AUROC OVR"] = roc_auc_score(y_bin, proba, multi_class="ovr", average="macro")
        results["Weighted AUROC OVR"] = roc_auc_score(y_bin, proba, multi_class="ovr", average="weighted")
        results["Macro AUPRC"] = average_precision_score(y_bin, proba, average="macro")
        results["Weighted AUPRC"] = average_precision_score(y_bin, proba, average="weighted")
    else:
        results["Macro AUROC OVR"] = roc_auc_score(y_true, proba[:, 1])
        results["Weighted AUROC OVR"] = results["Macro AUROC OVR"]
        results["Macro AUPRC"] = average_precision_score(y_true, proba[:, 1])
        results["Weighted AUPRC"] = results["Macro AUPRC"]

    per_class = []
    for i, cls in enumerate(class_names):
        y_binary = (y_true == i).astype(int)
        if y_binary.sum() in (0, len(y_binary)):
            continue
        per_class.append({
            "Disease_Group": cls,
            "Support": int(y_binary.sum()),
            "AUROC": roc_auc_score(y_binary, proba[:, i]),
            "AUPRC": average_precision_score(y_binary, proba[:, i]),
        })
    return results, pd.DataFrame(per_class)


def bootstrap_augment_training(
    X_train: np.ndarray,
    y_train: np.ndarray,
    target_mode: str = "median",
    jitter_frac: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bootstrap-oversample minority classes up to a per-class target count.

    Minority classes are resampled with replacement until they reach the target
    (median or max class count, or an explicit integer), with optional Gaussian
    jitter scaled to each feature's standard deviation. Returns the shuffled,
    augmented ``(X, y)``. NaNs are preserved so downstream imputers behave
    consistently.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    counts = pd.Series(y_train).value_counts().sort_index()
    if str(target_mode) == "median":
        target = max(int(math.ceil(float(np.median(counts.values)))), int(counts.min()))
    elif str(target_mode) == "max":
        target = int(counts.max())
    else:
        target = max(int(target_mode), int(counts.min()))

    rng = np.random.default_rng(seed)
    scale = np.where(np.isfinite(np.nanstd(X_train, axis=0)), np.nanstd(X_train, axis=0), 0.0)
    X_parts, y_parts = [X_train], [y_train]
    for cls, n in counts.items():
        need = max(0, int(target - n))
        if need == 0:
            continue
        idx = rng.choice(np.where(y_train == cls)[0], size=need, replace=True)
        X_new = X_train[idx].copy()
        if jitter_frac > 0:
            nan_mask = np.isnan(X_new)
            X_new = X_new + rng.normal(0.0, jitter_frac, size=X_new.shape) * scale
            X_new[nan_mask] = np.nan
        X_parts.append(X_new)
        y_parts.append(np.full(need, cls, dtype=y_train.dtype))

    X_aug = np.vstack(X_parts)
    y_aug = np.concatenate(y_parts)
    perm = rng.permutation(len(y_aug))
    return X_aug[perm], y_aug[perm]


def fit_predict_logreg(X_train, y_train, X_test, feature_names, seed=42):
    """Elastic-net multinomial logistic regression; returns (proba, importance).

    Median-imputed and standardised in a pipeline; importance is the mean
    absolute coefficient across classes.
    """
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.25,
                                   C=1.0, class_weight="balanced", max_iter=6000, random_state=seed)),
    ])
    model.fit(X_train, y_train)
    coef = model.named_steps["clf"].coef_
    importance = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef).ravel()
    return model.predict_proba(X_test), pd.DataFrame({"Feature": feature_names, "Importance": importance})


def fit_predict_extratrees(X_train, y_train, X_test, feature_names, seed=42):
    """Class-balanced ExtraTrees classifier; returns (proba, Gini importance).

    The ExtraTrees importances are the source of the global / disease-specific
    marker rankings in the supplementary figures.
    """
    imputer = SimpleImputer(strategy="median")
    model = ExtraTreesClassifier(n_estimators=800, max_features="sqrt",
                                 class_weight="balanced", random_state=seed, n_jobs=-1)
    model.fit(imputer.fit_transform(X_train), y_train)
    proba = model.predict_proba(imputer.transform(X_test))
    return proba, pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})


def fit_predict_xgboost(X_train, y_train, X_test, feature_names, n_classes, seed=42, prefer_gpu=True):
    """Gradient-boosted trees (XGBoost) with early stopping; returns (proba, importance).

    Falls back from GPU to CPU automatically. Uses an internal stratified
    validation split for early stopping. Requires ``xgboost``.
    """
    xgb = _try_import_xgb()
    if xgb is None:
        raise ImportError("xgboost is required for fit_predict_xgboost.")
    from sklearn.model_selection import train_test_split

    imputer = SimpleImputer(strategy="median")
    Xtr_all, Xte = imputer.fit_transform(X_train), imputer.transform(X_test)

    params = dict(n_estimators=1200, learning_rate=0.03, max_depth=4, min_child_weight=1,
                  subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                  random_state=seed, early_stopping_rounds=40)
    if n_classes > 2:
        params.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
    else:
        params.update(objective="binary:logistic", eval_metric="logloss")

    can_strat = pd.Series(y_train).value_counts().min() >= 2
    idx_tr, idx_val = train_test_split(np.arange(len(y_train)), test_size=0.2,
                                       random_state=seed, stratify=y_train if can_strat else None)

    def _make(gpu):
        if gpu and prefer_gpu:
            try:
                return xgb.XGBClassifier(tree_method="hist", device="cuda", **params)
            except TypeError:
                return xgb.XGBClassifier(tree_method="gpu_hist", **params)
        return xgb.XGBClassifier(tree_method="hist", **params)

    model = _make(gpu=True)
    try:
        model.fit(Xtr_all[idx_tr], y_train[idx_tr], eval_set=[(Xtr_all[idx_val], y_train[idx_val])], verbose=False)
    except Exception:
        model = _make(gpu=False)
        model.fit(Xtr_all[idx_tr], y_train[idx_tr], eval_set=[(Xtr_all[idx_val], y_train[idx_val])], verbose=False)
    return model.predict_proba(Xte), pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})


class TabularMLP(nn.Module):
    """Two-hidden-layer MLP classifier for the per-core feature vectors.

    Hidden widths scale with the input dimension; batch-norm and dropout
    regularise the small core-level dataset. This is the PyTorch feedforward
    network benchmarked alongside the tree- and linear-based classifiers.
    """

    def __init__(self, input_dim: int, n_classes: int):
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for TabularMLP.")
        super().__init__()
        h1 = max(64, min(256, input_dim * 2))
        h2 = max(32, min(128, input_dim))
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1), nn.BatchNorm1d(h1), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# 14. Glycan signature metrics across disease and cell type
# =============================================================================
# Per-core glycan "signature" scores and the metrics that rank which lectins
# best separate disease stages while differing across cell types (the basis for
# selecting the lectins shown in the residual / signature panels).

def zscore_series(s: pd.Series) -> pd.Series:
    """Z-score a series, returning zeros for constant / empty input."""
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / sd


def rank_pct_within_core(s: pd.Series) -> pd.Series:
    """Percentile rank of a marker within a core (NaNs ranked at the bottom)."""
    s = pd.to_numeric(s, errors="coerce")
    fill = (s.min() - 1) if s.notna().any() else 0
    return s.fillna(fill).rank(method="average", pct=True)


def topk_mean(frame: pd.DataFrame, cols: Sequence[str], k: int) -> pd.Series:
    """Row-wise mean of the top-``k`` values across the given columns."""
    if len(cols) == 0 or len(frame) == 0:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    arr = np.nan_to_num(frame[list(cols)].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    k = max(1, min(k, arr.shape[1]))
    part = np.partition(arr, arr.shape[1] - k, axis=1)[:, -k:]
    return pd.Series(part.mean(axis=1), index=frame.index)


def signature_score(frame: pd.DataFrame, cols: Sequence[str], support_k: int = 2) -> pd.Series:
    """Geometric mean of the strongest signal and a top-``k`` support signal.

    Combines the single most expressed member of a signature (anchor) with the
    top-``support_k`` mean (support), so a core scores high only when a marker
    is both strong and corroborated. Returns the per-core signature score.
    """
    anchor = topk_mean(frame, cols, 1)
    support = topk_mean(frame, cols, support_k)
    return np.sqrt(anchor * support)


def mean_disease_spearman(mean_mat: pd.DataFrame) -> Tuple[float, float]:
    """Mean (signed) and mean-absolute Spearman trend of a glycan across disease order.

    Correlates each cell type's per-disease mean against the ordinal disease
    axis and averages over cell types. The signed mean indicates a monotone
    up/down trend with disease severity; the absolute mean indicates trend
    strength regardless of direction.
    """
    rhos = []
    disease_idx = np.arange(len(mean_mat.index), dtype=float)
    for col in mean_mat.columns:
        y = mean_mat[col].to_numpy(dtype=float)
        good = ~np.isnan(y)
        if good.sum() >= 4:
            rho, _ = spearmanr(disease_idx[good], y[good])
            rhos.append(rho)
    if not rhos:
        return np.nan, np.nan
    return float(np.nanmean(rhos)), float(np.nanmean(np.abs(rhos)))


def pairwise_celltype_shape_divergence(delta_mat: pd.DataFrame) -> float:
    """Mean pairwise divergence between cell types' disease-response shapes.

    Each cell type's column is z-scored across diseases, and the mean absolute
    difference is averaged over all cell-type pairs. High values mark lectins
    whose disease trajectory differs by cell type -- i.e. signatures that are
    informative only when stratified by cell type.
    """
    z = delta_mat.to_numpy(dtype=float).copy()
    if z.size == 0:
        return np.nan
    for j in range(z.shape[1]):
        col = z[:, j]
        good = ~np.isnan(col)
        if good.sum() < 3:
            z[:, j] = np.nan
            continue
        sd = np.nanstd(col[good])
        z[good, j] = 0.0 if (pd.isna(sd) or sd == 0) else (col[good] - np.nanmean(col[good])) / sd
    diffs = []
    for a in range(z.shape[1]):
        for b in range(a + 1, z.shape[1]):
            diff = np.abs(z[:, a] - z[:, b])
            if not np.all(np.isnan(diff)):
                diffs.append(np.nanmean(diff))
    return float(np.nanmean(diffs)) if diffs else np.nan


# =============================================================================
# 15. PCA covariate-adjusted disease / stage associations
# =============================================================================
# Glycan-class scores are decomposed by PCA; nested ordinary-least-squares
# F-tests then attribute variance in each principal component to disease, stage
# or grade while adjusting for age and sex, with partial R-squared and BIC-based
# model selection (Figures 5N-5O).

_PH15_TERM_TO_COL = {
    "Age": "Age_z", "Sex": "Sex_Group", "Disease": "Disease_Group",
    "Stage": "Stage_Group", "Grade": "Grade_Group",
}


def _term_is_available(df: pd.DataFrame, term: str) -> bool:
    """Whether a model term has a usable column with at least two levels/values."""
    col = _PH15_TERM_TO_COL.get(term)
    if col is None or col not in df.columns:
        return False
    if term == "Age":
        return np.isfinite(pd.to_numeric(df[col], errors="coerce")).sum() >= 2
    return df[col].astype(str).nunique(dropna=True) >= 2


def build_design_matrix(df: pd.DataFrame, terms: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Construct an OLS design matrix (intercept + numeric age + dummy-coded factors).

    Continuous ``Age_z`` enters directly; categorical terms (Sex, Disease, Stage,
    Grade) are one-hot encoded with the first level dropped. Returns the design
    array and the corresponding column names.
    """
    pieces = [pd.DataFrame({"Intercept": np.ones(len(df))}, index=df.index)]
    names = ["Intercept"]
    if "Age" in terms and _term_is_available(df, "Age"):
        pieces.append(pd.DataFrame({"Age_z": pd.to_numeric(df["Age_z"], errors="coerce")}, index=df.index))
        names.append("Age_z")
    for term in ("Sex", "Disease", "Stage", "Grade"):
        col = _PH15_TERM_TO_COL[term]
        if term in terms and col in df.columns and df[col].astype(str).nunique(dropna=True) >= 2:
            dummies = pd.get_dummies(df[col].astype(str), prefix=term, drop_first=True, dtype=float)
            if dummies.shape[1] > 0:
                pieces.append(dummies)
                names.extend(dummies.columns.tolist())
    X = pd.concat(pieces, axis=1).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return X.to_numpy(dtype=float), X.columns.tolist()


def fit_ols(df: pd.DataFrame, y_col: str, terms: Sequence[str]) -> Optional[Dict]:
    """Fit an OLS model of ``y_col`` on ``terms``; return fit statistics or None.

    Returns sample size, model rank, residual degrees of freedom, SSE, R-squared,
    AIC and BIC -- enough to drive nested F-tests and stepwise selection.
    Returns ``None`` when the design is rank-deficient or under-determined.
    """
    needed = [y_col] + [_PH15_TERM_TO_COL[t] for t in terms if t in _PH15_TERM_TO_COL]
    sub = df.dropna(subset=[c for c in needed if c in df.columns]).copy()
    sub = sub[np.isfinite(pd.to_numeric(sub[y_col], errors="coerce"))]
    if len(sub) < 4:
        return None
    y = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(float)
    X, names = build_design_matrix(sub, terms)
    if X.shape[0] != len(y) or X.shape[0] < 4:
        return None
    rank = int(np.linalg.matrix_rank(X))
    if rank < 1 or X.shape[0] <= rank:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    n = X.shape[0]
    return {
        "n": n, "rank": rank, "df_resid": int(n - rank), "sse": sse,
        "r2": float(1.0 - sse / sst) if sst > 1e-12 else np.nan,
        "aic": float(n * np.log(max(sse / n, 1e-12)) + 2 * rank),
        "bic": float(n * np.log(max(sse / n, 1e-12)) + np.log(n) * rank),
        "columns": names, "beta": beta,
    }


def nested_f_test(df: pd.DataFrame, y_col: str, reduced_terms, full_terms) -> Dict:
    """Incremental F-test for the variance explained by the extra full-model terms.

    Fits a reduced (nuisance-only, e.g. Age + Sex) and a full model (nuisance +
    factor of interest) on the common complete-case rows, and reports the
    incremental F statistic, its p-value, the partial R-squared of the added
    terms, and both model R-squared values. This is the covariate-adjusted test
    behind the PC association heatmaps.
    """
    full_terms = list(dict.fromkeys(full_terms))
    reduced_terms = list(dict.fromkeys(reduced_terms))
    needed = [y_col] + [_PH15_TERM_TO_COL[t] for t in full_terms if t in _PH15_TERM_TO_COL]
    sub = df.dropna(subset=[c for c in needed if c in df.columns]).copy()

    full_avail = [t for t in full_terms if _term_is_available(sub, t)]
    reduced_avail = [t for t in reduced_terms if t in full_avail and _term_is_available(sub, t)]

    fit_r = fit_ols(sub, y_col, reduced_avail)
    fit_f = fit_ols(sub, y_col, full_avail)
    out = {
        "Outcome": y_col,
        "Reduced_Terms": "+".join(reduced_avail) if reduced_avail else "Intercept",
        "Full_Terms": "+".join(full_avail) if full_avail else "Intercept",
        "N_Rows": int(len(sub)), "P_Value": np.nan, "F_Statistic": np.nan,
        "DF_Num": np.nan, "DF_Den": np.nan, "Partial_R2": np.nan,
        "R2_Reduced": np.nan, "R2_Full": np.nan, "Status": "not_tested",
    }
    if fit_r is None or fit_f is None:
        out["Status"] = "insufficient_data"
        return out
    out.update({"R2_Reduced": fit_r["r2"], "R2_Full": fit_f["r2"]})

    df_num = fit_r["df_resid"] - fit_f["df_resid"]
    df_den = fit_f["df_resid"]
    sse_diff = fit_r["sse"] - fit_f["sse"]
    if df_num <= 0 or df_den <= 0 or fit_r["sse"] <= 1e-12:
        out["Status"] = "no_extra_degrees_of_freedom"
        return out

    f_stat = max(sse_diff, 0.0) / df_num / max(fit_f["sse"] / df_den, 1e-12)
    out.update({
        "P_Value": float(scipy_f.sf(f_stat, df_num, df_den)),
        "F_Statistic": float(f_stat), "DF_Num": int(df_num), "DF_Den": int(df_den),
        "Partial_R2": float(max(sse_diff, 0.0) / fit_r["sse"]), "Status": "tested",
    })
    return out


def stepwise_select_terms(df: pd.DataFrame, y_col: str, candidate_terms: Sequence[str]) -> Dict:
    """Bidirectional BIC stepwise selection of the minimal explanatory model.

    Greedily adds or removes candidate terms while the BIC improves, returning
    the selected term set and its fit statistics -- the minimal model reported
    for each principal component.
    """
    needed = [y_col] + [_PH15_TERM_TO_COL[t] for t in candidate_terms if t in _PH15_TERM_TO_COL]
    sub = df.dropna(subset=[c for c in needed if c in df.columns]).copy()
    available = [t for t in candidate_terms if _term_is_available(sub, t)]

    def bic_for(terms):
        fit = fit_ols(sub, y_col, terms)
        return (np.inf, np.nan, np.nan, 0, 0) if fit is None else (fit["bic"], fit["aic"], fit["r2"], fit["n"], fit["rank"])

    current: List[str] = []
    best = bic_for(current)
    improved = True
    while improved:
        improved = False
        trials = [current + [t] for t in available if t not in current]
        trials += [[t for t in current if t != drop] for drop in list(current)]
        scored = sorted(((bic_for(t), t) for t in trials), key=lambda x: x[0][0])
        if scored and scored[0][0][0] + 1e-8 < best[0]:
            best, current = scored[0][0], list(scored[0][1])
            improved = True
    return {
        "Outcome": y_col,
        "Candidate_Terms": "+".join(available) if available else "None",
        "Selected_Terms": "+".join(current) if current else "Intercept",
        "N_Rows": int(best[3]), "Model_Rank": int(best[4]),
        "AIC": best[1], "BIC": best[0], "R2": best[2],
    }

# ---------------------------------------------------------------------------
# Section 16 — Additional utilities (merged from codex_gp_functions)
# ---------------------------------------------------------------------------

def _validate_2d_array(array: np.ndarray, name: str) -> np.ndarray:
    """Validate that *array* is a numeric 2-D NumPy array."""
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array; got shape {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be numeric.")
    return arr


def _mad_robust(values: np.ndarray) -> float:
    """Return the median absolute deviation of a one-dimensional array."""
    vals = np.asarray(values, dtype=float)
    med = np.nanmedian(vals)
    return float(np.nanmedian(np.abs(vals - med)))


def _safe_standardize_cols(X: np.ndarray) -> np.ndarray:
    """Column-wise standardization that protects against zero-variance columns."""
    arr = np.asarray(X, dtype=float)
    mean = np.nanmean(arr, axis=0)
    std = np.nanstd(arr, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (arr - mean) / std


def normalize_intensity_matrix(
    intensity_matrix: np.ndarray,
    method: str = "zscore_minmax",
    arcsinh_cofactor: float = 5.0,
    winsor_limits: Tuple[float, float] = (0.01, 0.99),
    **kwargs,
) -> np.ndarray:
    """Normalize a cell-by-marker intensity matrix via a single dispatch entry point.

    Notes
    -----
    The composable primitives in Section 2 (for example
    ``preprocess_intensities`` and ``winsorize_lower_tail``) are preferred for
    pipeline code because they make each preprocessing step explicit. This
    dispatcher is retained for single-call use and for compatibility with older
    notebooks.
    """
    X = _validate_2d_array(intensity_matrix, "intensity_matrix").astype(np.float32, copy=True)
    method = str(method).lower()

    if method == "zscore_minmax":
        return preprocess_intensities(X, zscore=True, minmax=True).astype(np.float32, copy=False)
    if method == "log1p":
        return preprocess_intensities(X, log1p=True).astype(np.float32, copy=False)
    if method == "arcsinh":
        if arcsinh_cofactor <= 0:
            raise ValueError("arcsinh_cofactor must be positive.")
        return np.arcsinh(np.clip(X, a_min=0.0, a_max=None) / float(arcsinh_cofactor)).astype(np.float32)
    if method == "zscore":
        return preprocess_intensities(X, zscore=True).astype(np.float32, copy=False)
    if method == "corewise_zscore":
        core_labels = kwargs.get("core_labels")
        if core_labels is None:
            raise ValueError("core_labels is required for method='corewise_zscore'.")
        core_labels = np.asarray(core_labels)
        if core_labels.shape[0] != X.shape[0]:
            raise ValueError("core_labels length must match the number of rows in intensity_matrix.")
        tmp = pd.DataFrame(X, columns=[f"Marker_{j}" for j in range(X.shape[1])])
        tmp["__core__"] = core_labels
        out = baseline_zscore_by_group(tmp, [f"Marker_{j}" for j in range(X.shape[1])], group_col="__core__", log1p=False, suffix="__tmp_z__")
        return out[[f"Marker_{j}__tmp_z__" for j in range(X.shape[1])]].to_numpy(dtype=np.float32)
    if method == "winsorize":
        lo, hi = winsor_limits
        if not (0 <= lo < hi <= 1):
            raise ValueError("winsor_limits must satisfy 0 <= lo < hi <= 1.")
        out = np.zeros_like(X, dtype=np.float32)
        for j in range(X.shape[1]):
            col = X[:, j].astype(float)
            q_lo, q_hi = np.nanquantile(col, [lo, hi])
            clipped = np.clip(col, q_lo, q_hi)
            out[:, j] = 0.0 if np.isclose(q_hi, q_lo) else ((clipped - q_lo) / (q_hi - q_lo)).astype(np.float32)
        return out
    raise ValueError(f"Unsupported normalization method: {method}")


def corewise_zscore_normalize(
    master_df: pd.DataFrame,
    marker_cols: List[str],
    core_col: str = "Absolute_CoreID",
) -> pd.DataFrame:
    """Append per-core baseline-subtracted z-scores to a cell-level table."""
    if core_col not in master_df.columns:
        raise KeyError(f"Missing required column: {core_col}")
    missing = [c for c in marker_cols if c not in master_df.columns]
    if missing:
        raise KeyError(f"Missing marker columns: {missing}")
    return baseline_zscore_by_group(master_df.copy(), marker_cols, group_col=core_col, log1p=True, suffix="_ZScore")


def blend_zscore(
    df: pd.DataFrame,
    marker_cols: List[str],
    group_col: str,
    clip_range: Tuple[float, float] = (-2.5, 2.5),
) -> np.ndarray:
    """Blend global and within-group Z-scores for heatmap-ready visualization."""
    if group_col not in df.columns:
        raise KeyError(f"Missing required column: {group_col}")
    missing = [c for c in marker_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing marker columns: {missing}")
    X = df[marker_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    global_z = _safe_standardize_cols(X)
    intra_z = np.zeros_like(global_z)
    groups = df[group_col].to_numpy()
    for group in pd.unique(groups):
        idx = np.where(groups == group)[0]
        intra_z[idx] = _safe_standardize_cols(X[idx])
    lo, hi = clip_range
    return np.clip(0.5 * (global_z + intra_z), lo, hi).astype(np.float32)


def harmonize_pathology_label(dx: Optional[str]) -> Optional[str]:
    """Alias for ``harmonize_pathology`` with one extra mixed-carcinoma exclusion."""
    mapped = harmonize_pathology(dx)
    if mapped is not None:
        return mapped
    s = str(dx).strip().lower()
    if "mixed carcinoma" in s:
        return None
    return None


def pca_equalize(
    X_prot: np.ndarray,
    X_glyc: np.ndarray,
    n_components: int = 15,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project protein and glycan matrices to symmetric PCA embeddings."""
    A = _validate_2d_array(X_prot, "X_prot")
    B = _validate_2d_array(X_glyc, "X_glyc")
    n_comp_a = max(1, min(int(n_components), A.shape[0], A.shape[1]))
    n_comp_b = max(1, min(int(n_components), B.shape[0], B.shape[1]))
    return (
        PCA(n_components=n_comp_a, random_state=random_state).fit_transform(A).astype(np.float32),
        PCA(n_components=n_comp_b, random_state=random_state).fit_transform(B).astype(np.float32),
    )


def align_clusters_max_overlap(labels_a: np.ndarray, labels_b: np.ndarray) -> np.ndarray:
    """Greedily remap ``labels_b`` into the label space of ``labels_a`` by maximum overlap."""
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    if a.shape[0] != b.shape[0]:
        raise ValueError("labels_a and labels_b must have the same length.")
    conf = pd.crosstab(pd.Series(a, name="a"), pd.Series(b, name="b"))
    mapping = {col: conf.index[np.argmax(conf[col].to_numpy())] for col in conf.columns}
    return np.vectorize(lambda x: mapping.get(x, x))(b).astype(a.dtype)


def assign_granularity_status_entropy(
    labels_a: np.ndarray,
    labels_b_aligned: np.ndarray,
    conf_mat: np.ndarray,
) -> np.ndarray:
    """Entropy-based alternative to ``classify_granularity_status``.

    This helper is suitable when the full alignment dictionary returned by the
    Section 7 alignment workflow is not available and only an aligned label
    vector plus confusion matrix are in hand.
    """
    a = np.asarray(labels_a, dtype=int)
    b = np.asarray(labels_b_aligned, dtype=int)
    C = np.asarray(conf_mat, dtype=float)
    if a.shape[0] != b.shape[0]:
        raise ValueError("labels_a and labels_b_aligned must have the same length.")
    row_sums = C.sum(axis=1, keepdims=True)
    col_sums = C.sum(axis=0, keepdims=True)
    row_probs = np.divide(C, row_sums, out=np.zeros_like(C), where=row_sums > 0)
    col_probs = np.divide(C, col_sums, out=np.zeros_like(C), where=col_sums > 0)
    h_b_given_a = np.array([entropy(row[row > 0], base=2) if np.any(row > 0) else 0.0 for row in row_probs])
    h_a_given_b = np.array([entropy(col[col > 0], base=2) if np.any(col > 0) else 0.0 for col in col_probs.T])
    uniq_a = np.unique(a)
    uniq_b = np.unique(b)
    map_a = {lab: i for i, lab in enumerate(uniq_a)}
    map_b = {lab: i for i, lab in enumerate(uniq_b)}
    status = np.empty_like(a, dtype=int)
    for i in range(len(a)):
        if a[i] == b[i]:
            status[i] = 2
        else:
            h_row = h_b_given_a[map_a[a[i]]] if a[i] in map_a and map_a[a[i]] < len(h_b_given_a) else 0.0
            h_col = h_a_given_b[map_b[b[i]]] if b[i] in map_b and map_b[b[i]] < len(h_a_given_b) else 0.0
            status[i] = 0 if h_row > h_col else 1
    return status


def build_cluster_color_map(
    cluster_ids: Union[np.ndarray, List[int]],
    palette: str = "tab20",
    seed: Optional[int] = None,
) -> Dict[int, str]:
    """Assign a hex colour to each cluster identifier."""
    import matplotlib.colors as mcolors

    uniq = sorted({int(x) for x in np.asarray(cluster_ids).tolist()})
    if seed is not None:
        rng = np.random.default_rng(seed)
        return {cid: mcolors.to_hex(rng.random(3)) for cid in uniq}
    cmap = cm.get_cmap(palette, max(len(uniq), 1))
    return {cid: mcolors.to_hex(cmap(i)) for i, cid in enumerate(uniq)}


def compute_spatial_features_per_core(
    cell_df: pd.DataFrame,
    marker_cols: List[str],
    center_x_col: str = "centerX",
    center_y_col: str = "centerY",
    inner_radius_frac: float = 0.50,
    k_neighbors: int = 8,
) -> Dict[str, float]:
    """Compute radial and local-neighbourhood spatial descriptors for one core."""
    required = [center_x_col, center_y_col] + list(marker_cols)
    missing = [c for c in required if c not in cell_df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    if cell_df.empty:
        return {f"{m}__{suffix}": np.nan for m in marker_cols for suffix in ["radial_delta", "weighted_radius", "local_autocorr"]}
    coords = cell_df[[center_x_col, center_y_col]].to_numpy(dtype=float)
    cx, cy = np.median(coords[:, 0]), np.median(coords[:, 1])
    radii = np.sqrt((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2)
    max_r = np.max(radii) if np.max(radii) > 0 else 1.0
    r_norm = radii / max_r
    inner = r_norm <= float(inner_radius_frac)
    outer = ~inner
    n_neighbors = min(max(2, int(k_neighbors) + 1), len(coords))
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(coords)
    indices = nbrs.kneighbors(return_distance=False)
    neighbor_indices = indices[:, 1:] if indices.shape[1] > 1 else indices
    features: Dict[str, float] = {}
    for marker in marker_cols:
        vals = pd.to_numeric(cell_df[marker], errors="coerce").to_numpy(dtype=float)
        inner_mean = np.nanmean(vals[inner]) if np.any(inner) else np.nan
        outer_mean = np.nanmean(vals[outer]) if np.any(outer) else np.nan
        features[f"{marker}__radial_delta"] = float(outer_mean - inner_mean) if np.isfinite(inner_mean) and np.isfinite(outer_mean) else np.nan
        finite = np.isfinite(vals)
        weight_sum = np.nansum(vals[finite])
        features[f"{marker}__weighted_radius"] = float(np.nansum(vals[finite] * r_norm[finite]) / weight_sum) if weight_sum > 0 else np.nan
        neighbor_means = np.array([np.nanmean(vals[idx]) if len(idx) else np.nan for idx in neighbor_indices])
        good = np.isfinite(vals) & np.isfinite(neighbor_means)
        if good.sum() >= 3 and np.nanstd(vals[good]) > 1e-12 and np.nanstd(neighbor_means[good]) > 1e-12:
            features[f"{marker}__local_autocorr"] = float(np.corrcoef(vals[good], neighbor_means[good])[0, 1])
        else:
            features[f"{marker}__local_autocorr"] = np.nan
    return features


def build_spatial_contact_graph(
    df: pd.DataFrame,
    radius: float = 30.0,
    protein_cluster_col: str = "Universal_Cell_Cluster",
    glycan_cluster_col: str = "Glyco_Cell_Cluster",
    core_col: str = "Absolute_CoreID",
    k_prot: Optional[int] = None,
    k_glyc: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build within- and cross-modality contact count matrices.

    Notes
    -----
    ``build_contact_interaction_matrices`` in Section 9 is the primary version
    used by the figure workflows. This utility keeps the lighter donor API and
    exposes explicit cluster-label indexing.
    """
    required = ["centerX", "centerY", protein_cluster_col, glycan_cluster_col, core_col]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")
    work = df.dropna(subset=required).copy()
    if work.empty:
        kp = int(k_prot or 0)
        kg = int(k_glyc or 0)
        return np.zeros((kp, kp), dtype=int), np.zeros((kg, kg), dtype=int), np.zeros((kp, kg), dtype=int)
    prot_vals = work[protein_cluster_col].astype(int).to_numpy()
    glyc_vals = work[glycan_cluster_col].astype(int).to_numpy()
    prot_unique = np.sort(np.unique(prot_vals))
    glyc_unique = np.sort(np.unique(glyc_vals))
    prot_map = {lab: i for i, lab in enumerate(prot_unique)}
    glyc_map = {lab: i for i, lab in enumerate(glyc_unique)}
    kp = int(k_prot) if k_prot is not None else len(prot_unique)
    kg = int(k_glyc) if k_glyc is not None else len(glyc_unique)
    obs_prot = np.zeros((kp, kp), dtype=np.int64)
    obs_glyc = np.zeros((kg, kg), dtype=np.int64)
    obs_cross = np.zeros((kp, kg), dtype=np.int64)
    for _, core_df in work.groupby(core_col, observed=False):
        coords = core_df[["centerX", "centerY"]].to_numpy(dtype=float)
        if len(coords) < 2:
            continue
        p_labels = core_df[protein_cluster_col].astype(int).map(prot_map).to_numpy()
        g_labels = core_df[glycan_cluster_col].astype(int).map(glyc_map).to_numpy()
        pairs = cKDTree(coords).query_pairs(r=float(radius), output_type="ndarray")
        if pairs.size == 0:
            continue
        for i, j in pairs:
            pa, pb = p_labels[i], p_labels[j]
            ga, gb = g_labels[i], g_labels[j]
            obs_prot[pa, pb] += 1
            obs_prot[pb, pa] += 1
            obs_glyc[ga, gb] += 1
            obs_glyc[gb, ga] += 1
            obs_cross[pa, gb] += 1
            obs_cross[pb, ga] += 1
    return obs_prot, obs_glyc, obs_cross


def compute_spatial_log_odds(obs_matrix: np.ndarray, mode: str = "symmetric") -> np.ndarray:
    """Mode-dispatch wrapper for spatial log-odds enrichment.

    Notes
    -----
    This wrapper calls ``symmetric_log_odds`` for square within-modality contact
    matrices and ``asymmetric_log_odds`` for cross-modality matrices.
    """
    obs = np.asarray(obs_matrix, dtype=float)
    if obs.ndim != 2:
        raise ValueError("obs_matrix must be 2D.")
    mode = str(mode).lower()
    if mode == "symmetric":
        return symmetric_log_odds(obs)
    if mode == "asymmetric":
        return asymmetric_log_odds(obs)
    raise ValueError("mode must be 'symmetric' or 'asymmetric'.")


def compute_rf_and_mi_importance(
    X: np.ndarray,
    y_celltype: np.ndarray,
    y_pathology: np.ndarray,
    feature_names: List[str],
    n_estimators: int = 100,
    max_depth: int = 12,
    random_state: int = 42,
    n_jobs: int = 2,
) -> Dict[str, Dict[str, float]]:
    """Estimate random-forest and mutual-information importance for two targets."""
    X = _validate_2d_array(X, "X")
    y_cell = np.asarray(y_celltype)
    y_path = np.asarray(y_pathology)
    if X.shape[1] != len(feature_names):
        raise ValueError("feature_names length must match X.shape[1].")
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    rf_cell = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
    ).fit(X_imp, y_cell)
    rf_path = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state + 1,
        n_jobs=n_jobs,
    ).fit(X_imp, y_path)
    mi_cell = mutual_info_classif(X_imp, y_cell, random_state=random_state)
    mi_path = mutual_info_classif(X_imp, y_path, random_state=random_state)
    return {
        str(feature_names[i]): {
            "RF_Cell": float(rf_cell.feature_importances_[i]),
            "MI_Cell": float(mi_cell[i]),
            "RF_Path": float(rf_path.feature_importances_[i]),
            "MI_Path": float(mi_path[i]),
        }
        for i in range(len(feature_names))
    }


def build_core_feature_matrix(
    cell_df: pd.DataFrame,
    marker_cols: List[str],
    core_col: str = "Absolute_CoreID",
    stats: Tuple[str, ...] = ("mean", "median", "std", "q90", "iqr"),
) -> pd.DataFrame:
    """Aggregate cell-level markers into a core-level feature matrix.

    Notes
    -----
    Unlike ``build_core_feature_table`` in Section 13, this helper is limited to
    distributional summaries and does not add positive-cell fractions.
    """
    if core_col not in cell_df.columns:
        raise KeyError(f"Missing required column: {core_col}")
    missing = [c for c in marker_cols if c not in cell_df.columns]
    if missing:
        raise KeyError(f"Missing marker columns: {missing}")
    allowed = {"mean", "median", "std", "q90", "iqr"}
    if any(s not in allowed for s in stats):
        raise ValueError("Unsupported statistic requested.")
    grouped = cell_df.groupby(core_col, observed=False)
    result = pd.DataFrame(index=sorted(grouped.groups.keys()))
    for marker in marker_cols:
        series = pd.to_numeric(cell_df[marker], errors="coerce")
        g = series.groupby(cell_df[core_col])
        if "mean" in stats:
            result[f"{marker}__mean"] = g.mean()
        if "median" in stats:
            result[f"{marker}__median"] = g.median()
        if "std" in stats:
            result[f"{marker}__std"] = g.std(ddof=0)
        if "q90" in stats:
            result[f"{marker}__q90"] = g.quantile(0.90)
        if "iqr" in stats:
            result[f"{marker}__iqr"] = g.quantile(0.75) - g.quantile(0.25)
    result.index.name = core_col
    return result.reset_index()


def fit_xgb_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    n_classes: int,
    seed: int = 42,
    use_gpu: bool = True,
    n_estimators: int = 1200,
    max_depth: int = 4,
    learning_rate: float = 0.03,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Compatibility wrapper around ``fit_predict_xgboost`` from Section 13."""
    Xtr = _validate_2d_array(X_train, "X_train")
    Xte = _validate_2d_array(X_test, "X_test")
    if Xtr.shape[1] != len(feature_names):
        raise ValueError("feature_names length must match X_train.shape[1].")
    return fit_predict_xgboost(
        Xtr,
        np.asarray(y_train),
        Xte,
        feature_names,
        n_classes=n_classes,
        seed=seed,
        prefer_gpu=use_gpu,
    )


def stratify_cores_by_agreement(
    metrics_df: pd.DataFrame,
    agreement_col: str = "Prop_Green_Agree",
    n_tiers: int = 3,
    labels: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Assign quantile-based agreement tiers to core-level summary metrics."""
    if agreement_col not in metrics_df.columns:
        raise KeyError(f"Missing required column: {agreement_col}")
    out = metrics_df.copy()
    if labels is None:
        labels = [f"Tier {i + 1}" for i in range(int(n_tiers))]
    out["Tier"] = pd.qcut(
        pd.to_numeric(out[agreement_col], errors="coerce"),
        q=int(n_tiers),
        labels=labels,
        duplicates="drop",
    )
    return out


def aggregate_pathology_to_group(diagnosis_str: Optional[str], scheme: str = "standard") -> Optional[str]:
    """Map a raw diagnosis string to a broad or harmonized pathology group."""
    scheme = str(scheme).lower()
    if scheme == "detailed":
        return harmonize_pathology(diagnosis_str)
    if scheme != "standard":
        raise ValueError("scheme must be 'standard' or 'detailed'.")
    detailed = harmonize_pathology(diagnosis_str)
    if detailed is None:
        raw = str(diagnosis_str).strip().lower()
        if raw in {"", "nan"}:
            return None
        return "Normal"
    mapping = {
        "HCC": "HCC",
        "HCC-CC": "Other Malignancies",
        "CCA": "Other Malignancies",
        "Cirrhosis": "Cirrhosis",
        "Hepatitis": "Hepatitis",
        "Steatosis/FLD": "Steatosis/Edema",
        "Fibrosis": "Fibrosis",
        "Normal": "Normal",
    }
    return mapping.get(detailed, detailed)


def sample_cells_fourth_root(
    df: pd.DataFrame,
    group_col: str,
    max_samples: int = 10000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Downsample strata using a fourth-root allocation schedule."""
    if group_col not in df.columns:
        raise KeyError(f"Missing required column: {group_col}")
    counts = df[group_col].value_counts()
    if counts.empty:
        return df.copy()
    root = counts.astype(float) ** 0.25
    scale = float(max_samples) / float(root.max())
    targets = (root * scale).round().astype(int).clip(lower=1)
    sampled = []
    for group, target in targets.items():
        subset = df[df[group_col] == group]
        sampled.append(subset.sample(n=min(int(target), len(subset)), replace=False, random_state=random_state))
    return pd.concat(sampled, axis=0).sample(frac=1.0, random_state=random_state).copy()


def pairwise_shape_divergence(delta_mat: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
    """Compute pairwise divergence between deviation profiles.

    Jensen-Shannon divergence is used when both profiles can be normalized to
    valid non-negative distributions; otherwise the function falls back to an
    L2 distance on the finite entries.
    """
    arr = np.asarray(delta_mat, dtype=float)
    if arr.ndim != 2:
        raise ValueError("delta_mat must be 2D.")
    n = arr.shape[0]
    out = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            a = arr[i].copy()
            b = arr[j].copy()
            mask = np.isfinite(a) & np.isfinite(b)
            if mask.sum() == 0:
                div = np.nan
            else:
                a = np.abs(a[mask])
                b = np.abs(b[mask])
                if a.sum() > 0 and b.sum() > 0:
                    pa = a / a.sum()
                    pb = b / b.sum()
                    m = 0.5 * (pa + pb)
                    div = 0.5 * (entropy(pa, m, base=2) + entropy(pb, m, base=2))
                else:
                    div = float(np.linalg.norm(a - b))
            out[i, j] = out[j, i] = div
    return out
