# HCC_2T Visium HD analysis | step 02a | Per-bin UMI / gene counts at 50 um, QC maps; writes per-section raw h5ad used by step 03
# Original filename: taskA_spatial_qc_50um.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""Task A — spatial QC of Visium HD HCC_2T_1 / HCC_2T_4 at 50 um bin resolution.
Reads Space Ranger 4.0.1 outs/binned_outputs/square_050um (filtered = bins under tissue),
plots UMI and detected-gene counts per 50 um bin on tissue coordinates over the H&E
(Space Ranger hires image, registered to the CytAssist/slide frame), and writes QC tables.
"""
import json, sys, os
import numpy as np, pandas as pd, scanpy as sc, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.colors import LogNorm
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

BASE = os.environ['HCC_BASE']+'/spaceranger'
OUTD = os.environ['HCC_BASE']+'/analysis/taskA_qc_50um'
os.makedirs(OUTD, exist_ok=True)
SAMPLES = ['HCC_2T_4', 'HCC_2T_1']
SECTION = {'HCC_2T_4': 'adjacent to DBiT', 'HCC_2T_1': '+3 sections'}

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'savefig.dpi': 300})

def load(s):
    d = f'{BASE}/{s}/outs/binned_outputs/square_050um'
    a = sc.read_10x_h5(f'{d}/filtered_feature_bc_matrix.h5'); a.var_names_make_unique()
    pos = pd.read_parquet(f'{d}/spatial/tissue_positions.parquet').set_index('barcode')
    sf = json.load(open(f'{d}/spatial/scalefactors_json.json'))
    a.obs = a.obs.join(pos, how='left')
    a.obs['total_counts'] = np.asarray(a.X.sum(1)).ravel()
    a.obs['n_genes'] = np.asarray((a.X > 0).sum(1)).ravel()
    mt = a.var_names.str.upper().str.startswith('MT-')
    a.obs['pct_mt'] = (np.asarray(a[:, mt].X.sum(1)).ravel() / np.maximum(a.obs.total_counts, 1) * 100) if mt.any() else np.nan
    img = np.asarray(Image.open(f'{BASE}/{s}/outs/spatial/tissue_hires_image.png').convert('RGB'))
    return a, sf, img, int(mt.sum())

def grid_affine(obs, scale):
    """Least-squares affine (array_col, array_row) -> hires pixel (x, y)."""
    X = np.c_[obs.array_col, obs.array_row, np.ones(len(obs))]
    px = obs.pxl_col_in_fullres.values * scale; py = obs.pxl_row_in_fullres.values * scale
    cx, *_ = np.linalg.lstsq(X, px, rcond=None); cy, *_ = np.linalg.lstsq(X, py, rcond=None)
    resid = np.sqrt((X @ cx - px) ** 2 + (X @ cy - py) ** 2)
    return np.array([[cx[0], cx[1], cx[2]], [cy[0], cy[1], cy[2]], [0, 0, 1]]), resid.max()

def grid_of(obs, col):
    g = np.full((obs.array_row.max() + 1, obs.array_col.max() + 1), np.nan)
    g[obs.array_row.values, obs.array_col.values] = obs[col].values
    return g

def draw_bins(ax, obs, col, M, **kw):
    g = grid_of(obs, col)
    return ax.imshow(np.ma.masked_invalid(g), transform=Affine2D(M) + ax.transData, interpolation='nearest', **kw)

def crop_box(obs, scale, pad_px):
    x = obs.pxl_col_in_fullres * scale; y = obs.pxl_row_in_fullres * scale
    return x.min() - pad_px, x.max() + pad_px, y.min() - pad_px, y.max() + pad_px

def scalebar(ax, um_per_px, x0, y1, length_um=1000):
    L = length_um / um_per_px
    ax.plot([x0, x0 + L], [y1, y1], color='k', lw=2.2, solid_capstyle='butt', zorder=5)
    ax.text(x0 + L / 2, y1 - 40, '1 mm', ha='center', va='bottom', fontsize=7, zorder=5,
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5))

rows, data = [], {}
for s in SAMPLES:
    a, sf, img, n_mt = load(s)
    hs = sf['tissue_hires_scalef']; um_px_full = sf['microns_per_pixel']; um_px = um_px_full / hs
    M, maxres = grid_affine(a.obs, hs)
    data[s] = (a, sf, img, M, um_px)
    o = a.obs
    # edge-effect check: distance (in bins) to the capture-area border
    R, C = o.array_row.max(), o.array_col.max()
    o['edge_dist_bins'] = np.minimum.reduce([o.array_row, R - o.array_row, o.array_col, C - o.array_col])
    edge = o.edge_dist_bins < 2
    rows.append(dict(sample=s, n_bins_under_tissue=len(o), n_genes_in_panel=a.n_vars,
        median_umi=o.total_counts.median(), mean_umi=o.total_counts.mean(),
        q05_umi=o.total_counts.quantile(.05), q95_umi=o.total_counts.quantile(.95),
        median_genes=o.n_genes.median(), mean_genes=o.n_genes.mean(),
        frac_bins_lt500_umi=(o.total_counts < 500).mean(), frac_bins_lt200_genes=(o.n_genes < 200).mean(),
        median_umi_outer2bins=o.total_counts[edge].median(), median_umi_interior=o.total_counts[~edge].median(),
        n_mt_genes=n_mt, median_pct_mt=float(np.nanmedian(o.pct_mt)) if n_mt else np.nan,
        bin_size_um=sf.get('bin_size_um'), um_per_hires_px=um_px, affine_max_resid_px=maxres))
    o[['array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres', 'total_counts', 'n_genes', 'pct_mt', 'edge_dist_bins']].to_csv(f'{OUTD}/{s}_bins_50um_qc.csv.gz')
    a.write_h5ad(f'{OUTD}/{s}_square_050um_raw.h5ad')
qc = pd.DataFrame(rows).set_index('sample'); qc.T.to_csv(f'{OUTD}/qc_summary_50um.csv'); print(qc.T.to_string())

# shared colour limits across samples so maps are directly comparable
allu = np.concatenate([data[s][0].obs.total_counts for s in SAMPLES]); allg = np.concatenate([data[s][0].obs.n_genes for s in SAMPLES])
u_lo, u_hi = np.percentile(allu, [1, 99]); g_lo, g_hi = np.percentile(allg, [1, 99])

fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), gridspec_kw=dict(wspace=0.05, hspace=0.18))
for i, s in enumerate(SAMPLES):
    a, sf, img, M, um_px = data[s]; o = a.obs
    x0, x1, y0, y1 = crop_box(o, sf['tissue_hires_scalef'], pad_px=150 / um_px)
    gray = np.dot(img[..., :3], [0.299, 0.587, 0.114])
    for j, ax in enumerate(axes[i]):
        if j in (0, 3): ax.imshow(img if j == 0 else gray, cmap=None if j == 0 else 'gray', vmin=None if j == 0 else 0, vmax=None if j == 0 else 255)
        if j == 1: im1 = draw_bins(ax, o, 'total_counts', M, cmap='magma', norm=LogNorm(u_lo, u_hi))
        if j == 2: im2 = draw_bins(ax, o, 'n_genes', M, cmap='viridis', vmin=g_lo, vmax=g_hi)
        if j == 3: draw_bins(ax, o, 'total_counts', M, cmap='magma', norm=LogNorm(u_lo, u_hi), alpha=0.55)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_aspect('equal'); ax.axis('off')
        scalebar(ax, um_px, x0 + 0.05 * (x1 - x0), y1 - 0.035 * (y1 - y0))
    axes[i, 0].text(-0.06, 0.5, f'{s} ({SECTION[s]})\nn = {len(o):,} bins', transform=axes[i, 0].transAxes, rotation=90, ha='right', va='center', fontsize=8)
fig.suptitle('HCC_2T Visium HD, 50 µm bins under tissue', x=0.12, ha='left', y=0.99, fontsize=8)
for j, t in enumerate(['H&E, capture area', 'UMIs per bin', 'Genes per bin', 'UMIs over H&E']):
    axes[0, j].set_title(t, loc='left')
cb1 = fig.colorbar(im1, ax=axes[:, 1], orientation='horizontal', fraction=0.035, pad=0.02, extend='both')
ut = [t_ for t_ in [1000, 2000, 5000, 10000] if u_lo <= t_ <= u_hi]
cb1.set_ticks(ut); cb1.set_ticklabels([f'{v/1000:g}k' if v >= 1000 else f'{v:g}' for v in ut]); cb1.minorticks_off()
cb1.set_label(f'UMIs per bin, log scale\n(range {u_lo:,.0f}–{u_hi:,.0f})', fontsize=7)
cb2 = fig.colorbar(im2, ax=axes[:, 2], orientation='horizontal', fraction=0.035, pad=0.02, extend='both')
cb2.set_ticks([v for v in [1000, 2000, 3000, 4000] if g_lo <= v <= g_hi])
cb2.set_label(f'Genes per bin\n(range {g_lo:,.0f}–{g_hi:,.0f})', fontsize=7)
for cb in (cb1, cb2): cb.ax.tick_params(labelsize=6)
print('colour limits UMI', round(u_lo,1), round(u_hi,1), 'genes', round(g_lo,1), round(g_hi,1))
for ext in ('png', 'pdf'): fig.savefig(f'{OUTD}/Fig_TaskA_spatial_UMI_genes_50um.{ext}', bbox_inches='tight')

# distributions + UMI vs genes
fig2, ax2 = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.42))
cols = {'HCC_2T_1': '#3B6FB6', 'HCC_2T_4': '#D08C2B'}
for s in SAMPLES:
    o = data[s][0].obs
    ax2[0].hist(np.log10(o.total_counts), bins=80, histtype='step', color=cols[s], lw=1.2, label=f'{s} (median {o.total_counts.median():,.0f})')
    ax2[1].hist(o.n_genes, bins=80, histtype='step', color=cols[s], lw=1.2, label=f'{s} (median {o.n_genes.median():,.0f})')
    ax2[2].scatter(o.total_counts, o.n_genes, s=0.3, alpha=0.25, color=cols[s], rasterized=True, label=s)
ax2[0].set_xlabel('UMIs per 50 µm bin'); ax2[0].set_xticks([2, 3, 4, 5]); ax2[0].set_xticklabels(['100', '1k', '10k', '100k'])
ax2[1].set_xlabel('Genes detected per 50 µm bin'); ax2[2].set_xscale('log'); ax2[2].set_xlabel('UMIs per bin'); ax2[2].set_ylabel('Genes per bin')
for k in (0, 1): ax2[k].set_ylabel('Bins'); ax2[k].legend(frameon=False, fontsize=6, loc='upper left')
ax2[0].set_title('UMI depth matched', loc='left'); ax2[1].set_title('Gene detection matched', loc='left'); ax2[2].set_title('Genes rise with UMI depth', loc='left')
for ext in ('png', 'pdf'): fig2.savefig(f'{OUTD}/Fig_TaskA_distributions_50um.{ext}', bbox_inches='tight')
os.system(f'cp {OUTD}/Fig_TaskA_* {OUTD}/qc_summary_50um.csv .')
print('versions: scanpy', sc.__version__, 'numpy', np.__version__, 'pandas', pd.__version__, 'matplotlib', mpl.__version__)
