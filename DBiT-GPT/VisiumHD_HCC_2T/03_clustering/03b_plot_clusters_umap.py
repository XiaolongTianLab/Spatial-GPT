# HCC_2T Visium HD analysis | step 03b | Spatial cluster + UMAP figure from the saved clustering (no re-clustering)
# Original filename: taskB_figs_v2.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')

"""Task B Fig B1 re-render (no re-clustering): reads HCC_2T_joint_50um_clustered.h5ad; HCC_2T_4 (adjacent to DBiT) first; scale-bar label below bar."""
import os, json, numpy as np, pandas as pd, anndata as ad, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.colors import ListedColormap
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
BASE=os.environ['HCC_BASE']; SR=f'{BASE}/spaceranger'; OUT=f'{BASE}/analysis/taskB_cluster_50um'
S=['HCC_2T_4','HCC_2T_1']; SECTION={'HCC_2T_4':'adjacent to DBiT','HCC_2T_1':'+3 sections'}; MAIN=0.5; K=f'leiden_{MAIN}'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.titlesize':8,'axes.labelsize':8,
  'legend.fontsize':7,'xtick.labelsize':6,'ytick.labelsize':6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
A=ad.read_h5ad(f'{OUT}/HCC_2T_joint_50um_clustered.h5ad',backed='r'); obs=A.obs.copy(); u=np.asarray(A.obsm['X_umap']); nobs,nvar=A.shape
cats=list(obs[K].cat.categories); ncl=len(cats); pal=list(plt.get_cmap('tab10').colors)[:ncl]; cmap=ListedColormap(pal)
def affine(o,hs):
    X=np.c_[o.array_col,o.array_row,np.ones(len(o))]
    cx,*_=np.linalg.lstsq(X,o.pxl_col_in_fullres.values*hs,rcond=None); cy,*_=np.linalg.lstsq(X,o.pxl_row_in_fullres.values*hs,rcond=None)
    return np.array([[cx[0],cx[1],cx[2]],[cy[0],cy[1],cy[2]],[0,0,1]])
fig,ax=plt.subplots(1,3,figsize=(7.2,2.8),gridspec_kw=dict(width_ratios=[1,1,1.05],wspace=0.08))
for i,s in enumerate(S):
    sf=json.load(open(f'{SR}/{s}/outs/binned_outputs/square_050um/spatial/scalefactors_json.json')); hs=sf['tissue_hires_scalef']
    o=obs[obs['sample']==s]; M=affine(o,hs); g=np.full((134,134),np.nan); g[o.array_row.values.astype(int),o.array_col.values.astype(int)]=o[K].cat.codes.values
    a=ax[i]; a.imshow(np.ma.masked_invalid(g),transform=Affine2D(M)+a.transData,cmap=cmap,vmin=-0.5,vmax=ncl-0.5,interpolation='nearest')
    x=o.pxl_col_in_fullres*hs; y=o.pxl_row_in_fullres*hs; pad=80
    a.set_xlim(x.min()-pad,x.max()+pad); a.set_ylim(y.max()+pad,y.min()-pad); a.set_aspect('equal'); a.axis('off')
    um=sf['microns_per_pixel']/hs; L=1000/um; x0=x.min(); y1=y.max()+pad*0.3
    a.plot([x0,x0+L],[y1,y1],color='k',lw=2,solid_capstyle='butt'); a.text(x0+L/2,y1+pad*0.15,'1 mm',ha='center',va='top',fontsize=6)
    a.set_title(f'{s}\n({SECTION[s]})',loc='left')
codes=obs[K].cat.codes.values
ax[2].scatter(u[:,0],u[:,1],c=[pal[c] for c in codes],s=0.4,alpha=0.6,rasterized=True,linewidths=0)
for cl in range(ncl):
    m=np.median(u[codes==cl],axis=0); ax[2].text(m[0],m[1],cats[cl],fontsize=7,ha='center',va='center',weight='bold')
ax[2].set_xticks([]); ax[2].set_yticks([]); ax[2].set_xlabel('UMAP 1'); ax[2].set_ylabel('UMAP 2'); ax[2].set_title('Joint UMAP\n(both sections)',loc='left')
h=[mpl.patches.Patch(color=pal[c],label=cats[c]) for c in range(ncl)]
fig.legend(handles=h,loc='lower center',ncol=ncl,frameon=False,fontsize=7,bbox_to_anchor=(0.45,-0.08),title=f'Leiden cluster (resolution {MAIN})',title_fontsize=7)
fig.suptitle(f'Shared Leiden clusters on 50 µm bins (n = {nobs:,} bins, {nvar:,} genes)',x=0.02,ha='left',y=1.04,fontsize=8)
for e in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskB_spatial_clusters_UMAP_res{MAIN}.{e}',bbox_inches='tight')
print(nobs,nvar,ncl, obs.groupby('sample',observed=True).size().to_dict())
