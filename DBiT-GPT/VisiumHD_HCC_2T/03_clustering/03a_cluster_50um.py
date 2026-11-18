# HCC_2T Visium HD analysis | step 03a | Joint normalisation, HVG, PCA, kNN graph, UMAP, Leiden clustering (both sections)
# Original filename: taskB_cluster_50um.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""Task B — joint clustering of Visium HD HCC_2T_1 / HCC_2T_4 at 50 um bins (Scanpy).
Input: Task A per-sample raw-count h5ad (Space Ranger 4.0.1 square_050um, bins under tissue).
Edge bins (outer 2 rings, ~100 um) are flagged (is_edge), not removed; their cluster enrichment is reported.
"""
import os, json, numpy as np, pandas as pd, scanpy as sc, anndata as ad, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.colors import ListedColormap
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
sc.settings.verbosity = 1
BASE=os.environ['HCC_BASE']; SR=f'{BASE}/spaceranger'
A=f'{BASE}/analysis/taskA_qc_50um'; OUT=f'{BASE}/analysis/taskB_cluster_50um'; os.makedirs(OUT,exist_ok=True)
S=['HCC_2T_1','HCC_2T_4']; RES=[0.3,0.5,0.8]; MAIN=0.5; SEED=0
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.titlesize':8,'axes.labelsize':8,
  'legend.fontsize':7,'xtick.labelsize':6,'ytick.labelsize':6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
log=open(f'{OUT}/taskB_log.txt','w')
def P(*a):
    s=' '.join(str(x) for x in a); print(s); log.write(s+'\n'); log.flush()

# ---------- load, flag, filter ----------
ads=[]; geo={}
for s in S:
    a=sc.read_h5ad(f'{A}/{s}_square_050um_raw.h5ad'); a.obs['sample']=s
    R,C=a.obs.array_row.max(),a.obs.array_col.max()
    a.obs['edge_dist_bins']=np.minimum.reduce([a.obs.array_row,R-a.obs.array_row,a.obs.array_col,C-a.obs.array_col])
    a.obs['is_edge']=a.obs.edge_dist_bins<2
    sf=json.load(open(f'{SR}/{s}/outs/binned_outputs/square_050um/spatial/scalefactors_json.json'))
    img=np.asarray(Image.open(f'{SR}/{s}/outs/spatial/tissue_hires_image.png').convert('RGB'))
    geo[s]=(sf,img)
    n0=a.n_obs; keep=(a.obs.total_counts>=500)&(a.obs.n_genes>=200)
    P(s,'bins',n0,'edge bins',int(a.obs.is_edge.sum()),f'({a.obs.is_edge.mean():.1%})','removed low-quality',int((~keep).sum()))
    a=a[keep].copy(); a.obs_names=[f'{s}_{b}' for b in a.obs_names]; ads.append(a)
adata=ad.concat(ads,join='outer',merge='same'); adata.obs['sample']=adata.obs['sample'].astype('category')
sc.pp.filter_genes(adata,min_cells=10); P('joint',adata.shape)
adata.layers['counts']=adata.X.copy()
sc.pp.normalize_total(adata,target_sum=1e4); sc.pp.log1p(adata); adata.layers['log1p']=adata.X.copy()
sc.pp.highly_variable_genes(adata,n_top_genes=3000,flavor='seurat',batch_key='sample'); P('HVG',int(adata.var.highly_variable.sum()))
ad_h=adata[:,adata.var.highly_variable].copy(); sc.pp.scale(ad_h,max_value=10)
sc.tl.pca(ad_h,n_comps=50,random_state=SEED); adata.obsm['X_pca']=ad_h.obsm['X_pca']; adata.uns['pca']=ad_h.uns['pca']
sc.pp.neighbors(adata,n_neighbors=15,n_pcs=30,random_state=SEED); sc.tl.umap(adata,random_state=SEED)
for r in RES:
    sc.tl.leiden(adata,resolution=r,key_added=f'leiden_{r}',flavor='igraph',n_iterations=2,directed=False,random_state=SEED)
    P('leiden',r,'n_clusters',adata.obs[f'leiden_{r}'].nunique())

# ---------- cluster stats: edge enrichment & sample mixing ----------
base_edge=adata.obs.is_edge.mean(); rows=[]
for r in RES:
    k=f'leiden_{r}'
    for cl,g in adata.obs.groupby(k,observed=True):
        rows.append(dict(resolution=r,cluster=cl,n_bins=len(g),frac_HCC_2T_1=(g['sample']=='HCC_2T_1').mean(),
            frac_edge=g.is_edge.mean(),edge_enrichment=g.is_edge.mean()/base_edge,median_umi=g.total_counts.median(),median_genes=g.n_genes.median()))
st=pd.DataFrame(rows); st.to_csv(f'{OUT}/cluster_stats_all_res.csv',index=False); P(st[st.resolution==MAIN].to_string(index=False))

# ---------- markers at MAIN resolution ----------
K=f'leiden_{MAIN}'
sc.tl.rank_genes_groups(adata,K,method='wilcoxon',layer='log1p',use_raw=False,pts=True)
mk=sc.get.rank_genes_groups_df(adata,None); mk=mk[(mk.pvals_adj<0.01)&(mk.logfoldchanges>0.5)]
mk.groupby('group',observed=True).head(25).to_csv(f'{OUT}/markers_top25_{K}.csv',index=False)
top=mk.groupby('group',observed=True).head(8).groupby('group',observed=True)['names'].apply(lambda x:', '.join(x))
P('top markers:'); [P(' ',g,':',v) for g,v in top.items()]

# ---------- figures ----------
ncl=adata.obs[K].nunique(); pal=list(plt.get_cmap('tab20').colors)[:ncl] if ncl>10 else list(plt.get_cmap('tab10').colors)[:ncl]
cmap=ListedColormap(pal); adata.uns[f'{K}_colors']=[mpl.colors.to_hex(c) for c in pal]
def affine(o,hs):
    X=np.c_[o.array_col,o.array_row,np.ones(len(o))]
    cx,*_=np.linalg.lstsq(X,o.pxl_col_in_fullres.values*hs,rcond=None); cy,*_=np.linalg.lstsq(X,o.pxl_row_in_fullres.values*hs,rcond=None)
    return np.array([[cx[0],cx[1],cx[2]],[cy[0],cy[1],cy[2]],[0,0,1]])
def spatial_cat(ax,s,key,cm,n,show_he=False):
    sf,img=geo[s]; hs=sf['tissue_hires_scalef']; o=adata.obs[adata.obs['sample']==s]
    M=affine(o,hs); g=np.full((134,134),np.nan); g[o.array_row.values.astype(int),o.array_col.values.astype(int)]=o[key].cat.codes.values
    if show_he: ax.imshow(img)
    ax.imshow(np.ma.masked_invalid(g),transform=Affine2D(M)+ax.transData,cmap=cm,vmin=-0.5,vmax=n-0.5,interpolation='nearest')
    x=o.pxl_col_in_fullres*hs; y=o.pxl_row_in_fullres*hs; pad=60
    ax.set_xlim(x.min()-pad,x.max()+pad); ax.set_ylim(y.max()+pad,y.min()-pad); ax.set_aspect('equal'); ax.axis('off')
    um=sf['microns_per_pixel']/hs; L=1000/um; x0=x.min(); y1=y.max()+pad*0.6
    ax.plot([x0,x0+L],[y1,y1],color='k',lw=2,solid_capstyle='butt'); ax.text(x0+L/2,y1,'1 mm',ha='center',va='bottom',fontsize=6)

# Fig B1: spatial clusters (both samples) + UMAP
fig,ax=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(width_ratios=[1,1,1.05],wspace=0.08))
for i,s in enumerate(S): spatial_cat(ax[i],s,K,cmap,ncl); ax[i].set_title(f'{s}',loc='left')
u=adata.obsm['X_umap']; codes=adata.obs[K].cat.codes.values
ax[2].scatter(u[:,0],u[:,1],c=[pal[c] for c in codes],s=0.4,alpha=0.6,rasterized=True,linewidths=0)
for cl in range(ncl):
    m=np.median(u[codes==cl],axis=0); ax[2].text(m[0],m[1],adata.obs[K].cat.categories[cl],fontsize=7,ha='center',va='center',weight='bold')
ax[2].set_xticks([]); ax[2].set_yticks([]); ax[2].set_xlabel('UMAP 1'); ax[2].set_ylabel('UMAP 2'); ax[2].set_title('Joint UMAP, both sections',loc='left')
h=[mpl.patches.Patch(color=pal[c],label=adata.obs[K].cat.categories[c]) for c in range(ncl)]
fig.legend(handles=h,loc='lower center',ncol=min(ncl,10),frameon=False,fontsize=7,bbox_to_anchor=(0.45,-0.06),title=f'Leiden cluster (resolution {MAIN})',title_fontsize=7)
fig.suptitle(f'Shared Leiden clusters on 50 µm bins (n = {adata.n_obs:,} bins, {adata.n_vars:,} genes)',x=0.02,ha='left',y=1.02,fontsize=8)
for e in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskB_spatial_clusters_UMAP_res{MAIN}.{e}',bbox_inches='tight')

# Fig B2: resolution comparison (diagnostic)
fig,ax=plt.subplots(2,3,figsize=(7.2,5.0),gridspec_kw=dict(wspace=0.05,hspace=0.12))
for j,r in enumerate(RES):
    k=f'leiden_{r}'; n=adata.obs[k].nunique(); cm=ListedColormap(list(plt.get_cmap('tab20').colors)[:n])
    for i,s in enumerate(S): spatial_cat(ax[i,j],s,k,cm,n)
    ax[0,j].set_title(f'Resolution {r}: {n} clusters',loc='left')
for i,s in enumerate(S): ax[i,0].text(-0.04,0.5,s,transform=ax[i,0].transAxes,rotation=90,ha='right',va='center')
for e in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskB_resolution_comparison.{e}',bbox_inches='tight')

# Fig B3: UMAP by sample / edge / UMI + edge enrichment per cluster
fig,ax=plt.subplots(1,4,figsize=(7.2,2.0),gridspec_kw=dict(wspace=0.3,width_ratios=[1,1,1,1.2]))
o=adata.obs; cs={'HCC_2T_1':'#3B6FB6','HCC_2T_4':'#D08C2B'}
idx=np.random.default_rng(0).permutation(adata.n_obs)
ax[0].scatter(u[idx,0],u[idx,1],c=[cs[x] for x in o['sample'].values[idx]],s=0.3,alpha=0.5,rasterized=True,linewidths=0); ax[0].set_title('Sections intermix',loc='left')
ax[0].legend(handles=[mpl.patches.Patch(color=v,label=k) for k,v in cs.items()],frameon=False,fontsize=6,loc='lower left')
e=o.is_edge.values; ax[1].scatter(u[~e,0],u[~e,1],c='0.85',s=0.3,rasterized=True,linewidths=0); ax[1].scatter(u[e,0],u[e,1],c='#C0392B',s=0.6,rasterized=True,linewidths=0)
ax[1].set_title('Edge bins (outer 100 µm)',loc='left')
sca=ax[2].scatter(u[:,0],u[:,1],c=np.log10(o.total_counts),cmap='magma',s=0.3,rasterized=True,linewidths=0); ax[2].set_title('log10 UMIs per bin',loc='left')
cb=fig.colorbar(sca,ax=ax[2],fraction=0.05,pad=0.02); cb.ax.tick_params(labelsize=6)
for a_ in ax[:3]: a_.set_xticks([]); a_.set_yticks([]); a_.set_xlabel('UMAP 1'); a_.set_ylabel('UMAP 2')
sm=st[st.resolution==MAIN]
ax[3].bar(sm.cluster.astype(str),sm.edge_enrichment,color=[pal[list(adata.obs[K].cat.categories).index(c)] for c in sm.cluster])
ax[3].axhline(1,color='0.5',lw=0.6); ax[3].set_xlabel('Leiden cluster'); ax[3].set_ylabel('Edge-bin enrichment'); ax[3].set_title('Edge bins per cluster',loc='left')
for e_ in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskB_UMAP_diagnostics.{e_}',bbox_inches='tight')

# Fig B4: canonical marker dotplot
canon={'Hepatocyte':['ALB','APOA1','APOC3','SERPINA1'],'Pericentral':['GLUL','CYP2E1','CYP1A2','OAT'],'Periportal':['SDS','HAL','CPS1','ASS1'],
 'HCC / tumour':['GPC3','AFP','AKR1B10','SPINK1','TDO2','CYP2B6'],'Lipid / steatosis':['PLIN2','APOA4','CIDEA','FABP4'],
 'Fibrous stroma':['COL1A1','COL3A1','DCN','LUM','ACTA2'],'Ductular':['KRT7','KRT19','EPCAM'],'Endothelial':['PECAM1','VWF','CD34'],
 'Immune':['PTPRC','CD74','CD68','CD3E','IGKC','IGHG1']}
canon={k:[g for g in v if g in adata.var_names] for k,v in canon.items()}; canon={k:v for k,v in canon.items() if v}
dp=sc.pl.dotplot(adata,canon,groupby=K,layer='log1p',standard_scale='var',show=False,figsize=(7.2,2.8))
plt.gcf().savefig(f'{OUT}/Fig_TaskB_marker_dotplot_res{MAIN}.png',bbox_inches='tight'); plt.gcf().savefig(f'{OUT}/Fig_TaskB_marker_dotplot_res{MAIN}.pdf',bbox_inches='tight')
mean_expr=pd.DataFrame({cl:np.asarray(adata[adata.obs[K]==cl][:,sum(canon.values(),[])].layers['log1p'].mean(0)).ravel() for cl in adata.obs[K].cat.categories},index=sum(canon.values(),[]))
mean_expr.to_csv(f'{OUT}/canonical_marker_mean_log1p_{K}.csv')

adata.write_h5ad(f'{OUT}/HCC_2T_joint_50um_clustered.h5ad')
P('versions scanpy',sc.__version__,'anndata',ad.__version__,'numpy',np.__version__,'pandas',pd.__version__)
os.system(f'cp {OUT}/Fig_TaskB_* {OUT}/*.csv {OUT}/taskB_log.txt .')
