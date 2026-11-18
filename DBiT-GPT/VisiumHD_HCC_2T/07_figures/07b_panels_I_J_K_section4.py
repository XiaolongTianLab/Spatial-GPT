# HCC_2T Visium HD analysis | step 07b | Panels I, J, K: HCC_2T_4 spatial regions, UMAP, DEG heatmap (+ separate Fig 3 panels)
# Original filename: taskC_section4_figs.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""HCC_2T_4 only: separate high-resolution, text-editable PDF panels for the DBiT vs Visium HD comparison,
plus UMAP and DEG figures for section 4. No 'chance' text on panels."""
import os, sys, glob, json, numpy as np, pandas as pd, scanpy as sc, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.colors import ListedColormap
import matplotlib.patheffects as pe
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
BASE=os.environ['HCC_BASE']; AN=f'{BASE}/analysis'; R=f'{AN}/taskC_compare_dbit/rds'; F=f'{AN}/taskC_compare_dbit/final'; SR=f'{BASE}/spaceranger'
OUT=f'{AN}/section4_figures'; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8,'axes.titlesize':8,
  'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600,'axes.spines.top':False,'axes.spines.right':False})
S='HCC_2T_4'; K='leiden_0.5'; N=50
REG={'NOS-HCC':'#EB545C','SH-HCC':'#38498C','Steatotic HCC':'#A52A2A','Intratumoral fibrous septa':'#5084C2'}
MAP={'7':'NOS-HCC','4':'NOS-HCC','2.0':'NOS-HCC','2.1':'NOS-HCC','0':'NOS-HCC','2.2':'Steatotic HCC','1':'SH-HCC','3':'SH-HCC','5':'Intratumoral fibrous septa','6':'Intratumoral fibrous septa'}
TXID={'NOS-HCC':0,'Intratumoral fibrous septa':1,'SH-HCC':2,'Steatotic HCC':3}
DCOL={0:'#EB545C',1:'#5084C2',2:'#38498C',3:'#A52A2A',4:'#D3D3D3'}
regs=list(REG); cmap=ListedColormap([REG[r] for r in regs])
def save(fig,name):
    for e in ('pdf','png'): fig.savefig(f'{OUT}/{name}.{e}',bbox_inches='tight',pad_inches=0.02)
    plt.close(fig); print('saved',name)
# ---------- data ----------
V=sc.read_h5ad(f'{AN}/taskB_cluster_50um/HCC_2T_joint_50um_clustered.h5ad')
V.obs[K]=V.obs[K].astype(str)
sub=pd.read_csv(f'{F}/visium_cluster2_subcluster_labels.csv',index_col=0)
V.obs['cl']=V.obs[K]; V.obs.loc[sub.index,'cl']='2.'+sub['sub2'].astype(str)
V.obs['region']=V.obs.cl.map(MAP); assert V.obs.region.notna().all()
A=V[V.obs['sample']==S].copy(); o=A.obs
print('section 4 bins',A.n_obs, o.region.value_counts().to_dict())
tx=sc.read_h5ad(f'{R}/dbit_totalRNA_gene.h5ad',backed='r').obs
GT=np.full((N,N),-1); GT[tx.row.values,tx.col.values]=tx.ident.astype(int).values
sf=json.load(open(f'{SR}/{S}/outs/binned_outputs/square_050um/spatial/scalefactors_json.json')); hs=sf['tissue_hires_scalef']
poly=np.load(f'{AN}/taskC_compare_dbit/{S}_dbit_roi_polygon_hires_px_v3.npy'); c0,c1,c3=poly[0],poly[1],poly[3]
ab=(np.c_[o.pxl_col_in_fullres*hs,o.pxl_row_in_fullres*hs]-c0)@np.linalg.inv(np.c_[c1-c0,c3-c0]).T; u,v=ab[:,1],1-ab[:,0]
p=json.load(open(f'{R}/grid_refinement_totalRNA_gene_{S}.json')); t=np.deg2rad(p['rot_deg']); x=(u-0.5)/p['scale']; y=(v-0.5)/p['scale']
uu=np.cos(t)*x-np.sin(t)*y+0.5+p['du']; vv=np.sin(t)*x+np.cos(t)*y+0.5+p['dv']
rr=np.floor(vv*N).astype(int); cc=np.floor(uu*N).astype(int); ok=(rr>=0)&(rr<N)&(cc>=0)&(cc<N)
q=o[ok].copy(); q['dtx']=GT[rr[ok],cc[ok]]; q['uu']=uu[ok]; q['vv']=vv[ok]
qa=q[q.dtx>=0]; agree=(qa.region.map(TXID).values==qa.dtx.values).mean(); print('agreement',round(agree,4),'n',len(qa))  # same definition as the reported 72%
# ---------- panel a: DBiT ROI H&E (native resolution) ----------
he=sys.argv[1]; roi=np.asarray(Image.open(he).convert('RGB')); print('ROI H&E px',roi.shape)
fig,ax=plt.subplots(figsize=(3,3)); ax.imshow(roi,interpolation='none'); ax.axis('off'); save(fig,'panel_a_DBiT_ROI_HE')
# ---------- panel b: DBiT-GPT total RNA clusters ----------
img=np.ones((N,N,3))
for k,col in DCOL.items(): img[GT==k]=mpl.colors.to_rgb(col)
fig,ax=plt.subplots(figsize=(3,3)); ax.imshow(img,interpolation='none'); ax.axis('off'); save(fig,'panel_b_DBiT_GPT_totalRNA_clusters')
# ---------- panel c: Visium HD HCC_2T_4 in DBiT ROI (DBiT palette) ----------
W=3.0; fig=plt.figure(figsize=(W,W)); ax=fig.add_axes([0,0,1,1])
side_pts=W*72*(50.0/4959.0)/p['scale']*1.08
ax.scatter(q.uu,q.vv,c=[REG[r_] for r_ in q.region],s=side_pts**2,marker='s',linewidths=0,rasterized=True)
ax.set_xlim(0,1); ax.set_ylim(1,0); ax.set_aspect('equal'); ax.axis('off'); save(fig,'panel_c_VisiumHD_HCC_2T_4_DBiT_ROI')
# ---------- panel d: whole capture area, dashed ROI, 1 mm scale bar ----------
X=np.c_[o.array_col,o.array_row,np.ones(len(o))]; cx,*_=np.linalg.lstsq(X,o.pxl_col_in_fullres.values*hs,rcond=None); cy,*_=np.linalg.lstsq(X,o.pxl_row_in_fullres.values*hs,rcond=None)
M=np.array([[cx[0],cx[1],cx[2]],[cy[0],cy[1],cy[2]],[0,0,1]]); g=np.full((134,134),np.nan); g[o.array_row.astype(int),o.array_col.astype(int)]=[regs.index(r_) for r_ in o.region]
fig,ax=plt.subplots(figsize=(4,4)); ax.imshow(np.ma.masked_invalid(g),transform=Affine2D(M)+ax.transData,cmap=cmap,vmin=-0.5,vmax=len(regs)-0.5,interpolation='nearest')
ax.add_patch(plt.Polygon(poly,fill=False,ec='k',lw=1.0,ls='--')); xx=o.pxl_col_in_fullres*hs; yy=o.pxl_row_in_fullres*hs; pad=60
ax.set_xlim(xx.min()-pad,xx.max()+pad); ax.set_ylim(yy.max()+pad,yy.min()-pad); ax.set_aspect('equal'); ax.axis('off')
L=1000/(sf['microns_per_pixel']/hs); ax.plot([xx.min(),xx.min()+L],[yy.max()+pad*0.45]*2,color='k',lw=2,solid_capstyle='butt'); ax.text(xx.min()+L/2,yy.max()+pad*0.65,'1 mm',ha='center',va='top',fontsize=7)
save(fig,'panel_d_VisiumHD_HCC_2T_4_whole_capture_area')
# ---------- legend ----------
fig,ax=plt.subplots(figsize=(3.2,1.0)); ax.axis('off')
h=[mpl.patches.Patch(color=REG[r_],label=f"{r_} (Visium {', '.join(sorted(k for k,v_ in MAP.items() if v_==r_))})") for r_ in regs]+[mpl.patches.Patch(color=DCOL[4],label='DBiT unlabelled (cluster 4)')]
ax.legend(handles=h,loc='center',frameon=False,ncol=1); save(fig,'legend_regions')
# ---------- UMAP (section 4 bins on the joint embedding) ----------
U=A.obsm['X_umap']
fig,ax=plt.subplots(figsize=(3.2,3.2)); ax.scatter(U[:,0],U[:,1],c=[REG[r_] for r_ in o.region],s=0.5,linewidths=0,rasterized=True)
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2'); save(fig,'UMAP_HCC_2T_4_DBiT_regions')
cls=sorted(o.cl.unique(),key=lambda s_:float(s_)); t10=[mpl.colors.to_hex(c_) for c_ in plt.get_cmap('tab10').colors]
pal={c_:t10[int(float(c_))] for c_ in cls if '.' not in c_}   # same colours as the joint clustering figure (02)
pal.update({'2.0':'#2CA02C','2.1':'#98DF8A','2.2':'#1B5E20'})   # cluster 2 sub-clusters: shades of the cluster-2 green
fig,ax=plt.subplots(figsize=(3.2,3.2)); ax.scatter(U[:,0],U[:,1],c=[pal[c_] for c_ in o.cl],s=0.5,linewidths=0,rasterized=True)
for c_ in cls:
    if c_.startswith('2.'): continue
    m=np.median(U[(o.cl==c_).values],axis=0); ax.text(m[0],m[1],c_,fontsize=7,weight='bold',ha='center',va='center',path_effects=[pe.withStroke(linewidth=2,foreground='w')])
m=np.median(U[o.cl.str.startswith('2.').values],axis=0); ax.text(m[0],m[1],'2.0–2.2',fontsize=7,weight='bold',ha='center',va='center',path_effects=[pe.withStroke(linewidth=2,foreground='w')])
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2'); save(fig,'UMAP_HCC_2T_4_Visium_clusters')
fig,ax=plt.subplots(figsize=(1.6,2.4)); ax.axis('off'); ax.legend(handles=[mpl.patches.Patch(color=pal[c_],label=f'{c_} → {MAP[c_]}') for c_ in cls],loc='center',frameon=False,fontsize=6.5); save(fig,'legend_Visium_clusters')
# ---------- DEG (section 4 only): by DBiT-matched region, and by Visium cluster ----------
A.obs['region']=pd.Categorical(o.region,categories=regs); A.obs['cl']=pd.Categorical(o.cl,categories=cls)
sc.tl.rank_genes_groups(A,'region',method='wilcoxon',layer='log1p',use_raw=False,pts=True,key_added='deg_region')
dr=sc.get.rank_genes_groups_df(A,None,key='deg_region'); dr.to_csv(f'{OUT}/DEG_HCC_2T_4_by_region_all.csv',index=False)
sig=dr[(dr.pvals_adj<0.01)&(dr.logfoldchanges>0.5)]
top=[]; [top.extend([g_ for g_ in sig[sig.group==r_].names.head(40) if g_ not in top][:10]) for r_ in regs]
sig.groupby('group',observed=True).head(50).to_csv(f'{OUT}/DEG_HCC_2T_4_by_region_top50.csv',index=False)
print('DEG top genes:',{r_:list(sig[sig.group==r_].names.head(10)) for r_ in regs})
rng=np.random.default_rng(0); idx=np.concatenate([rng.choice(np.where(A.obs.region==r_)[0],min(400,(A.obs.region==r_).sum()),replace=False) for r_ in regs])
Xg=A[:,top].layers['log1p']; Xg=Xg.toarray() if hasattr(Xg,'toarray') else np.asarray(Xg)
Z=(Xg-Xg.mean(0))/(Xg.std(0)+1e-9); Z=np.clip(Z,-2.5,2.5)[idx].T
fig=plt.figure(figsize=(4.6,0.12*len(top)+0.6)); gs=fig.add_gridspec(2,2,height_ratios=[0.035*len(top)/10,1],width_ratios=[1,0.03],hspace=0.03,wspace=0.03)
axb=fig.add_subplot(gs[0,0]); lab=A.obs.region.values[idx]; axb.imshow(np.array([[mpl.colors.to_rgb(REG[l_]) for l_ in lab]]),aspect='auto',interpolation='nearest'); axb.axis('off')
pos=0
for r_ in regs:
    n_=(lab==r_).sum(); axb.text(pos+n_/2,-0.9,r_.replace('Intratumoral fibrous septa','Fibrous septa'),ha='center',va='bottom',fontsize=6.5); pos+=n_
axh=fig.add_subplot(gs[1,0]); im=axh.imshow(Z,aspect='auto',cmap='RdBu_r',vmin=-2.5,vmax=2.5,interpolation='nearest'); axh.set_xticks([])
axh.set_yticks(range(len(top))); axh.set_yticklabels(top,fontsize=6,style='italic'); [s_.set_visible(False) for s_ in axh.spines.values()]
for b_ in np.cumsum([(lab==r_).sum() for r_ in regs])[:-1]: axh.axvline(b_-0.5,color='w',lw=0.8)
cb=fig.colorbar(im,cax=fig.add_subplot(gs[1,1])); cb.set_label('Scaled expression',fontsize=6.5); cb.ax.tick_params(labelsize=6)
save(fig,'DEG_heatmap_HCC_2T_4_by_DBiT_region')
sc.tl.rank_genes_groups(A,'cl',method='wilcoxon',layer='log1p',use_raw=False,key_added='deg_cl')
dc=sc.get.rank_genes_groups_df(A,None,key='deg_cl'); dc=dc[(dc.pvals_adj<0.01)&(dc.logfoldchanges>0.5)]; dc.groupby('group',observed=True).head(50).to_csv(f'{OUT}/DEG_HCC_2T_4_by_Visium_cluster_top50.csv',index=False)
tg=[]; [tg.extend([g_ for g_ in dc[dc.group==c_].names.head(20) if g_ not in tg][:4]) for c_ in cls]
A.uns['cl_colors']=[pal[c_] for c_ in cls]
dp=sc.pl.dotplot(A,tg,groupby='cl',layer='log1p',standard_scale='var',size_title='Fraction of bins\nin group (%)',colorbar_title='Mean expression\nin group (scaled)',show=False,return_fig=True); dp.make_figure()
f_=dp.fig; [a_.set_xticklabels(a_.get_xticklabels(),style='italic') for a_ in f_.axes if a_.get_xticklabels()]; save(f_,'DEG_dotplot_HCC_2T_4_by_Visium_cluster')
pd.DataFrame([dict(sample=S,n_bins_compared=len(qa),agreement=agree)]).to_csv(f'{OUT}/agreement_HCC_2T_4.csv',index=False)
os.system(f'cp {OUT}/* .')
