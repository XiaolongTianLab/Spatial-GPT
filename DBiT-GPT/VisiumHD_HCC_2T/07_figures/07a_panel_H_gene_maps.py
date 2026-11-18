# HCC_2T Visium HD analysis | step 07a | Panel H: DBiT-GPT vs Visium HD gene maps (HCC_2T_4), numeric colour bars, 1 mm scale bar
# Original filename: taskC_gene_maps_v5_numeric.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""Task C final analyses/figures with DBiT-GPT .rds:
 A) similarity summary: whole-tissue pseudobulk scatter; centred cluster-pseudobulk correlation heatmaps; spot-level r (200 um) for region-variable genes vs shuffled
 B) side-by-side spatial maps of top concordant genes (DBiT native 100 um vs Visium summed under each DBiT spot), HCC_2T_4 and HCC_2T_1
 C) Visium cluster 2 sub-clustering to locate the DBiT 'Steatotic HCC' region"""
import os, json, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import pearsonr
BASE=os.environ['HCC_BASE']; AN=f'{BASE}/analysis'; R=f'{AN}/taskC_compare_dbit/rds'; SR=f'{BASE}/spaceranger'
OUT=f'{AN}/taskC_compare_dbit/final'; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'legend.fontsize':6,
  'xtick.labelsize':6,'ytick.labelsize':6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
K='leiden_0.5'; N=50; S=['HCC_2T_4','HCC_2T_1']
NM={'mRNA':{'0':'NOS-HCC','1':'Fibrous septa','2':'SH-HCC'},'totalRNA_gene':{'0':'NOS-HCC','1':'Fibrous septa','2':'SH-HCC','3':'Steatotic HCC','4':'unlabelled'}}
PAN={'mRNA':'DBiT-GPT mRNA','totalRNA_gene':'DBiT-GPT total RNA (exon)'}
V=sc.read_h5ad(f'{AN}/taskB_cluster_50um/HCC_2T_joint_50um_clustered.h5ad'); V.obs[K]=V.obs[K].astype(str); Vc=V.layers['counts'].tocsr()
D={m:sc.read_h5ad(f'{R}/dbit_{m}.h5ad') for m in ['mRNA','totalRNA_gene']}
# ---------- helpers (same geometry as refinement script) ----------
def uv_for(s):
    sf=json.load(open(f'{SR}/{s}/outs/binned_outputs/square_050um/spatial/scalefactors_json.json')); hs=sf['tissue_hires_scalef']
    poly=np.load(f'{AN}/taskC_compare_dbit/{s}_dbit_roi_polygon_hires_px_v3.npy'); c0,c1,c3=poly[0],poly[1],poly[3]
    Minv=np.linalg.inv(np.c_[c1-c0,c3-c0]); idx=np.where(V.obs['sample']==s)[0]; o=V.obs.iloc[idx]
    ab=(np.c_[o.pxl_col_in_fullres*hs,o.pxl_row_in_fullres*hs]-c0)@Minv.T; return idx,ab[:,1],1-ab[:,0]
def assign(u,v,p):
    t=np.deg2rad(p['rot_deg']); x=(u-0.5)/p['scale']; y=(v-0.5)/p['scale']
    uu=np.cos(t)*x-np.sin(t)*y+0.5+p['du']; vv=np.sin(t)*x+np.cos(t)*y+0.5+p['dv']
    r=np.floor(vv*N).astype(int); c=np.floor(uu*N).astype(int); return r,c,(r>=0)&(r<N)&(c>=0)&(c<N)
# ---------- A) similarity ----------
pbV=V.obs.groupby(K).size()
# ---------- gene maps v3: as v2 + 1 mm scale bar; full (DBiT + both sections) and section-4-only versions ----------
genes=['ALB','FGL1','GLUL','CYP3A5','TTR','HRG']; m='totalRNA_gene'; d=D[m]
cm=mpl.colormaps['viridis'].copy(); cm.set_bad('#D9D9D9')
ROWLAB={'DBiT':'DBiT-GPT\ntotal RNA','HCC_2T_4':'Visium HD\nHCC_2T_4\n(adjacent)','HCC_2T_1':'Visium HD\nHCC_2T_1\n(+3 sections)'}
reg=pd.read_csv(f'{AN}/taskC_compare_dbit/dbit_roi_registration_summary_v3.csv').set_index('sample')
UM_PER_PX=float(reg.loc['HCC_2T_4','roi_side_um'])/N; LPX=1000.0/UM_PER_PX
print('um per DBiT pixel',round(UM_PER_PX,1),'1 mm =',round(LPX,2),'px')
agg={}
for s in S:
    p=json.load(open(f'{R}/grid_refinement_{m}_{s}.json')); idx,u,v=uv_for(s); r,c,ok=assign(u,v,p); key=r[ok]*N+c[ok]
    agg[s]=sp.csr_matrix((np.ones(len(key)),(key,np.arange(len(key)))),shape=(N*N,len(key)))@Vc[idx[ok]]
corr={s:pd.read_csv(f'{R}/spot_gene_corr_refined_{m}_{s}_200um.csv').set_index('gene') for s in S}
LIM=[]
def make(samples,name,numeric=False):
    nr=1+len(samples)
    fig,ax=plt.subplots(nr,len(genes),figsize=(7.2,1.3*nr+0.15),gridspec_kw=dict(wspace=0.06,hspace=(0.45 if numeric else 0.22)))
    for j,gname in enumerate(genes):
        G=np.full((N,N),np.nan); gi=d.var_names.get_loc(gname); G[d.obs.row.values,d.obs.col.values]=np.asarray(d.X[:,gi].todense()).ravel()
        G[0,:]=np.nan
        imgs=[('DBiT',G,None)]
        for s in samples:
            A=agg[s]; tot=np.asarray(A.sum(1)).ravel(); gv=np.asarray(A[:,V.var_names.get_loc(gname)].todense()).ravel()
            H=np.where(tot>0,np.log1p(gv/np.maximum(tot,1)*1e4),np.nan).reshape(N,N)
            imgs.append((s,H,corr[s].loc[gname,'r'] if gname in corr[s].index else None))
        for i,(t,I,rv) in enumerate(imgs):
            a=ax[i,j]; lo,hi=np.nanpercentile(I,[2,98]); a.imshow(np.ma.masked_invalid(I),cmap=cm,vmin=lo,vmax=hi,interpolation='nearest')
            LIM.append(dict(gene=gname,row=('DBiT-GPT total RNA' if t=='DBiT' else f'Visium HD {t}'),low_p2=round(float(lo),3),high_p98=round(float(hi),3)))
            if numeric:
                cbx=a.inset_axes([0.08,-0.13,0.84,0.05]); cbn=plt.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(lo,hi),cmap=cm),cax=cbx,orientation='horizontal',ticks=[lo,hi])
                cbn.ax.set_xticklabels([f'{lo:.2f}',f'{hi:.2f}'],fontsize=5); cbn.ax.tick_params(length=1.5,pad=1); cbn.outline.set_linewidth(0.4)
            a.set_xticks([]); a.set_yticks([]); [sp_.set_visible(False) for sp_ in a.spines.values()]
            if i==0: a.set_title(f'$\\it{{{gname}}}$',fontsize=7.5)
            else: a.set_title(f'r = {rv:.2f}',fontsize=6,pad=2)
            if j==0: a.set_ylabel(ROWLAB[t],rotation=0,ha='right',va='center',fontsize=6.5,labelpad=4)
    a=ax[nr-1,0]; y=N-3.5   # scale bar drawn inside the bottom-left panel (white)
    a.plot([1.5,1.5+LPX],[y,y],color='w',lw=2.2,solid_capstyle='butt')
    a.text(1.5+LPX/2,y-1.2,'1 mm',ha='center',va='bottom',fontsize=6,color='w',weight='bold')
    a.set_xlim(-0.5,N-0.5); a.set_ylim(N-0.5,-0.5)   # keep panel size identical to the others
    if not numeric:
     # single colour bar: each panel is scaled to its own 2nd-98th percentile, so the bar is relative (low -> high)
     pos=ax[nr-1,len(genes)-1].get_position(); cax=fig.add_axes([pos.x1+0.012,pos.y0,0.010,ax[0,0].get_position().y1-pos.y0])
     cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,1),cmap=cm),cax=cax,ticks=[0,1])
     cb.ax.set_yticklabels(['Low','High'],fontsize=6); cb.outline.set_linewidth(0.5)
     cb.set_label('Relative expression\n(scaled per panel)',fontsize=6,labelpad=2)
    fig.text(0.12,-0.01,'Pixel = one DBiT spot (50 × 50 grid, ~%d µm pitch). Scale bar, 1 mm (all panels). Visium HD 50 µm bins summed under each DBiT spot.\n'
             'Colour = ln(counts per 10,000 + 1), both platforms; each panel scaled to its own 2nd–98th percentile (numbers under each panel). r = Pearson correlation DBiT vs Visium HD after 2 × 2 aggregation (200 µm).\n'
             'Grey row = top DBiT channel, masked (edge artefact).' % round(UM_PER_PX),fontsize=5.3,va='top')
    for e in ('png','pdf'): fig.savefig(f'{name}.{e}',bbox_inches='tight',dpi=600)
    plt.close(fig); print('saved',name)
plt.rcParams['pdf.fonttype']=42
X=d.X; tot=np.asarray(np.expm1(X.toarray() if hasattr(X,'toarray') else X).sum(1)).ravel()
print('DBiT X check: expm1(X) row sums  min/median/max =',np.round([tot.min(),np.median(tot),tot.max()],1),'| X max',float(X.max()), '| uns keys',list(d.uns.keys()))
make(['HCC_2T_4'],'Fig_gene_maps_DBiT_vs_VisiumHD_HCC_2T_4_numeric_colourbars',numeric=True)
pd.DataFrame(LIM).to_csv('gene_maps_HCC_2T_4_colour_limits.csv',index=False); print(pd.DataFrame(LIM).to_string(index=False))
os.system(f'cp Fig_gene_maps_DBiT_vs_VisiumHD_HCC_2T_4_numeric_colourbars.* {OUT}/ 2>/dev/null; cp gene_maps_HCC_2T_4_colour_limits.csv {OUT}/')
