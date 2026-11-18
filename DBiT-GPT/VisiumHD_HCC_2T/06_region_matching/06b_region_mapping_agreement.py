# HCC_2T Visium HD analysis | step 06b | Visium cluster -> DBiT region mapping; bin-level agreement
# Original filename: taskC_final_palette.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""Final Task C colour mapping of Visium HD clusters onto the DBiT-GPT palette (evidence: location in the DBiT ROI,
cluster-pseudobulk similarity, Visium cluster-2 sub-clustering, Visium markers); both sections, HCC_2T_4 first."""
import os, json, numpy as np, pandas as pd, scanpy as sc, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.colors import ListedColormap
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
BASE=os.environ['HCC_BASE']; AN=f'{BASE}/analysis'; R=f'{AN}/taskC_compare_dbit/rds'; F=f'{AN}/taskC_compare_dbit/final'; SR=f'{BASE}/spaceranger'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':7,'axes.titlesize':7,'legend.fontsize':6.5,'pdf.fonttype':42,'savefig.dpi':300})
K='leiden_0.5'; N=50; S=['HCC_2T_4','HCC_2T_1']
REG={'NOS-HCC':'#EB545C','SH-HCC':'#38498C','Steatotic HCC':'#A52A2A','Intratumoral fibrous septa':'#5084C2'}
MAP={'7':'NOS-HCC','4':'NOS-HCC','2.0':'NOS-HCC','2.1':'NOS-HCC','2.2':'Steatotic HCC','1':'SH-HCC','3':'SH-HCC','5':'Intratumoral fibrous septa','6':'Intratumoral fibrous septa','0':'NOS-HCC'}
TXID={'NOS-HCC':0,'Intratumoral fibrous septa':1,'SH-HCC':2,'Steatotic HCC':3}
DCOL={0:'#EB545C',1:'#5084C2',2:'#38498C',3:'#A52A2A',4:'#D3D3D3'}
V=sc.read_h5ad(f'{AN}/taskB_cluster_50um/HCC_2T_joint_50um_clustered.h5ad',backed='r'); obs=V.obs.copy(); obs[K]=obs[K].astype(str)
sub=pd.read_csv(f'{F}/visium_cluster2_subcluster_labels.csv',index_col=0); obs['cl']=obs[K]; obs.loc[sub.index,'cl']='2.'+sub['sub2'].astype(str)
obs['region']=obs.cl.map(MAP); assert obs.region.notna().all()
regs=list(REG); cmap=ListedColormap([REG[r] for r in regs])
tx=sc.read_h5ad(f'{R}/dbit_totalRNA_gene.h5ad',backed='r').obs; mr=sc.read_h5ad(f'{R}/dbit_mRNA.h5ad',backed='r').obs
GT=np.full((N,N),-1); GT[tx.row.values,tx.col.values]=tx.ident.astype(int).values
GM=np.full((N,N),-1); GM[mr.row.values,mr.col.values]=mr.ident.astype(int).values
def uv_for(s):
    sf=json.load(open(f'{SR}/{s}/outs/binned_outputs/square_050um/spatial/scalefactors_json.json')); hs=sf['tissue_hires_scalef']
    poly=np.load(f'{AN}/taskC_compare_dbit/{s}_dbit_roi_polygon_hires_px_v3.npy'); c0,c1,c3=poly[0],poly[1],poly[3]
    Minv=np.linalg.inv(np.c_[c1-c0,c3-c0]); o=obs[obs['sample']==s]; ab=(np.c_[o.pxl_col_in_fullres*hs,o.pxl_row_in_fullres*hs]-c0)@Minv.T
    return o,ab[:,1],1-ab[:,0],poly,sf
def assign(u,v,p):
    t=np.deg2rad(p['rot_deg']); x=(u-0.5)/p['scale']; y=(v-0.5)/p['scale']; uu=np.cos(t)*x-np.sin(t)*y+0.5+p['du']; vv=np.sin(t)*x+np.cos(t)*y+0.5+p['dv']
    return uu,vv
rows=[]; geo={}
for s in S:
    o,u,v,poly,sf=uv_for(s); p=json.load(open(f'{R}/grid_refinement_totalRNA_gene_{s}.json')); uu,vv=assign(u,v,p)
    r=np.floor(vv*N).astype(int); c=np.floor(uu*N).astype(int); ok=(r>=0)&(r<N)&(c>=0)&(c<N)
    q=o[ok].copy(); q['dtx']=GT[r[ok],c[ok]]; q['uu']=uu[ok]; q['vv']=vv[ok]; q=q[q.dtx>=0]; q=q[q.region.isin(TXID)]
    pred=q.region.map(TXID).values; agree=(pred==q.dtx.values).mean()
    pp=pd.Series(pred).value_counts(normalize=True); dd=q.dtx.value_counts(normalize=True); chance=sum(pp.get(k,0)*dd.get(k,0) for k in range(4))
    # per-region recall: of DBiT spots of region X, fraction of Visium bins coloured X
    rec={nm:(q[q.dtx==i].region==nm).mean() for nm,i in TXID.items()}
    rows.append(dict(sample=s,n_bins=len(q),agreement=agree,chance=chance,**{f'recall_{k}':v_ for k,v_ in rec.items()}))
    geo[s]=(o,q,poly,sf)
ag=pd.DataFrame(rows); ag.to_csv(f'{F}/final_mapping_agreement_totalRNA.csv',index=False); print(ag.round(3).to_string(index=False))
pd.Series(MAP,name='DBiT region').rename_axis('Visium cluster').to_csv(f'{F}/final_visium_to_dbit_mapping.csv')
# figure
fig=plt.figure(figsize=(7.2,6.6)); gs=fig.add_gridspec(3,4,height_ratios=[1,1,0.16],wspace=0.06,hspace=0.14)
roi=np.asarray(Image.open('dbit_ROI_HE.png').convert('RGB'))
ax=fig.add_subplot(gs[0,0]); ax.imshow(roi); ax.axis('off'); ax.set_title('a  DBiT ROI\nH&E',loc='left')
for j,(G,t) in enumerate([(GT,'b  DBiT-GPT\ntotal RNA clusters')]):
    ax=fig.add_subplot(gs[0,1+j]); img=np.ones((N,N,3))
    for k,col in DCOL.items(): img[G==k]=mpl.colors.to_rgb(col)
    ax.imshow(img,interpolation='nearest'); ax.axis('off'); ax.set_title(t,loc='left')
for j,s in enumerate(S):
    o,q,poly,sf=geo[s]; hs=sf['tissue_hires_scalef']
    axr=fig.add_subplot(gs[0,2+j]); short='adjacent' if s=='HCC_2T_4' else '+3 sections'
    axr.scatter(q.uu,q.vv,c=[REG[x] for x in q.region],s=1.2,marker='s',linewidths=0,rasterized=True); axr.set_xlim(0,1); axr.set_ylim(1,0); axr.set_aspect('equal'); axr.axis('off')
    a_=ag.set_index('sample').loc[s]; axr.set_title(f'{"cd"[j]}  Visium HD {s}\n({short}), same ROI',loc='left'); axr.text(0,-0.03,f'agreement with b: {a_.agreement:.0%}\n(chance {a_.chance:.0%})',transform=axr.transAxes,va='top',fontsize=6)
    X=np.c_[o.array_col,o.array_row,np.ones(len(o))]; cx,*_=np.linalg.lstsq(X,o.pxl_col_in_fullres.values*hs,rcond=None); cy,*_=np.linalg.lstsq(X,o.pxl_row_in_fullres.values*hs,rcond=None)
    M=np.array([[cx[0],cx[1],cx[2]],[cy[0],cy[1],cy[2]],[0,0,1]]); g=np.full((134,134),np.nan); g[o.array_row.astype(int),o.array_col.astype(int)]=[regs.index(x) for x in o.region]
    ax=fig.add_subplot(gs[1,2*j:2*j+2]); ax.imshow(np.ma.masked_invalid(g),transform=Affine2D(M)+ax.transData,cmap=cmap,vmin=-0.5,vmax=len(regs)-0.5,interpolation='nearest')
    ax.add_patch(plt.Polygon(poly,fill=False,ec='k',lw=0.9,ls='--')); x=o.pxl_col_in_fullres*hs; y=o.pxl_row_in_fullres*hs; pad=60
    ax.set_xlim(x.min()-pad,x.max()+pad); ax.set_ylim(y.max()+pad,y.min()-pad); ax.set_aspect('equal'); ax.axis('off')
    um=sf['microns_per_pixel']/hs; L=1000/um; ax.plot([x.min(),x.min()+L],[y.max()+pad*0.45]*2,color='k',lw=2,solid_capstyle='butt'); ax.text(x.min()+L/2,y.max()+pad*0.65,'1 mm',ha='center',va='top',fontsize=6)
    lab='adjacent section' if s=='HCC_2T_4' else 'three sections further'
    ax.set_title(f'{"ef"[j]}  {s} ({lab})\nwhole capture area; dashed box = DBiT ROI',loc='left')
lax=fig.add_subplot(gs[2,:]); lax.axis('off')
h=[mpl.patches.Patch(color=REG[r_],label=f"{r_}  (Visium {', '.join(sorted(k for k,v in MAP.items() if v==r_))})") for r_ in regs]+[mpl.patches.Patch(color=DCOL[4],label='DBiT unlabelled (cluster 4)')]
lax.legend(handles=h,loc='center',ncol=3,frameon=False)
for e in ('png','pdf'): fig.savefig(f'{F}/Fig_TaskC_final_DBiT_palette_on_VisiumHD.{e}',bbox_inches='tight')
os.system(f'cp {F}/Fig_TaskC_final_DBiT_palette_on_VisiumHD.* {F}/final_mapping_agreement_totalRNA.csv {F}/final_visium_to_dbit_mapping.csv .')
