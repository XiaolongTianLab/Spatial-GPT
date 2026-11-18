# HCC_2T Visium HD analysis | step 06a | Cluster 2 sub-clustering (resolution 0.3); similarity summary figures
# Original filename: taskC_final_figs.py. Set HCC_BASE to the project directory before running (see README).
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
log=open(f'{OUT}/final_log.txt','w')
def P(*x): s=' '.join(map(str,x)); print(s); log.write(s+'\n'); log.flush()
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
def pseudo(counts,labels,genes_idx):
    labs=sorted(pd.unique(labels),key=lambda s:int(s)); return pd.DataFrame({l:(lambda v:np.log1p(v/v.sum()*1e6))(np.asarray(counts[np.where(labels==l)[0]][:,genes_idx].sum(0)).ravel()) for l in labs})
shV=V.var_names; pvV=pseudo(Vc,V.obs[K].values,np.arange(V.n_vars)); pvV.index=shV
rvg=pvV[(pvV.mean(1)>np.log1p(10))].std(1).sort_values(ascending=False).index[:500]   # region-variable genes (Visium)
P('region-variable genes (top 500 by between-cluster SD in Visium), first 15:',', '.join(rvg[:15]))
fig=plt.figure(figsize=(7.2,5.6)); gs=fig.add_gridspec(2,3,wspace=0.55,hspace=0.55)
summ=[]
for j,m in enumerate(['totalRNA_gene','mRNA']):
    w=pd.read_csv(f'{R}/whole_pseudobulk_{m}_vs_visium.csv'); ok=(w.dbit_logCPM>0)|(w.visium_logCPM>0); r_=pearsonr(w.dbit_logCPM[ok],w.visium_logCPM[ok])[0]
    ax=fig.add_subplot(gs[j,0]); ax.scatter(w.visium_logCPM[ok],w.dbit_logCPM[ok],s=1,alpha=0.25,color='#3B6FB6',rasterized=True,linewidths=0)
    ax.set_xlabel('Visium HD, log(CPM+1)'); ax.set_ylabel(f'{PAN[m]}\nlog(CPM+1)'); ax.set_title(f'Whole-ROI pseudobulk, r = {r_:.2f}\n({ok.sum():,} shared genes)',loc='left')
    C=pd.read_csv(f'{R}/pseudobulk_corr_{m}_x_visium.csv',index_col=0); C.columns=[NM[m][c.split()[1]] for c in C.columns]
    ax=fig.add_subplot(gs[j,1]); im=ax.imshow(C.values,cmap='RdBu_r',vmin=-0.8,vmax=0.8,aspect='auto')
    for a in range(C.shape[0]):
        for b in range(C.shape[1]): ax.text(b,a,f'{C.values[a,b]:.2f}',ha='center',va='center',fontsize=5.5)
    ax.set_yticks(range(len(C))); ax.set_yticklabels(C.index); ax.set_xticks(range(C.shape[1])); ax.set_xticklabels(C.columns,rotation=35,ha='right')
    ax.set_title('Cluster pseudobulk similarity\n(centred profiles, Pearson r)',loc='left'); cb=fig.colorbar(im,ax=ax,fraction=0.05,pad=0.03); cb.ax.tick_params(labelsize=5)
    ax=fig.add_subplot(gs[j,2]); cols={'HCC_2T_4':'#D08C2B','HCC_2T_1':'#3B6FB6'}
    for s in S:
        g=pd.read_csv(f'{R}/spot_gene_corr_refined_{m}_{s}_200um.csv'); gr=g[g.gene.isin(rvg)]
        ax.hist(gr.r,bins=np.linspace(-0.4,0.8,49),histtype='step',color=cols[s],lw=1.1,label=f'{s} (median {gr.r.median():.2f})')
        ax.hist(gr.r_shuffled,bins=np.linspace(-0.4,0.8,49),histtype='step',color=cols[s],lw=0.8,ls=':')
        summ.append(dict(panel=m,sample=s,n_rvg_tested=len(gr),median_r_rvg=gr.r.median(),median_r_shuffled_rvg=gr.r_shuffled.median(),frac_rvg_r_gt_0_3=(gr.r>0.3).mean(),
                         median_r_all=g.r.median(),top=', '.join(gr.sort_values('r',ascending=False).gene.head(12))))
    ax.axvline(0,color='0.6',lw=0.6); ax.set_xlabel('Spatial correlation per gene (200 µm)'); ax.set_ylabel('Genes'); ax.legend(frameon=False,fontsize=5.5,loc='upper right')
    ax.set_title('Region-variable genes (n≤500)\nsolid = matched, dotted = shuffled',loc='left')
sm=pd.DataFrame(summ); sm.to_csv(f'{OUT}/spot_corr_rvg_summary.csv',index=False); P(sm.round(3).to_string(index=False))
for e in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskC_similarity_DBiT_vs_VisiumHD.{e}',bbox_inches='tight')
# ---------- B) gene maps ----------
genes=['ALB','FGL1','GLUL','CYP3A5','TTR','HRG']; m='totalRNA_gene'; d=D[m]
fig,ax=plt.subplots(len(genes),3,figsize=(5.4,1.8*len(genes)),gridspec_kw=dict(wspace=0.05,hspace=0.18))
for i,gname in enumerate(genes):
    G=np.full((N,N),np.nan); gi=d.var_names.get_loc(gname); G[d.obs.row.values,d.obs.col.values]=np.asarray(d.X[:,gi].todense()).ravel()
    imgs=[('DBiT-GPT total RNA',G)]
    for s in S:
        p=json.load(open(f'{R}/grid_refinement_{m}_{s}.json')); idx,u,v=uv_for(s); r,c,ok=assign(u,v,p); key=r[ok]*N+c[ok]
        A=sp.csr_matrix((np.ones(len(key)),(key,np.arange(len(key)))),shape=(N*N,len(key)))@Vc[idx[ok]]
        tot=np.asarray(A.sum(1)).ravel(); gv=np.asarray(A[:,V.var_names.get_loc(gname)].todense()).ravel()
        H=np.where(tot>0,np.log1p(gv/np.maximum(tot,1)*1e4),np.nan).reshape(N,N); imgs.append((f'Visium HD {s}',H))
    for j,(t,I) in enumerate(imgs):
        lo,hi=np.nanpercentile(I,[2,98]); ax[i,j].imshow(I,cmap='viridis',vmin=lo,vmax=hi,interpolation='nearest'); ax[i,j].set_xticks([]); ax[i,j].set_yticks([])
        for sp_ in ax[i,j].spines.values(): sp_.set_visible(False)
        if i==0: ax[i,j].set_title(t,loc='left')
    ax[i,0].set_ylabel(f'$\\it{{{gname}}}$',rotation=0,ha='right',va='center',fontsize=7)
    for j,s in enumerate(S):
        g=pd.read_csv(f'{R}/spot_gene_corr_refined_{m}_{s}_200um.csv').set_index('gene')
        if gname in g.index: ax[i,j+1].text(0.02,0.02,f"r(200 µm) = {g.loc[gname,'r']:.2f}",transform=ax[i,j+1].transAxes,fontsize=5.5,color='w')
fig.text(0.01,0.0,'Each pixel = one DBiT spot (~100 µm); Visium HD 50 µm bins summed under each DBiT spot; colour = log-normalised expression, 2nd–98th percentile per panel.',fontsize=5.5)
for e in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskC_gene_maps_DBiT_vs_VisiumHD.{e}',bbox_inches='tight')
# ---------- C) Visium cluster 2 sub-clustering vs DBiT 'Steatotic HCC' ----------
v2=V[V.obs[K]=='2'].copy(); v2.X=v2.layers['log1p']; sc.pp.highly_variable_genes(v2,n_top_genes=2000,batch_key='sample'); sc.pp.pca(v2,n_comps=30,mask_var='highly_variable',random_state=0)
sc.pp.neighbors(v2,n_pcs=20,random_state=0); sc.tl.leiden(v2,resolution=0.3,key_added='sub2',flavor='igraph',n_iterations=2,directed=False,random_state=0)
tx=D['totalRNA_gene']; T=np.full((N,N),-1); T[tx.obs.row.values,tx.obs.col.values]=tx.obs.ident.astype(int).values
rows=[]
for s in S:
    p=json.load(open(f'{R}/grid_refinement_{m}_{s}.json')); idx,u,v=uv_for(s); r,c,ok=assign(u,v,p)
    lab=pd.Series(np.where(ok,T[np.clip(r,0,N-1),np.clip(c,0,N-1)],-1),index=V.obs_names[idx])
    q=v2.obs[v2.obs['sample']==s].copy(); q['dbit_tx']=lab.reindex(q.index).values; q=q[q.dbit_tx>=0]
    t=pd.crosstab(q['sub2'],q.dbit_tx,normalize='index'); t.columns=[NM['totalRNA_gene'][str(x)] for x in t.columns]; t['n_in_ROI']=q['sub2'].value_counts().sort_index().values; t['sample']=s; rows.append(t)
tt=pd.concat(rows); tt.to_csv(f'{OUT}/visium_cluster2_subclusters_vs_dbit_totalRNA.csv'); P('\n== Visium cluster 2 sub-clusters: fraction of ROI bins under each DBiT total-RNA cluster'); P(tt.round(2).to_string())
sc.tl.rank_genes_groups(v2,'sub2',method='wilcoxon',use_raw=False)
mk=sc.get.rank_genes_groups_df(v2,None); mk=mk[(mk.pvals_adj<0.01)&(mk.logfoldchanges>0.5)].groupby('group').head(12).groupby('group')['names'].apply(lambda x:', '.join(x)); P('sub-cluster markers:'); [P(' ',k,':',x) for k,x in mk.items()]
v2.obs[['sample','sub2']].to_csv(f'{OUT}/visium_cluster2_subcluster_labels.csv')
fig,ax=plt.subplots(1,2,figsize=(6.0,3.0))
for j,s in enumerate(S):
    o=V.obs[V.obs['sample']==s]; ax[j].scatter(o.array_col,-o.array_row,c='#E6E6E6',s=0.8,marker='s',linewidths=0,rasterized=True)
    q=v2.obs[v2.obs['sample']==s]; cats=sorted(v2.obs['sub2'].unique(),key=int); pal=plt.get_cmap('tab10').colors
    for k_,cat in enumerate(cats):
        z=q[q['sub2']==cat]; ax[j].scatter(z.array_col,-z.array_row,color=pal[k_],s=0.8,marker='s',linewidths=0,rasterized=True,label=f'2.{cat}')
    ax[j].set_aspect('equal'); ax[j].axis('off'); ax[j].set_title(f'{s}: Visium cluster 2 sub-clusters',loc='left')
ax[1].legend(frameon=False,markerscale=6,fontsize=6,loc='center left',bbox_to_anchor=(1,0.5))
for e in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskC_visium2_subclusters.{e}',bbox_inches='tight')
os.system(f'cp {OUT}/Fig_TaskC_* {OUT}/*.csv {OUT}/final_log.txt .')
