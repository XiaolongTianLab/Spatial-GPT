# HCC_2T Visium HD analysis | step 04b | Build DBiT-GPT AnnData objects; whole-ROI and cluster pseudobulk similarity
# Original filename: taskC_rds_similarity.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""Task C with the DBiT-GPT Seurat objects (raw Spatial counts):
 1) map rds (x,y) grid onto the PPT-digitised grid (8 orientations; pick the exact one)
 2) cluster-level pseudobulk similarity DBiT clusters x Visium clusters (shared genes)
 3) spot-level spatial gene correlation in the ROI (DBiT spot vs summed Visium bins under it), per Visium section
 4) DBiT-internal check of DBiT mRNA cluster 1 (stroma markers) + full DEG tables per DBiT cluster"""
import os, numpy as np, pandas as pd, scanpy as sc, anndata as ad, scipy.io, scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr
BASE=os.environ['HCC_BASE']; X=f'{BASE}/dbit/export'; AN=f'{BASE}/analysis'; OUT=f'{AN}/taskC_compare_dbit/rds'; os.makedirs(OUT,exist_ok=True)
K='leiden_0.5'; N=50; S=['HCC_2T_4','HCC_2T_1']
TAG={'mRNA':'HCC-2T_mRNA_res0.2_dims7','totalRNA':'HCC-2T_totalRNA_SpatialUMAP_res0.15_dims12'}
NAMES={'mRNA':{'0':'NOS-HCC','1':'Intratumoral fibrous septa','2':'SH-HCC'},
       'totalRNA':{'0':'NOS-HCC','1':'Intratumoral fibrous septa','2':'SH-HCC','3':'Steatotic HCC','4':'unlabelled'}}
DIG={'mRNA':'dbit_mRNA_spots_from_ppt.csv','totalRNA':'dbit_transcripts_spots_from_ppt.csv'}
def load(tag):
    M=scipy.io.mmread(f'{X}/{tag}_Spatial_counts.mtx').tocsr().T.tocsr()
    a=ad.AnnData(M,obs=pd.read_csv(f'{X}/{tag}_metadata.csv',index_col=0),var=pd.DataFrame(index=open(f'{X}/{tag}_Spatial_features.txt').read().split('\n')[:M.shape[1]]))
    a.obs_names=open(f'{X}/{tag}_Spatial_barcodes.txt').read().split('\n')[:M.shape[0]]
    return a
log=open(f'{OUT}/taskC_rds_log.txt','w')
def P(*x): s=' '.join(map(str,x)); print(s); log.write(s+'\n'); log.flush()
db={}
for m,tag in TAG.items():
    a=load(tag); a.obs['ident']=a.obs['ident'].astype(str)
    xc=[c for c in a.obs.columns if c.endswith('.x')][0]; yc=[c for c in a.obs.columns if c.endswith('.y')][0]
    x=a.obs[xc].astype(int).values-1; y=a.obs[yc].astype(int).values-1
    dig=pd.read_csv(DIG[m]); G=np.full((N,N),-1); G[dig.row,dig.col]=dig.cluster_id if 'cluster_id' in dig else dig.cluster
    best=None
    for name,(r,c) in {'row=y,col=x':(y,x),'row=y,col=49-x':(y,49-x),'row=49-y,col=x':(49-y,x),'row=49-y,col=49-x':(49-y,49-x),
                       'row=x,col=y':(x,y),'row=x,col=49-y':(x,49-y),'row=49-x,col=y':(49-x,y),'row=49-x,col=49-y':(49-x,49-y)}.items():
        g=G[r,c]; ok=g>=0; agree=(g[ok].astype(str)==a.obs.ident.values[ok]).mean()
        P(m,'orientation',name,'agreement with PPT digitisation',round(agree,4))
        if best is None or agree>best[1]: best=(name,agree,r,c)
    P(m,'BEST',best[0],best[1]); a.obs['row']=best[2]; a.obs['col']=best[3]
    a.layers['counts']=a.X.copy(); sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a)
    db[m]=a; P(m,a.shape,'median UMI',np.median(np.asarray(a.layers['counts'].sum(1)).ravel()))
# gene-level matrix for totalRNA: sum exon features per gene symbol (Visium HD probes target exons)
t=db['totalRNA']; parts=pd.Series(t.var_names).str.rsplit('--',n=2,expand=True); parts.columns=['gene','biotype','region']
P('totalRNA feature regions:',parts.region.value_counts().to_dict())
ex=np.where(parts.region.values=='exon')[0]; gsym=parts.gene.values[ex]; ug,inv=np.unique(gsym,return_inverse=True)
A=sp.csr_matrix((np.ones(len(ex)),(ex,inv)),shape=(t.n_vars,len(ug)))
tg=ad.AnnData(t.layers['counts']@A,obs=t.obs.copy(),var=pd.DataFrame(index=ug)); tg.layers['counts']=tg.X.copy(); sc.pp.normalize_total(tg,target_sum=1e4); sc.pp.log1p(tg)
db['totalRNA_gene']=tg; P('totalRNA exon->gene matrix',tg.shape)
V=sc.read_h5ad(f'{AN}/taskB_cluster_50um/HCC_2T_joint_50um_clustered.h5ad'); V.obs[K]=V.obs[K].astype(str)
Vc=V.layers['counts'].tocsr()
# ---- 2) cluster-level pseudobulk similarity ----
def pseudobulk(counts,labels,genes_idx):
    labs=sorted(pd.unique(labels),key=lambda s:int(s) if str(s).isdigit() else s); out={}
    for l in labs:
        v=np.asarray(counts[np.where(labels==l)[0]][:,genes_idx].sum(0)).ravel(); out[l]=np.log1p(v/v.sum()*1e6)
    return pd.DataFrame(out)
rows=[]
for m in ['mRNA','totalRNA_gene']:
    d=db[m]; shared=np.intersect1d(d.var_names,V.var_names); di=d.var_names.get_indexer(shared); vi=V.var_names.get_indexer(shared)
    pd_=pseudobulk(d.layers['counts'].tocsr(),d.obs.ident.values,di); pv=pseudobulk(Vc,V.obs[K].values,vi); pd_.index=pv.index=shared
    expr=(pd_.mean(1)>np.log1p(10))&(pv.mean(1)>np.log1p(10))      # >=10 CPM on average in both
    # genes variable across clusters in either platform
    var=(pd_.std(1).rank(ascending=False)<=1000)|(pv.std(1).rank(ascending=False)<=1000)
    gsel=expr&var; dc=pd_[gsel].sub(pd_[gsel].mean(1),axis=0); vc=pv[gsel].sub(pv[gsel].mean(1),axis=0)
    C=pd.DataFrame({dl:[pearsonr(dc[dl],vc[vl])[0] for vl in vc.columns] for dl in dc.columns},index=[f'Visium {c}' for c in vc.columns])
    C.columns=[f'DBiT {c} {NAMES["mRNA" if m=="mRNA" else "totalRNA"][c]}' for c in C.columns]
    C.to_csv(f'{OUT}/pseudobulk_corr_{m}_x_visium.csv'); P(f'\n== centred pseudobulk Pearson r, DBiT {m} clusters (cols) x Visium clusters, {gsel.sum()} genes (shared {len(shared)})'); P(C.round(2).to_string())
    # overall (uncentred) concordance of whole-tissue pseudobulk
    allD=np.log1p(np.asarray(d.layers['counts'].tocsr()[:,di].sum(0)).ravel()/d.layers['counts'].sum()*1e6); allV=np.log1p(np.asarray(Vc[:,vi].sum(0)).ravel()/Vc.sum()*1e6)
    ok=(allD>0)|(allV>0); r1=pearsonr(allD[ok],allV[ok])[0]; r2=spearmanr(allD[ok],allV[ok])[0]
    P(f'whole-tissue pseudobulk {m} vs Visium: Pearson {r1:.3f} Spearman {r2:.3f} on {ok.sum()} shared genes')
    pd.DataFrame({'gene':shared,'dbit_logCPM':allD,'visium_logCPM':allV}).to_csv(f'{OUT}/whole_pseudobulk_{m}_vs_visium.csv',index=False)
    rows.append(dict(panel=m,n_shared=len(shared),pearson=r1,spearman=r2))
pd.DataFrame(rows).to_csv(f'{OUT}/whole_pseudobulk_summary.csv',index=False)
# ---- 3) spot-level spatial correlation in ROI ----
pb=pd.read_csv(f'{AN}/taskC_compare_dbit/visium_bins_with_dbit_label.csv',index_col=0)
gene_rows=[]; spot_tabs={}
for s in S:
    q=pb[pb['sample']==s]; vidx=V.obs_names.get_indexer(q.index); assert (vidx>=0).all()
    key=q.dbit_row.values*N+q.dbit_col.values; uk,inv=np.unique(key,return_inverse=True)
    Agg=sp.csr_matrix((np.ones(len(inv)),(inv,np.arange(len(inv)))),shape=(len(uk),len(inv)))@Vc[vidx]     # summed Visium counts per DBiT spot
    nb=np.bincount(inv)
    for m in ['mRNA','totalRNA_gene']:
        d=db[m]; dkey=d.obs.row.values*N+d.obs.col.values; pos=pd.Series(np.arange(d.n_obs),index=dkey)
        common=np.intersect1d(uk,dkey); common=common[nb[np.searchsorted(uk,common)]>=2]     # DBiT spots covered by >=2 Visium bins
        ia=np.searchsorted(uk,common); ib=pos.loc[common].values
        shared=np.intersect1d(d.var_names,V.var_names); gi=d.var_names.get_indexer(shared); vi=V.var_names.get_indexer(shared)
        Dm=d.layers['counts'].tocsr()[ib][:,gi].toarray().astype(float); Vm=Agg[ia][:,vi].toarray().astype(float)
        Dl=np.log1p(Dm/Dm.sum(1,keepdims=True)*1e4); Vl=np.log1p(Vm/Vm.sum(1,keepdims=True)*1e4)
        keep=((Dm>0).mean(0)>=0.10)&((Vm>0).mean(0)>=0.10)
        r=np.array([pearsonr(Dl[:,j],Vl[:,j])[0] if keep[j] else np.nan for j in range(len(shared))])
        rng=np.random.default_rng(0); perm=rng.permutation(len(common))
        rn=np.array([pearsonr(Dl[perm,j],Vl[:,j])[0] if keep[j] else np.nan for j in range(len(shared))])
        g=pd.DataFrame({'gene':shared,'r':r,'r_shuffled':rn,'dbit_frac_spots':(Dm>0).mean(0),'visium_frac_spots':(Vm>0).mean(0)}).dropna()
        g.to_csv(f'{OUT}/spot_gene_corr_{m}_{s}.csv',index=False)
        tot=pearsonr(np.log1p(Dm.sum(1)),np.log1p(Vm.sum(1)))[0]
        P(f'\n== {s} / {m}: {len(common)} matched spots, {len(g)} genes tested; median r {g.r.median():.3f} (shuffled {g.r_shuffled.median():.3f}); r>0.3: {(g.r>0.3).sum()}; r>0.5: {(g.r>0.5).sum()}; total-UMI r {tot:.3f}')
        P('  top genes:',', '.join(f'{a}({b:.2f})' for a,b in g.sort_values('r',ascending=False).head(25)[['gene','r']].values))
        gene_rows.append(dict(sample=s,panel=m,n_spots=len(common),n_genes=len(g),median_r=g.r.median(),median_r_shuffled=g.r_shuffled.median(),n_r_gt_0_3=int((g.r>0.3).sum()),n_r_gt_0_5=int((g.r>0.5).sum()),total_umi_r=tot))
        spot_tabs[(s,m)]=(common,Dl,Vl,shared)
        np.savez_compressed(f'{OUT}/matched_spots_{m}_{s}.npz',spots=common,genes=shared,dbit=Dl.astype(np.float32),visium=Vl.astype(np.float32))
pd.DataFrame(gene_rows).to_csv(f'{OUT}/spot_gene_corr_summary.csv',index=False)
# ---- 4) DBiT internal: stroma markers by DBiT cluster; full DEGs ----
for m in ['mRNA','totalRNA_gene']:
    d=db[m]; mk=[g for g in ['COL1A1','COL3A1','COL1A2','DCN','LUM','ACTA2','VIM','SPARC','PECAM1','VWF','PTPRC','IGKC','ALB','APOA1','GLUL','CRP','C9','CFHR5','FGL1','TDO2','CYP2B6','PLIN2'] if g in d.var_names]
    M_=pd.DataFrame(d[:,mk].X.toarray(),columns=mk).groupby(d.obs.ident.values).mean().T; M_.to_csv(f'{OUT}/dbit_{m}_marker_mean_by_cluster.csv')
    P(f'\n== DBiT {m}: mean log-normalised expression of markers by DBiT cluster'); P(M_.round(2).to_string())
    sc.tl.rank_genes_groups(d,'ident',method='wilcoxon',pts=True)
    de=sc.get.rank_genes_groups_df(d,None); de.to_csv(f'{OUT}/dbit_{m}_DEG_all.csv',index=False)
    top=de[(de.pvals_adj<0.05)&(de.logfoldchanges>0.5)].groupby('group').head(20).groupby('group')['names'].apply(lambda x:', '.join(x))
    P(f'top DEGs DBiT {m}:'); [P(' ',k,':',v) for k,v in top.items()]
# DBiT mRNA cluster 1 subclustering
d=db['mRNA']; sub=d[d.obs.ident=='1'].copy(); sc.pp.highly_variable_genes(sub,n_top_genes=2000); sc.pp.pca(sub,n_comps=20,random_state=0); sc.pp.neighbors(sub,n_pcs=15,random_state=0)
sc.tl.leiden(sub,resolution=0.3,key_added='sub',flavor='igraph',n_iterations=2,directed=False,random_state=0)
mk=['COL1A1','COL3A1','DCN','LUM','ACTA2','GLUL','CRP','CFHR5','FGL1','ALB']
S1=pd.DataFrame(sub[:,[g for g in mk if g in sub.var_names]].X.toarray(),columns=[g for g in mk if g in sub.var_names]).groupby(sub.obs['sub'].values).mean()
S1['n']=sub.obs['sub'].value_counts().sort_index().values; S1.to_csv(f'{OUT}/dbit_mRNA_cluster1_subclusters.csv'); sub.obs[['row','col','sub']].to_csv(f'{OUT}/dbit_mRNA_cluster1_subcluster_spots.csv')
P('\n== DBiT mRNA cluster 1 sub-clusters (mean log-norm)'); P(S1.round(2).to_string())
for m,a in db.items(): a.write_h5ad(f'{OUT}/dbit_{m}.h5ad')
os.system(f'cp {OUT}/*.csv {OUT}/taskC_rds_log.txt .')
