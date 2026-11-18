# HCC_2T Visium HD analysis | step 05b | Fine alignment of the DBiT grid; per-gene spatial correlation at 100-500 um
# Original filename: taskC_spot_corr_refine.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""Spot-level DBiT vs Visium gene correlation with (i) zero-count spots removed, (ii) data-driven refinement of the
DBiT grid placement (small shift/rotation/scale around the H&E-derived ROI), (iii) multi-scale aggregation, (iv) shuffled control."""
import os, json, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
BASE=os.environ['HCC_BASE']; AN=f'{BASE}/analysis'; OUT=f'{AN}/taskC_compare_dbit/rds'; SR=f'{BASE}/spaceranger'
K='leiden_0.5'; N=50; S=['HCC_2T_4','HCC_2T_1']
V=sc.read_h5ad(f'{AN}/taskB_cluster_50um/HCC_2T_joint_50um_clustered.h5ad'); Vc=V.layers['counts'].tocsr()
D={m:sc.read_h5ad(f'{OUT}/dbit_{m}.h5ad') for m in ['mRNA','totalRNA_gene']}
log=open(f'{OUT}/spot_corr_refine_log.txt','w')
def P(*x): s=' '.join(map(str,x)); print(s); log.write(s+'\n'); log.flush()
def uv_for(s):
    sf=json.load(open(f'{SR}/{s}/outs/binned_outputs/square_050um/spatial/scalefactors_json.json')); hs=sf['tissue_hires_scalef']
    poly=np.load(f'{AN}/taskC_compare_dbit/{s}_dbit_roi_polygon_hires_px_v3.npy'); c0,c1,c3=poly[0],poly[1],poly[3]
    Minv=np.linalg.inv(np.c_[c1-c0,c3-c0]); idx=np.where(V.obs['sample']==s)[0]; o=V.obs.iloc[idx]
    ab=(np.c_[o.pxl_col_in_fullres*hs,o.pxl_row_in_fullres*hs]-c0)@Minv.T
    return idx, ab[:,1], 1-ab[:,0]          # u (col fraction), v (row fraction) in DBiT orientation
def assign(u,v,p):
    du,dv,th,sc_=p; t=np.deg2rad(th); x=(u-0.5)/sc_; y=(v-0.5)/sc_
    uu=np.cos(t)*x-np.sin(t)*y+0.5+du; vv=np.sin(t)*x+np.cos(t)*y+0.5+dv
    r=np.floor(vv*N).astype(int); c=np.floor(uu*N).astype(int); ok=(r>=0)&(r<N)&(c>=0)&(c<N); return r,c,ok
def matched(s_idx,u,v,p,d,genes,block=1):
    r,c,ok=assign(u,v,p); r=r[ok]//block; c=c[ok]//block; nb=N//block+(N%block>0)
    key=r*nb+c; vi=V.var_names.get_indexer(genes); gi=d.var_names.get_indexer(genes)
    Vsum=sp.csr_matrix((np.ones(len(key)),(key,np.arange(len(key)))),shape=(nb*nb,len(key)))@Vc[s_idx[ok]][:,vi]
    dk=(d.obs.row.values//block)*nb+(d.obs.col.values//block)
    Dsum=sp.csr_matrix((np.ones(d.n_obs),(dk,np.arange(d.n_obs))),shape=(nb*nb,d.n_obs))@d.layers['counts'].tocsr()[:,gi]
    nV=np.bincount(key,minlength=nb*nb); Vt=np.asarray(Vsum.sum(1)).ravel(); Dt=np.asarray(Dsum.sum(1)).ravel()
    keep=(nV>=2*block*block)&(Vt>0)&(Dt>0)
    Dm=Dsum[keep].toarray().astype(float); Vm=Vsum[keep].toarray().astype(float)
    return np.log1p(Dm/Dm.sum(1,keepdims=True)*1e4), np.log1p(Vm/Vm.sum(1,keepdims=True)*1e4), (Dm>0).mean(0), (Vm>0).mean(0)
def colcorr(A,B):
    A=A-A.mean(0); B=B-B.mean(0); den=np.sqrt((A**2).sum(0)*(B**2).sum(0)); return np.where(den>0,(A*B).sum(0)/np.where(den>0,den,1),np.nan)
summary=[]
for m in ['totalRNA_gene','mRNA']:
    d=D[m]; shared=np.intersect1d(d.var_names,V.var_names)
    for s in S:
        s_idx,u,v=uv_for(s); p0=(0,0,0,1.0)
        Dl,Vl,fd,fv=matched(s_idx,u,v,p0,d,shared,2)
        sel=(fd>=0.3)&(fv>=0.3); vs=np.argsort(-(Dl.var(0)*sel))[:300]; genes_opt=shared[vs]    # spatially variable in DBiT, detected in both
        def score(p):
            a,b,_,_=matched(s_idx,u,v,p,d,genes_opt,2); return np.nanmedian(colcorr(a,b))
        base=score(p0); best=(base,p0)
        for du in np.arange(-0.06,0.061,0.02):
            for dv in np.arange(-0.06,0.061,0.02):
                for th in (-4,-2,0,2,4):
                    for sc_ in (0.94,1.0,1.06):
                        sc_v=score((du,dv,th,sc_))
                        if sc_v>best[0]: best=(sc_v,(du,dv,th,sc_))
        p=best[1]
        for du in np.arange(p[0]-0.015,p[0]+0.016,0.005):          # local refine
            for dv in np.arange(p[1]-0.015,p[1]+0.016,0.005):
                for th in (p[2]-1,p[2],p[2]+1):
                    for sc_ in (p[3]-0.02,p[3],p[3]+0.02):
                        sc_v=score((du,dv,th,sc_))
                        if sc_v>best[0]: best=(sc_v,(du,dv,th,sc_))
        P(f'{m} {s}: optimisation genes median r at 200um  initial {base:.3f} -> refined {best[0]:.3f}  params du={best[1][0]:.3f} dv={best[1][1]:.3f} (x50 = spots) rot={best[1][2]} deg scale={best[1][3]:.2f}')
        for label,pp in [('initial',p0),('refined',best[1])]:
            for block in (1,2,3,5):
                Dl,Vl,fd,fv=matched(s_idx,u,v,pp,d,shared,block); keep=(fd>=0.1)&(fv>=0.1)
                r=colcorr(Dl[:,keep],Vl[:,keep]); rng=np.random.default_rng(0); rs=colcorr(Dl[rng.permutation(len(Dl))][:,keep],Vl[:,keep])
                g=pd.DataFrame({'gene':shared[keep],'r':r,'r_shuffled':rs}).sort_values('r',ascending=False)
                summary.append(dict(panel=m,sample=s,alignment=label,scale_um=100*block,n_spots=len(Dl),n_genes=int(keep.sum()),median_r=np.nanmedian(r),median_r_shuffled=np.nanmedian(rs),
                    n_r_gt_0_3=int((r>0.3).sum()),n_r_gt_0_5=int((r>0.5).sum()),top10=', '.join(f'{a}({b:.2f})' for a,b in g.head(10)[['gene','r']].values)))
                if label=='refined': g.to_csv(f'{OUT}/spot_gene_corr_refined_{m}_{s}_{100*block}um.csv',index=False)
        json.dump(dict(du=best[1][0],dv=best[1][1],rot_deg=best[1][2],scale=best[1][3],opt_genes=list(genes_opt)),open(f'{OUT}/grid_refinement_{m}_{s}.json','w'))
sm=pd.DataFrame(summary); sm.to_csv(f'{OUT}/spot_corr_multiscale_summary.csv',index=False)
P(sm.drop(columns='top10').round(3).to_string(index=False))
for _,r_ in sm[(sm.alignment=='refined')&(sm.scale_um.isin([100,200]))].iterrows(): P(r_.panel,r_['sample'],r_.scale_um,'um top:',r_.top10)
os.system(f'cp {OUT}/spot_corr_multiscale_summary.csv {OUT}/spot_corr_refine_log.txt {OUT}/grid_refinement_*.json {OUT}/spot_gene_corr_refined_*_200um.csv .')
