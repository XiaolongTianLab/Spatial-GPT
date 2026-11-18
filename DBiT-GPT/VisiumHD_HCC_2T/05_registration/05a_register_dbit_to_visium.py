# HCC_2T Visium HD analysis | step 05a | Register DBiT H&E to Visium H&E; DBiT ROI polygon on each Visium section
# Original filename: register_dbit_to_visium_v3.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""v2: register DBiT whole-section H&E (PPT image4) to Visium H&E using tissue-outline + hematoxylin-channel
correlation (robust to stain/colour differences). 8 orientations x rotation grid, then Nelder-Mead refinement.
Independent check: PPT ROI zoom (image5) vs Visium H&E resampled into the mapped ROI."""
import os, json, numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from skimage.color import rgb2hed, rgb2hsv
from skimage.filters import threshold_otsu, gaussian
from skimage.morphology import binary_closing, disk, remove_small_objects
from scipy.ndimage import binary_fill_holes, label
from skimage.transform import SimilarityTransform, warp, AffineTransform
from scipy.optimize import minimize
BASE=os.environ['HCC_BASE']; SR=f'{BASE}/spaceranger'; OUT=f'{BASE}/analysis/taskC_compare_dbit'; os.makedirs(OUT,exist_ok=True)
ROI_FRAC=(0.232,0.463,0.513,0.744); N=480   # v3: ROI located by matching PPT image5 inside image4 (NCC 0.67, image5 = whole rotated 90 deg)
def small(path,n=N):
    im=Image.open(path).convert('RGB'); s=n/max(im.size); return np.asarray(im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS)), s
def mask_of(rgb):
    sat=rgb2hsv(rgb)[...,1]; m=sat>threshold_otsu(sat); m=binary_closing(m,disk(3)); m=binary_fill_holes(m)
    lab,n=label(m); 
    if n>1: sizes=np.bincount(lab.ravel()); sizes[0]=0; m=lab==sizes.argmax()
    return m
def hchan(rgb,m):
    h=rgb2hed(rgb)[...,0]; h=gaussian(h,2); v=h[m]; return np.where(m,(h-v.mean())/v.std(),0.0)
def orient(a,k,f):
    b=np.rot90(a,k); return np.fliplr(b) if f else b
def orient_pts(xy,shape,k,f):
    h,w=shape; x,y=xy[:,0].astype(float).copy(),xy[:,1].astype(float).copy()
    for _ in range(k): x,y=y,(w-1)-x; h,w=w,h
    if f: x=(w-1)-x
    return np.c_[x,y]
def make_T(p,cD,cV):
    s,th,tx,ty=p; t=np.deg2rad(th)
    return (SimilarityTransform(translation=-cD)+SimilarityTransform(scale=s,rotation=t)+SimilarityTransform(translation=cV+np.array([tx,ty])))
def score(p,Dm,Dh,Vm,Vh,cD,cV):
    T=make_T(p,cD,cV); wm=warp(Dm.astype(float),T.inverse,output_shape=Vm.shape,order=0)>0.5
    wh=warp(Dh,T.inverse,output_shape=Vm.shape,order=1)
    inter=wm&Vm; iou=inter.sum()/max((wm|Vm).sum(),1)
    if inter.sum()<500: return -1,iou,0
    a=wh[inter]; b=Vh[inter]; ncc=np.corrcoef(a,b)[0,1]
    return ncc*iou+0.5*iou, iou, ncc
dbit_rgb,ds=small('dbit_HCC2T_whole_HE.jpg'); Dm0=mask_of(dbit_rgb); Dh0=hchan(dbit_rgb,Dm0)
roi_rgb=np.ascontiguousarray(np.rot90(np.asarray(Image.open('dbit_ROI_HE.png').convert('RGB')),3))   # into whole-H&E orientation
rows=[]; summary=[]
fig,ax=plt.subplots(2,4,figsize=(7.2,3.9),gridspec_kw=dict(wspace=0.05,hspace=0.12))
for i,s in enumerate(['HCC_2T_1','HCC_2T_4']):
    vis_rgb,vs=small(f'{SR}/{s}/outs/spatial/tissue_hires_image.png'); Vm=mask_of(vis_rgb); Vh=hchan(vis_rgb,Vm)
    cV=np.array(np.nonzero(Vm)[::-1]).mean(1)
    cands=[]
    for k in range(4):
        for f in (False,True):
            Dm=orient(Dm0,k,f); Dh=orient(Dh0,k,f); cD=np.array(np.nonzero(Dm)[::-1]).mean(1); s0=np.sqrt(Vm.sum()/Dm.sum())
            best=(-9,None)
            for th in range(-30,31,3):
                sc,iou,ncc=score((s0,th,0,0),Dm,Dh,Vm,Vh,cD,cV)
                if sc>best[0]: best=(sc,(s0,th,0,0))
            r=minimize(lambda p:-score(p,Dm,Dh,Vm,Vh,cD,cV)[0],best[1],method='Nelder-Mead',options=dict(maxiter=400,xatol=0.2,fatol=1e-4,initial_simplex=None))
            sc,iou,ncc=score(r.x,Dm,Dh,Vm,Vh,cD,cV)
            cands.append(dict(sample=s,rot90=k,mirror=f,score=sc,iou=iou,ncc_hematoxylin=ncc,scale=r.x[0],rot_deg=r.x[1],tx=r.x[2],ty=r.x[3],cD=cD,cV=cV))
    cdf=pd.DataFrame(cands).sort_values('score',ascending=False); rows.append(cdf.drop(columns=['cD','cV']))
    b=cdf.iloc[0]; k,f=int(b.rot90),bool(b.mirror); T=make_T((b.scale,b.rot_deg,b.tx,b.ty),b.cD,b.cV)
    print(s,'best',k,f,'score',round(b.score,3),'iou',round(b.iou,3),'ncc',round(b.ncc_hematoxylin,3),'| 2nd score',round(cdf.iloc[1].score,3),'iou',round(cdf.iloc[1].iou,3),'ncc',round(cdf.iloc[1].ncc_hematoxylin,3))
    h,w=Dm0.shape; x0,y0,x1,y1=ROI_FRAC
    corners=np.array([[x0*w,y0*h],[x1*w,y0*h],[x1*w,y1*h],[x0*w,y1*h]])
    roi_small=T(orient_pts(corners,(h,w),k,f)); roi_hr=roi_small/vs
    sf=json.load(open(f'{SR}/{s}/outs/binned_outputs/square_050um/spatial/scalefactors_json.json')); hs=sf['tissue_hires_scalef']; um_px=sf['microns_per_pixel']/hs
    pos=pd.read_parquet(f'{SR}/{s}/outs/binned_outputs/square_050um/spatial/tissue_positions.parquet')
    bx=pos.pxl_col_in_fullres*hs; by=pos.pxl_row_in_fullres*hs
    cap=np.array([[bx.min(),by.min()],[bx.max(),by.min()],[bx.max(),by.max()],[bx.min(),by.max()]])
    from matplotlib.path import Path
    P=Path(roi_hr); inside=P.contains_points(np.c_[bx,by])
    rng=np.random.default_rng(0); lo,hi=roi_hr.min(0),roi_hr.max(0); pts=rng.uniform(lo,hi,(200000,2)); pts=pts[P.contains_points(pts)]
    in_cap=((pts[:,0]>=bx.min())&(pts[:,0]<=bx.max())&(pts[:,1]>=by.min())&(pts[:,1]<=by.max())).mean()
    side=np.mean(np.linalg.norm(np.diff(np.vstack([roi_hr,roi_hr[:1]]),axis=0),axis=1))*um_px
    whole_side=np.sqrt(Vm.sum())/vs*um_px
    # independent check: resample Visium H&E into ROI frame (ROI image corners <-> roi_hr corners, oriented order)
    full=np.asarray(Image.open(f'{SR}/{s}/outs/spatial/tissue_hires_image.png').convert('RGB'))
    R=400; rr=np.asarray(Image.fromarray(roi_rgb).resize((R,R)))
    src=np.array([[0,0],[R,0],[R,R],[0,R]],float); A=AffineTransform(); A.estimate(src,roi_hr)
    vis_roi=warp(full,A,output_shape=(R,R),preserve_range=True).astype(np.uint8)
    # compare in DBiT frame orientation: the ROI image is in DBiT orientation, corners were listed in DBiT order -> direct comparison
    m1=mask_of(rr)|True; hr_=gaussian(rgb2hed(rr)[...,0],3); hv_=gaussian(rgb2hed(vis_roi)[...,0],3)
    ncc_roi=np.corrcoef(hr_.ravel(),hv_.ravel())[0,1]
    # null: same check at 8 random offsets of the ROI inside the tissue
    null=[]
    for _ in range(20):
        off=rng.uniform(-0.35,0.35,2)*whole_side/um_px; Bn=AffineTransform(); Bn.estimate(src,roi_hr+off)
        vn=warp(full,Bn,output_shape=(R,R),preserve_range=True).astype(np.uint8); null.append(np.corrcoef(hr_.ravel(),gaussian(rgb2hed(vn)[...,0],3).ravel())[0,1])
    summary.append(dict(sample=s,rot90=k,mirror=f,score=b.score,iou=b.iou,ncc_hematoxylin=b.ncc_hematoxylin,second_best_score=cdf.iloc[1].score,
        roi_side_um=side,tissue_side_um=whole_side,frac_roi_inside_capture=in_cap,n_bins_in_roi=int(inside.sum()),roi_check_ncc=ncc_roi,roi_check_null_mean=np.mean(null),roi_check_null_max=np.max(null)))
    pos.assign(in_dbit_roi=inside)[['barcode','in_dbit_roi']].to_csv(f'{OUT}/{s}_bins_in_dbit_roi_v3.csv',index=False); np.save(f'{OUT}/{s}_dbit_roi_polygon_hires_px_v3.npy',roi_hr)
    a0=ax[i,0]; a0.imshow(full); a0.add_patch(plt.Polygon(cap,fill=False,ec='#00A0C8',lw=1.2)); a0.add_patch(plt.Polygon(roi_hr,fill=False,ec='#E3001B',lw=1.2)); a0.axis('off')
    wd=warp(orient(dbit_rgb,k,f),T.inverse,output_shape=vis_rgb.shape[:2],preserve_range=True).astype(np.uint8)
    yy,xx=np.indices(Vm.shape); cb=((yy//40+xx//40)%2==0); ax[i,1].imshow(np.where(cb[...,None],vis_rgb,wd)); ax[i,1].axis('off')
    ax[i,2].imshow(rr); ax[i,2].axis('off'); ax[i,3].imshow(vis_roi); ax[i,3].axis('off')
    ax[i,0].text(-0.04,0.5,s,transform=ax[i,0].transAxes,rotation=90,ha='right',va='center')
ax[0,0].set_title('Capture area (cyan), DBiT ROI (red)',loc='left',fontsize=6); ax[0,1].set_title('Checkerboard Visium / DBiT',loc='left',fontsize=6)
ax[0,2].set_title('DBiT ROI H&E (whole-section orientation)',loc='left',fontsize=6); ax[0,3].set_title('Visium H&E at mapped ROI',loc='left',fontsize=6)
for e in ('png','pdf'): fig.savefig(f'{OUT}/Fig_TaskC_DBiT_ROI_on_Visium_v3.{e}',bbox_inches='tight')
pd.concat(rows).to_csv(f'{OUT}/registration_candidates_v3.csv',index=False)
sm=pd.DataFrame(summary); sm.to_csv(f'{OUT}/dbit_roi_registration_summary_v3.csv',index=False); print(sm.T.to_string())
os.system(f'cp {OUT}/Fig_TaskC_DBiT_ROI_on_Visium_v3.* {OUT}/*_v3.csv .')
