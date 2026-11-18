# HCC_2T Visium HD analysis | step 02b | Panel G (Visium HD part): per-bin nUMI / nGene table for the violin plots
# Original filename: export_bin_qc_csv.py. Set HCC_BASE to the project directory before running (see README).
import os, sys
if not os.environ.get('HCC_BASE'): sys.exit('HCC_BASE is not set. Run `source config.sh` first (copy config.example.sh to config.sh and edit the paths; see README).')
"""Per-bin (50 um) UMI / gene counts for both Visium HD sections, all bins under tissue, with DBiT-ROI flag."""
import os
import pandas as pd
AN=os.environ['HCC_BASE']+'/analysis'
out=[]
for s,lab in [('HCC_2T_4','adjacent to DBiT'),('HCC_2T_1','+3 sections')]:
    q=pd.read_csv(f'{AN}/taskA_qc_50um/{s}_bins_50um_qc.csv.gz',index_col=0)
    roi=pd.read_csv(f'{AN}/taskC_compare_dbit/{s}_bins_in_dbit_roi_v3.csv',index_col=0)['in_dbit_roi']
    d=pd.DataFrame({'sample':s,'section':lab,'barcode':q.index,'array_row':q.array_row,'array_col':q.array_col,
                    'nUMI':q.total_counts.astype(int),'nGene':q.n_genes.astype(int),'pct_mt':q.pct_mt.round(3),
                    'in_dbit_roi':roi.reindex(q.index).fillna(False).astype(bool).values,'edge_bin':(q.edge_dist_bins<2).values})
    out.append(d)
    print(s,len(d),'in ROI',int(d.in_dbit_roi.sum()),'median UMI',d.nUMI.median(),'median genes',d.nGene.median(),
          '| ROI median UMI',d[d.in_dbit_roi].nUMI.median(),'genes',d[d.in_dbit_roi].nGene.median())
D=pd.concat(out,ignore_index=True); D.to_csv('VisiumHD_HCC_2T_50um_bin_nUMI_nGene.csv',index=False)
print(D.shape)
