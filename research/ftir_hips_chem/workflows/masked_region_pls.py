"""Raw-spectra PLS with regions of the spectrum left out (no 3600-4000, no <1425, Ann's mask). Run from the repo root.
Whole IMPROVE sites held out, k 1-30; also predicts every Addis spectrum. Read by open_pathways_20261209.ipynb."""

import sys,time
sys.path[:0]=['research/ftir_hips_chem/scripts']
import numpy as np,pandas as pd
import calibration_gain as cg, continuum_anchor as ca
B='research/ftir_hips_chem/output/tables/vibes_colab_bundle_full500/stage/data/'
wn=np.load(B+'wn.npy'); p=pd.read_csv(B+'pool_metadata.csv'); m=pd.read_csv(B+'etad_metadata.csv')
X=np.load(B+'pool_raw.npy'); XA=np.load(B+'etad_raw.npy')
q=pd.read_csv('research/ftir_hips_chem/output/tables/vibes_tau_calibration_20261116/improve_rows.csv')
bad=set(q.loc[~q.raw_qc_ok,'filter_id'].astype(str)); known=set(q.filter_id.astype(str))
keep=(p.eligible & p.FilterId.astype(str).isin(known-bad)).to_numpy()
print('keep',keep.sum(),'of eligible',p.eligible.sum(),'bad',len(bad),flush=True)
P=p[keep].reset_index(drop=True); X=X[keep]
y=P.TOR_EC_loading_ug.to_numpy(float); oc=P.TOR_OC_loading_ug.to_numpy(float); s=P.Site.to_numpy(); dt=P.date.to_numpy()
masks={'Full (4000-500)':np.ones(len(wn),bool),
'No 3600-4000':wn<=3600,'No <1425':wn>=1425,'No 3600-4000, no <1425':(wn<=3600)&(wn>=1425),
'Ann mask: no CO2 1800-2500, no >3600':(wn<=3600)&~((wn>=1800)&(wn<=2500)),
'Ann mask and no <1425':(wn<=3600)&(wn>=1425)&~((wn>=1800)&(wn<=2500))}
folds=cg.site_folds(s); U=("ATLA1","BIRM1","FRES1","PHOE1","PITT1","PUSO1")
K=30; pred={}; rows=[]
for n,mk in masks.items():
    t=time.time(); ho,ex=cg.held_out_predictions(X[:,mk],y,folds,K,predict={'a':XA[:,mk]}); pred[n]=ex['a']
    for k in range(1,K+1):
        rows.append({'mask':n,'channels':int(mk.sum()),'k':k,**cg.fair_scores(ho[:,k-1],y,s,dt,U),**cg.response(ho[:,k-1],y,oc,s,n_boot=300 if k==18 else 0)})
    print(n,mk.sum(),round(time.time()-t),flush=True)
    pd.DataFrame(rows).to_csv('research/ftir_hips_chem/output/tables/open_pathways_20261209/masks_scores.csv',index=False)
    np.savez('research/ftir_hips_chem/output/tables/open_pathways_20261209/masks_pred.npz',**{f'm{i}':v for i,v in enumerate(pred.values())},names=np.array(list(pred)),filter_id=m.filter_id.astype(str).to_numpy(),role=m.role.to_numpy(str),lot=m.LotId.to_numpy(),ext=m.ExternalFilterId.astype(str).to_numpy(),vol=m.SampleVolume_m3.to_numpy())
