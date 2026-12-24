import cv2, numpy as np, matplotlib.pyplot as plt, csv
from pathlib import Path
out=Path(__file__).resolve().parent
rng=np.random.default_rng(42); cv2.setRNGSeed(42)
K=np.array([[600.,0,320],[0,600,240],[0,0,1]])
map=np.column_stack((20*(rng.random(150)-.5),8*(rng.random(150)-.5),5+45*rng.random(150)))
gt=[]; est=[]; ratios=[]; repro=[]
for f in range(30):
 z=f*.8; C=np.array([2.5*np.sin(.15*z),1.5,z]); gt.append(C)
 yaw=np.arctan2(.375*np.cos(.15*z),1); c,s=np.cos(yaw),np.sin(yaw); R=np.array([[c,0,-s],[0,1,0],[s,0,c]])
 pc=(map-C)@R.T; uv=(pc@K.T); uv=uv[:,:2]/uv[:,2:]; ok=(pc[:,2]>1)&(uv[:,0]>=1)&(uv[:,0]<=640)&(uv[:,1]>=1)&(uv[:,1]<=480)
 W=map[ok]; U=uv[ok]+rng.normal(size=(ok.sum(),2)); n=len(W); bad=rng.choice(n,round(.3*n),replace=False); U[bad]=rng.random((len(bad),2))*[640,480]
 success,r,t,idx=cv2.solvePnPRansac(W,U,K,None,iterationsCount=1500,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 if not success: est.append([np.nan]*3); ratios.append(np.nan); repro.append(np.nan); continue
 idx=idx.ravel(); r,t=cv2.solvePnPRefineLM(W[idx],U[idx],K,None,r,t); RR=cv2.Rodrigues(r)[0]; est.append((-RR.T@t).ravel()); ratios.append(100*len(idx)/n); p=cv2.projectPoints(W[idx],r,t,K,None)[0].reshape(-1,2); repro.append(np.sqrt(np.mean(np.sum((p-U[idx])**2,axis=1))))
gt=np.array(gt); est=np.array(est); err=np.linalg.norm(est-gt,axis=1)
with open(out/'python_results.csv','w',newline='') as f:
 w=csv.writer(f); w.writerow(['Frame','GT_X','GT_Y','GT_Z','Est_X','Est_Y','Est_Z','Error_m','Inlier_pct','Reproj_RMSE_px']); w.writerows(np.column_stack((np.arange(1,31),gt,est,err,ratios,repro)))
fig=plt.figure(figsize=(10,4.5)); a=fig.add_subplot(121,projection='3d'); a.scatter(map[:,0],map[:,2],-map[:,1],s=8,alpha=.3,label='Landmarks'); a.plot(gt[:,0],gt[:,2],-gt[:,1],label='Ground truth'); a.plot(est[:,0],est[:,2],-est[:,1],'--',label='Estimated'); a.set(xlabel='X (m)',ylabel='Z (m)',zlabel='-Y (m)',title='3D trajectory'); a.legend(fontsize=8); a=fig.add_subplot(122); a.plot(gt[:,0],gt[:,2],label='Ground truth'); a.plot(est[:,0],est[:,2],'--o',ms=3,label='Estimated'); a.set(xlabel='X (m)',ylabel='Z (m)',title='Top view'); a.grid(alpha=.3); a.legend(); fig.tight_layout(); fig.savefig(out/'python_trajectory.png',dpi=180); plt.close(fig)
fig,a=plt.subplots(figsize=(8,3.5)); a.plot(np.arange(1,31),err,'o-',ms=3); a.set(xlabel='Frame',ylabel='Position error (m)',title='Localization error'); a.grid(alpha=.3); fig.tight_layout(); fig.savefig(out/'python_error.png',dpi=180)
print(np.isfinite(err).sum(),np.nanmean(err),np.sqrt(np.nanmean(err**2)),np.nanmean(ratios),np.nanmean(repro))
