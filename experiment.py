from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.dummy import DummyClassifier
import zipfile,io
out=Path('results');out.mkdir(exist_ok=True)
d=pd.read_csv('Segmentation.csv',sep=';').query('exercise_id==5 and mocap_erroneous==0').reset_index(drop=True)
def read(v):
 p=Path(f'Ex5/{v}-30fps.npy')
 if not p.exists():
  p.parent.mkdir(exist_ok=True);p.write_bytes(zipfile.ZipFile('3d_joints.zip').read(p.as_posix()))
 return np.load(p)[:,:,:3]
data={v:read(v) for v in d.video_id.unique()}
def angle(a,b):
 return np.degrees(np.arccos(np.clip((a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1),-1,1)))
rows=[];curves=[];poses=[]
for r in d.itertuples():
 q=data[r.video_id][r.first_frame-1:r.last_frame];assert len(q)==r.last_frame-r.first_frame+1
 a,b=(16,21) if 'left' in r.exercise_subtype else (21,16)
 t=q[:,3]-q[:,0]
 sig={'Trunk':angle(t,np.tile([0,1,0],(len(q),1)))}
 for k,j in [('Front',a),('Back',b)]:
  h,n,f=q[:,j:j+3].transpose(1,0,2)
  sig[k+'Knee']=angle(h-n,f-n);sig[k+'Hip']=angle(t,n-h)
 rows.append({k+'_'+m:fn(x) for k,x in sig.items() for m,fn in [('min',np.min),('mean',np.mean),('sd',np.std),('range',np.ptp),('speed',lambda z:abs(np.diff(z)).mean()*30)]})
 curves.append(np.interp(np.linspace(0,1,101),np.linspace(0,1,len(q)),sig['FrontKnee']))
 poses.append(q)
X=pd.DataFrame(rows);assert np.isfinite(X).all().all()
y=1-d.correctness.to_numpy();g=d.person_id.to_numpy()
pd.concat([d,X],axis=1).to_csv(out/'features.csv',index=False)
def rf():return RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=2)
models={'Majority':DummyClassifier(strategy='most_frequent'),'KNN':make_pipeline(StandardScaler(),KNeighborsClassifier(5)),'SVM':make_pipeline(StandardScaler(),SVC()),'RF':rf(),'XGBoost':XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.1,n_jobs=2,random_state=42),'RF-RFE':make_pipeline(RFE(rf(),n_features_to_select=10,step=3),rf())}
pred=d[['person_id','video_id','repetition_number']].copy();pred['error']=y
metrics=[];fold=[];imp=[]
for name,model in models.items():
 p=np.zeros_like(y)
 for tr,te in LeaveOneGroupOut().split(X,y,g):
  model.fit(X.iloc[tr],y[tr]);p[te]=model.predict(X.iloc[te])
  fold.append([name,g[te[0]],len(te),accuracy_score(y[te],p[te]),f1_score(y[te],p[te],average='macro')])
  if name=='RF':imp.append(model.feature_importances_)
 pred[name]=p
 metrics.append([name,accuracy_score(y,p),precision_score(y,p),recall_score(y,p),f1_score(y,p,average='macro'),*confusion_matrix(y,p).ravel()])
m=pd.DataFrame(metrics,columns='Model Accuracy Precision Recall MacroF1 TN FP FN TP'.split());print(m.to_string(index=False))
m.to_csv(out/'metrics.csv',index=False);pred.to_csv(out/'predictions.csv',index=False)
f=pd.DataFrame(fold,columns=['Model','ID','N','Accuracy','MacroF1']);f.to_csv(out/'folds.csv',index=False)
i=pd.Series(np.mean(imp,0),index=X.columns).sort_values(ascending=False);i.to_csv(out/'importance.csv');print(i.head())
best=m.iloc[1:].sort_values('MacroF1').iloc[-1].Model;print(f[f.Model==best])
np.save(out/'curves.npy',curves);np.save(out/'example.npy',poses[np.flatnonzero(y==0)[0]])

from sklearn.model_selection import cross_val_predict
for label,A in [('no_speed',X.filter(regex='^(?!.*speed)')),('speed_only',X[['FrontKnee_speed']])]:
 pp=cross_val_predict(models['SVM'],A,y,groups=g,cv=LeaveOneGroupOut())
 pred[label]=pp
 print(label,accuracy_score(y,pp),f1_score(y,pp,average='macro'))
pred.to_csv(out/'predictions.csv',index=False)
