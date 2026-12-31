import matplotlib; matplotlib.use('Agg')
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix
r=Path('results');p=pd.read_csv(r/'predictions.csv');c=np.load(r/'curves.npy')
navy='#102F43';teal='#007D78';red='#BB4C2E'
plt.rcParams.update({'font.family':'Microsoft JhengHei','font.size':16,'axes.spines.top':False,'axes.spines.right':False,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy})
def fig(w=8,h=4.8):return plt.subplots(figsize=(w,h),layout='constrained')[1]
def save(n):plt.savefig(r/(n+'.png'),dpi=160,transparent=True,bbox_inches='tight');plt.close()
q=np.load(r/'example.npy')
for name,frames in [('motion',[0,np.argmin(q[:,0,1]),len(q)-1]),('pose',[np.argmin(q[:,0,1])])]:
 ax=fig(10 if len(frames)>1 else 5,5)
 v=q[frames[len(frames)//2],18]-q[frames[len(frames)//2],23];v[1]=0;v/=np.linalg.norm(v)
 for k,j in enumerate(frames):
  a=q[j];x=(a-a[0])@v+k*1.35;y=a[:,1]
  for ids,col in zip([[0,1,2,3,4,5],[3,6,7,8,9,10],[3,11,12,13,14,15],[0,21,22,23,24,25],[0,16,17,18,19,20]],[navy,teal,navy,navy,red]):
   ax.plot(x[ids],y[ids],'-o',lw=5,ms=8,color=col)
 ax.axis('off');ax.set_aspect('equal');save(name)
ax=fig()
for i,col,label in [(0,teal,'正確（78 次）'),(1,red,'錯誤（96 次）')]:
 z=c[p.error==i];ax.plot(z.mean(0),lw=3,color=col,label=label);ax.fill_between(range(101),*np.percentile(z,[25,75],axis=0),color=col,alpha=.13)
ax.set(xlabel='動作進度（%）',ylabel='前膝夾角（度）');ax.legend(frameon=False,fontsize=13,loc='lower right');save('curve')
ax=fig();f=pd.read_csv(r/'folds.csv').query("Model=='SVM'");a=f.Accuracy*100
bars=ax.bar(f.ID,a,color=[red if t<60 else teal for t in a]);ax.bar_label(bars,fmt='%.1f',fontsize=13,padding=4);ax.set(ylim=(0,113),xlabel='受試者編號',ylabel='準確率（%）',xticks=f.ID);save('fold')
ax=fig(6,5);m=confusion_matrix(p.error,p.SVM);ax.imshow([[1,0],[0,1]],cmap=plt.matplotlib.colors.ListedColormap(['#FBE6DD','#D5EFEC']))
for i,j in np.ndindex(2,2):ax.text(j,i,str(m[i,j]),ha='center',va='center',fontsize=33,weight='bold',color=teal if i==j else red)
ax.set_xticks([0,1],['預測正確','預測錯誤']);ax.set_yticks([0,1],['實際正確','實際錯誤']);ax.tick_params(length=0,pad=10)
for s in ax.spines.values():s.set_visible(False)
save('matrix')
ax=fig();a=pd.read_csv(r/'importance.csv').iloc[:5,1].values*100
bars=ax.barh(['前膝平均絕對角速度','前膝活動範圍','前膝最小夾角','前膝夾角標準差','後膝活動範圍'],a,color=teal);ax.invert_yaxis();ax.bar_label(bars,fmt='%.1f%%',padding=5);ax.set(xlim=(0,18),xlabel='隨機森林平均特徵重要性（%）');save('importance')
print(p.groupby('person_id').apply(lambda x:(x.speed_only==x.error).mean()));print((p.SVM!=p.speed_only).sum())

