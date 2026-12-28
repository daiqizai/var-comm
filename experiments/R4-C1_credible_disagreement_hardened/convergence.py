"""Training/calibration-only diagnostic. Frozen decisions are never replaced."""
from seal import *
install('convergence_access.json')
from datafit import *
rows=json.load(open(TRAIN))
split=list(csv.DictReader(open('split.csv')))
models,labels=pickle.load(open('text_models.pkl','rb'))
vec,_,original,_=models[128]
features=[];targets=[]
for k in ['model_train','cal_fit']:
    x,y,_=arrays([rows[int(r['index'])] for r in split if r['partition']==k],labels)
    features.append(vec.transform(x));targets.append(y<0)
alt=LinearSVC(C=1,class_weight='balanced',random_state=SEED,dual=True,max_iter=10000).fit(features[0],targets[0])
p=json.load(open('predev.json'))
t=p['thresholds'][0]*p['temperatures']['o128']
a,b=[m.decision_function(features[1]) for m in [original,alt]]
write('convergence.json',dict(frozen_iterations=original.n_iter_,diagnostic_iterations=alt.n_iter_,cal_max_delta=abs(a-b).max(),
    cal_threshold_crossings=int(((a>=t)!=(b>=t)).sum()),dev_rescored=False))
