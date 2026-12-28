"""Alternative switch predictions, always fitted on development participants."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
def alternatives(u,D,needed,order,dev,test):
    row=order[test]
    ids=np.arange(len(row))
    def predict(v,target,trees):
        if np.unique(target[dev]).size==1:return np.full(len(row),target[dev][0])
        if trees:
            model=ExtraTreesClassifier(n_estimators=64,max_depth=16,min_samples_leaf=20,max_features=32,random_state=10801,n_jobs=1)
            return model.fit(v[dev],target[dev]).predict(v[test])
        scale=StandardScaler().fit(v[dev]);model=LogisticRegression(C=.01,max_iter=2000,tol=1e-6)
        model.fit(scale.transform(v[dev]),target[dev]);assert model.n_iter_.max()<2000
        return model.predict(scale.transform(v[test]))
    rankx=np.c_[u,np.eye(order.shape[1])[order[:,0]]]
    return dict(literal=row[:,0],logit=predict(u,D,False),trees=predict(u,D,True),
                rank_logit=row[ids,predict(rankx,needed,False)],rank_trees=row[ids,predict(rankx,needed,True)])
