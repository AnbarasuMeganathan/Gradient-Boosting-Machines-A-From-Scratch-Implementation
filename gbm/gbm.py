
import numpy as np
from .stump import DecisionStumpRegressor

def rmse(y_true,y_pred):
    return np.sqrt(np.mean((y_true-y_pred)**2))

def mae(y_true,y_pred):
    return np.mean(np.abs(y_true-y_pred))

class GBMRegressor:
    def __init__(self,base_learner_factory,n_estimators=100,learning_rate=0.1,
                 subsample=1.0,random_state=None):
        self.base_learner_factory=base_learner_factory
        self.n_estimators=int(n_estimators)
        self.learning_rate=float(learning_rate)
        self.subsample=float(subsample)
        self.random_state=random_state
        self.init_pred=None
        self.trees=[]
        self.train_indices_per_tree=[]

    def fit(self,x,y,verbose=False):
        rng=np.random.RandomState(self.random_state)
        n_samples=x.shape[0]
        self.init_pred=np.mean(y)
        pred=np.full(shape=n_samples,fill_value=self.init_pred,dtype=float)
        for m in range(self.n_estimators):
            residual=y-pred
            if self.subsample<1.0:
                idx=rng.choice(n_samples,size=int(self.subsample*n_samples),replace=False)
            else:
                idx=np.arange(n_samples)
            tree=self.base_learner_factory()
            tree.fit(x[idx],residual[idx])
            update=tree.predict(x)
            pred=pred+self.learning_rate*update
            self.trees.append(tree)
            self.train_indices_per_tree.append(idx)
            if verbose and (m%max(1,self.n_estimators//10)==0 or m==self.n_estimators-1):
                print(f"[GBM] iter {m+1}/{self.n_estimators}")
    def predict(self,x):
        pred=np.full(shape=x.shape[0],fill_value=self.init_pred,dtype=float)
        for tree in self.trees:
            pred=pred+self.learning_rate*tree.predict(x)
        return pred
