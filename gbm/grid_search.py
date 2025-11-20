
import numpy as np
from itertools import product
from gbm.gbm import GBMRegressor,rmse,mae
from gbm.stump import DecisionStumpRegressor

def grid_search(x_train,y_train,x_val,y_val,param_grid,subsample=1.0,random_state=None,verbose=False):
    keys=list(param_grid.keys())
    best_score=float("inf")
    best_params=None
    results=[]
    for vals in product(*(param_grid[k] for k in keys)):
        params=dict(zip(keys,vals))
        l2_reg=params.get('l2_reg',0.0)
        min_samples_leaf=params.get('min_samples_leaf',1)
        def factory(l2_reg=l2_reg,min_samples_leaf=min_samples_leaf):
            return DecisionStumpRegressor(min_samples_leaf=min_samples_leaf,l2_reg=l2_reg)
        gbm=GBMRegressor(factory,
                         n_estimators=params['n_estimators'],
                         learning_rate=params['learning_rate'],
                         subsample=subsample,
                         random_state=random_state)
        gbm.fit(x_train,y_train,verbose=False)
        preds=gbm.predict(x_val)
        score=rmse(y_val,preds)
        results.append({'params':params,'val_rmse':score})
        if verbose:print(params,score)
        if score<best_score:
            best_score=score
            best_params=params
    return best_params,best_score,results
