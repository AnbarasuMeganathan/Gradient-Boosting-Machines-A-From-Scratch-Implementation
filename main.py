
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.preprocessing import StandardScaler
import numpy as np
from gbm.stump import DecisionStumpRegressor
from gbm.gbm import GBMRegressor,rmse
from gbm.grid_search import grid_search


def main():
    data=fetch_california_housing()
    x,y=data.data,data.target
    x,y=shuffle(x,y,random_state=42)
    x=StandardScaler().fit_transform(x)
    x_temp,x_test,y_temp,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
    x_train,x_val,y_train,y_val=train_test_split(x_temp,y_temp,test_size=0.25,random_state=42)

    baseline=lambda:DecisionStumpRegressor(1,0.0)
    gbm=GBMRegressor(baseline,100,0.1,1.0,42)
    gbm.fit(x_train,y_train)
    print("Baseline RMSE:",rmse(y_val,gbm.predict(x_val)))

if __name__=="__main__":
    main()
