
import numpy as np

class DecisionStumpRegressor:
    def __init__(self,min_samples_leaf=1,l2_reg=0.0):
        self.feature_index=None
        self.threshold=None
        self.left_value=None
        self.right_value=None
        self.min_samples_leaf=max(1,min_samples_leaf)
        self.l2_reg=l2_reg

    def fit(self,x,y):
        n_samples,n_features=x.shape
        best_loss=float("inf")
        best=None
        for j in range(n_features):
            feature_values=x[:,j]
            order=np.argsort(feature_values)
            fv_sorted=feature_values[order]
            y_sorted=y[order]
            unique_vals,idx=np.unique(fv_sorted,return_index=True)
            if unique_vals.size==1:continue
            cumsum_y=np.cumsum(y_sorted)
            cumsum_y2=np.cumsum(y_sorted**2)
            for split_pos in range(1,n_samples):
                left_n=split_pos
                right_n=n_samples-split_pos
                if left_n<self.min_samples_leaf or right_n<self.min_samples_leaf:continue
                if fv_sorted[split_pos-1]==fv_sorted[split_pos]:continue
                left_sum=cumsum_y[split_pos-1]
                left_sum2=cumsum_y2[split_pos-1]
                right_sum=cumsum_y[-1]-left_sum
                right_sum2=cumsum_y2[-1]-left_sum2
                left_mean=left_sum/(left_n+self.l2_reg)
                right_mean=right_sum/(right_n+self.l2_reg)
                left_loss=left_sum2-2*left_mean*left_sum+left_n*(left_mean**2)
                right_loss=right_sum2-2*right_mean*right_sum+right_n*(right_mean**2)
                total_loss=left_loss+right_loss
                if total_loss<best_loss:
                    best_loss=total_loss
                    threshold=0.5*(fv_sorted[split_pos-1]+fv_sorted[split_pos])
                    best=(j,threshold,left_mean,right_mean)
        if best is None:
            self.feature_index=0
            self.threshold=float('inf')
            self.left_value=np.mean(y)
            self.right_value=self.left_value
        else:
            self.feature_index,self.threshold,self.left_value,self.right_value=best

    def predict(self,x):
        xi=x[:,self.feature_index]
        return np.where(xi<=self.threshold,self.left_value,self.right_value)
