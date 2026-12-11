"""Bounded extrapolation in feature space; no target clipping."""
import copy
import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

class StableMLP(RegressorMixin,BaseEstimator):
    def __init__(self,epochs=100,hidden=64,seed=42,device="cpu",patience=12,clip=8.,weight_decay=.001):
        self.epochs=epochs
        self.hidden=hidden
        self.seed=seed
        self.device=device
        self.patience=patience
        self.clip=clip
        self.weight_decay=weight_decay
    def transform(self,X):
        z=self.scaler_.transform(self.imputer_.transform(X)[:,self.keep_])
        return np.clip(z,-self.clip,self.clip)
    def fit(self,X,y,groups=None):
        X=np.asarray(X,float); y=np.asarray(y,float)
        if groups is None: raise ValueError("Groups required for early stopping")
        groups=np.asarray(groups)
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=self.seed).split(X,groups=groups))
        self.fit_groups_=set(groups[a]); self.validation_groups_=set(groups[b])
        self.imputer_=SimpleImputer(strategy="median",keep_empty_features=True).fit(X[a])
        z=self.imputer_.transform(X[a])
        spread=np.percentile(z,75,axis=0)-np.percentile(z,25,axis=0)
        self.keep_=spread>1e-8
        if not self.keep_.any(): raise ValueError("No variable features")
        self.scaler_=RobustScaler().fit(z[:,self.keep_])
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        if self.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
        dev=torch.device(self.device)
        def tensor(v): return torch.as_tensor(v,dtype=torch.float32,device=dev)
        x=tensor(self.transform(X[a])); v=tensor(self.transform(X[b]))
        t=tensor(y[a]).reshape(-1,1); w=tensor(y[b]).reshape(-1,1)
        self.model_=torch.nn.Sequential(torch.nn.Linear(x.shape[1],self.hidden),torch.nn.ReLU(),torch.nn.Dropout(.1),torch.nn.Linear(self.hidden,1)).to(dev)
        opt=torch.optim.AdamW(self.model_.parameters(),lr=.001,weight_decay=self.weight_decay)
        best=float("inf"); stale=0; self.history_=[]
        for epoch in range(self.epochs):
            self.model_.train()
            for idx in torch.randperm(len(x),device=dev).split(128):
                opt.zero_grad()
                loss=torch.nn.functional.smooth_l1_loss(self.model_(x[idx]),t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            self.model_.eval()
            with torch.no_grad(): score=float(torch.nn.functional.l1_loss(self.model_(v),w))
            self.history_.append(score)
            if score<best-1e-5:
                best=score; state=copy.deepcopy(self.model_.state_dict()); stale=0
            else:
                stale+=1
                if stale>=self.patience: break
        if not np.isfinite(best): raise RuntimeError("Nonfinite validation loss")
        self.model_.load_state_dict(state)
        return self
    def predict(self,X):
        self.model_.eval()
        with torch.no_grad(): return self.model_(torch.as_tensor(self.transform(X),dtype=torch.float32,device=self.device)).cpu().numpy().ravel()
