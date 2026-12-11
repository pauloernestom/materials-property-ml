"""Composition-only regression with chemical-system grouped evaluation."""
import numpy as np
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch

def features(formulas):
    f=ElementProperty.from_preset("magpie", impute_nan=True)
    comps=[Composition(s).fractional_composition for s in formulas]
    x=np.asarray([f.featurize(c) for c in comps],float)
    groups=np.array(["-".join(sorted(e.symbol for e in c.elements)) for c in comps])
    return x,groups,f.feature_labels()

def grouped_splits(groups,n_splits=5):
    g=np.asarray(groups)
    if len(np.unique(g))<n_splits: raise ValueError("Insufficient chemical systems")
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(g)),groups=g))

class TorchRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,epochs=50,hidden=64,seed=42):
        self.epochs=epochs
        self.hidden=hidden
        self.seed=seed
    def fit(self,X,y):
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        x=torch.tensor(np.asarray(X),dtype=torch.float32)
        z=torch.tensor(np.asarray(y),dtype=torch.float32).reshape(-1,1)
        self.model_=torch.nn.Sequential(torch.nn.Linear(x.shape[1],self.hidden),torch.nn.ReLU(),torch.nn.Linear(self.hidden,1))
        opt=torch.optim.Adam(self.model_.parameters(),lr=.001)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(x)).split(128):
                opt.zero_grad()
                loss=torch.nn.functional.mse_loss(self.model_(x[idx]),z[idx])
                loss.backward()
                opt.step()
        return self
    def predict(self,X):
        self.model_.eval()
        with torch.no_grad():
            return self.model_(torch.tensor(np.asarray(X),dtype=torch.float32)).numpy().ravel()

def conformal_radius(scores,alpha=.1):
    s=np.sort(np.asarray(scores,float))
    if s.ndim!=1 or not len(s) or not np.isfinite(s).all() or np.any(s<0) or not 0<alpha<1: raise ValueError("Invalid calibration scores")
    k=int(np.ceil((len(s)+1)*(1-alpha)))
    return float(s[k-1]) if k<=len(s) else float("inf")

def evaluate(X,y,groups,n_splits=5,alpha=.1,seed=42,models=None):
    X=np.asarray(X,float); y=np.asarray(y,float); groups=np.asarray(groups)
    if X.ndim!=2 or y.shape!=(len(X),) or groups.shape!=y.shape or not np.isfinite(y).all(): raise ValueError("Invalid dataset")
    if models is None:
        models={"dummy":DummyRegressor(strategy="median"),"rf":RandomForestRegressor(n_estimators=100,random_state=seed,n_jobs=1),"hgb":HistGradientBoostingRegressor(random_state=seed),"mlp":TorchRegressor(seed=seed)}
    rows=[]
    for fold,(train,test) in enumerate(grouped_splits(groups,n_splits)):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+fold).split(X[train],groups=groups[train]))
        fit,cal=train[a],train[b]
        assert not set(groups[fit])&set(groups[cal])
        assert not set(groups[train])&set(groups[test])
        for name,model in models.items():
            pipe=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),clone(model))
            pipe.fit(X[fit],y[fit])
            pred=pipe.predict(X[test])
            cp=pipe.predict(X[cal])
            # One maximum residual per calibration chemical system.
            scores=[np.max(abs(y[cal][groups[cal]==g]-cp[groups[cal]==g])) for g in np.unique(groups[cal])]
            q=conformal_radius(scores,alpha)
            covered=abs(y[test]-pred)<=q
            rows.append(dict(fold=fold,model=name,n_fit=len(fit),n_cal=len(cal),n_test=len(test),mae_eV=float(mean_absolute_error(y[test],pred)),rmse_eV=float(np.sqrt(mean_squared_error(y[test],pred))),radius_eV=q,coverage=float(np.mean(covered)),group_coverage=float(np.mean([np.all(covered[groups[test]==g]) for g in np.unique(groups[test])]))))
    return rows
