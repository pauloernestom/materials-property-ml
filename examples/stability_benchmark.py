"""Full public-data OOF diagnostics, with original protocol as comparison."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matminer.datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from materials_ml.core import features, grouped_splits, conformal_radius, TorchRegressor
from materials_ml.stable import StableMLP

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--output",default="outputs/v011")
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    df=load_dataset("matbench_expt_gap")
    X,g,names=features(df["composition"]); y=df["gap expt"].to_numpy()
    rows=[]; curves=[]; diagnostics=[]
    for fold,(train,test) in enumerate(grouped_splits(g)):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=args.seed+fold).split(X[train],groups=g[train]))
        fit,cal=train[a],train[b]
        assert not set(g[fit])&set(g[cal]) and not set(g[train])&set(g[test])
        models={"dummy":DummyRegressor(strategy="median"),"rf":RandomForestRegressor(n_estimators=100,random_state=args.seed,n_jobs=1),"hgb":HistGradientBoostingRegressor(random_state=args.seed),"mlp_legacy":TorchRegressor(seed=args.seed),"mlp_stable":StableMLP(seed=args.seed,device=args.device)}
        for name,m in models.items():
            if name=="mlp_stable":
                m.fit(X[fit],y[fit],groups=g[fit])
                assert not m.fit_groups_&m.validation_groups_
                extreme=np.max(abs(m.scaler_.transform(m.imputer_.transform(X[test])[:,m.keep_])),axis=1)
            else:
                m=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),m).fit(X[fit],y[fit])
                z=m[:-1].transform(X[test])
                extreme=np.max(abs(z),axis=1)
                if name=="mlp_legacy":
                    for i in np.argsort(extreme)[-10:]:
                        j=int(np.argmax(abs(z[i])))
                        diagnostics.append(dict(fold=fold,row=int(test[i]),feature=names[j],standardized=float(z[i,j]),train_scale=float(m[1].scale_[j]),raw_value=float(X[test[i],j])))
            pred=m.predict(X[test]); cp=m.predict(X[cal])
            q=conformal_radius([np.max(abs(y[cal][g[cal]==k]-cp[g[cal]==k])) for k in np.unique(g[cal])])
            for i,j in enumerate(test):
                rows.append(dict(row=int(j),formula=df.iloc[j]["composition"],group=g[j],fold=fold,model=name,actual=y[j],predicted=pred[i],residual=pred[i]-y[j],radius=q,covered=abs(pred[i]-y[j])<=q,max_abs_scaled=extreme[i]))
        # Learning curves: nested subsets of fit groups, fixed held-out fold.
        rng=np.random.default_rng(args.seed+fold); order=rng.permutation(np.unique(g[fit]))
        for frac in (.25,.5,1.):
            sub=fit[np.isin(g[fit],order[:max(2,int(len(order)*frac))])]
            m=StableMLP(seed=args.seed,device=args.device).fit(X[sub],y[sub],groups=g[sub])
            curves.append(dict(fold=fold,fraction=frac,n_rows=len(sub),mae=float(np.mean(abs(m.predict(X[test])-y[test])))))
    oof=pd.DataFrame(rows);oof.to_csv(root/"oof.csv",index=False)
    assert not oof.duplicated(["model","row"]).any()
    assert len(oof)==5*len(df)
    pd.DataFrame(diagnostics).to_csv(root/"legacy_feature_diagnostics.csv",index=False)
    oof.assign(abs_error=abs(oof.residual)).sort_values("abs_error",ascending=False).groupby("model").head(20).to_csv(root/"worst_predictions.csv",index=False)
    summary=[]
    for (model,fold),s in oof.groupby(["model","fold"]):
        summary.append(dict(model=model,fold=fold,mae_eV=abs(s.residual).mean(),rmse_eV=np.sqrt((s.residual**2).mean()),coverage=s.covered.mean(),group_coverage=s.groupby("group").covered.all().mean(),radius_eV=s.radius.iloc[0]))
    stats=pd.DataFrame(summary);stats.to_csv(root/"benchmark.csv",index=False)
    print("ACTUAL PUBLIC DATASET",len(df),"rows",len(set(g)),"chemical systems")
    print(stats.groupby("model").mean(numeric_only=True).drop(columns="fold").to_string())
    print("WORST LEGACY",oof[oof.model=="mlp_legacy"].loc[lambda s:abs(s.residual).nlargest(1).index].to_string(index=False))
    for name,s in oof.groupby("model"):
        fig,ax=plt.subplots();ax.scatter(s.actual,s.predicted,s=5,alpha=.4)
        lo=min(s.actual.min(),s.predicted.min());hi=max(s.actual.max(),s.predicted.max())
        ax.plot([lo,hi],[lo,hi],"k--");ax.set(xlabel="Experimental gap (eV)",ylabel="Predicted gap (eV)",title=name)
        fig.savefig(root/f"parity_{name}.png",dpi=180,bbox_inches="tight");plt.close(fig)
        fig,ax=plt.subplots();ax.hist(s.residual,bins=80);ax.set(xlabel="Residual (eV)",ylabel="Count",title=name)
        fig.savefig(root/f"residual_{name}.png",dpi=180,bbox_inches="tight");plt.close(fig)
    lc=pd.DataFrame(curves);lc.to_csv(root/"learning_curve.csv",index=False)
    agg=lc.groupby("fraction").mae.agg(["mean","std"])
    fig,ax=plt.subplots();ax.errorbar(agg.index,agg["mean"],yerr=agg["std"],marker="o");ax.set(xlabel="Fraction of fit groups",ylabel="Held-out MAE (eV)")
    fig.savefig(root/"learning_curve.png",dpi=180,bbox_inches="tight");plt.close(fig)
if __name__=="__main__": main()
