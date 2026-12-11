"""Actual public Matbench dataset; custom grouped protocol, not official leaderboard."""
import argparse
from pathlib import Path
import pandas as pd
from matminer.datasets import load_dataset
from materials_ml import features,evaluate
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="outputs/benchmark.csv")
    p.add_argument("--limit",type=int,default=None,help="Optional deterministic subset for integration checks")
    args=p.parse_args()
    df=load_dataset("matbench_expt_gap")
    if args.limit is not None: df=df.sample(n=min(args.limit,len(df)),random_state=42)
    X,g,_=features(df["composition"])
    rows=pd.DataFrame(evaluate(X,df["gap expt"].to_numpy(),g))
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    rows.to_csv(path,index=False)
    print("ACTUAL PUBLIC DATASET",len(df),"rows",len(set(g)),"chemical systems")
    print(rows.groupby("model")[["mae_eV","rmse_eV","coverage","group_coverage","radius_eV"]].mean().to_string())
if __name__=="__main__": main()
