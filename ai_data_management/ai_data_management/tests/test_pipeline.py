import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from data_manager import run_pipeline

def test_pipeline():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60), "c": ["x"] * 60})
    df.loc[3, "a"] = np.nan
    df = pd.concat([df, df.iloc[:2]])
    r = run_pipeline(df, k=3)
    assert r["after"]["duplicate_rows"] == 0
    assert r["after"]["total_missing"] == 0
    assert "cluster" in r["data"].columns

if __name__ == "__main__":
    test_pipeline(); print("All tests passed")
