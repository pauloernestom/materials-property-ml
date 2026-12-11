import numpy as np
import pytest
from materials_ml import *
from sklearn.dummy import DummyRegressor
def test_features():
    x,g,n=features(["CsPbI3","Cs2Pb2I6","NaCl"])
    np.testing.assert_allclose(x[0],x[1])
    assert g[0]==g[1] and g[0]!=g[2] and x.shape[1]==len(n)
def test_groups():
    g=np.repeat(np.arange(10),3)
    for a,b in grouped_splits(g):
        assert not set(g[a])&set(g[b])
def test_radius():
    assert conformal_radius(np.arange(1,20),.1)==18
    assert np.isinf(conformal_radius([1,2],.1))
def test_evaluate():
    g=np.repeat(np.arange(30),3)
    x=np.arange(90.).reshape(-1,1)
    rows=evaluate(x,x[:,0]/90,g,models={"dummy":DummyRegressor()})
    assert len(rows)==5 and all(np.isfinite(r["mae_eV"]) for r in rows)
def test_torch():
    x=np.arange(20.).reshape(-1,1)/20
    m=TorchRegressor(epochs=2).fit(x,x[:,0])
    assert np.isfinite(m.predict(x)).all()
