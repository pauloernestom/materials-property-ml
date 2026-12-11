import numpy as np
from materials_ml.stable import StableMLP

def test_stable_reproducibility_and_extrapolation():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(100,4));x[:,3]=1
    y=x[:,0]**2;g=np.repeat(np.arange(50),2)
    a=StableMLP(epochs=5).fit(x,y,groups=g)
    b=StableMLP(epochs=5).fit(x,y,groups=g)
    assert not a.fit_groups_&a.validation_groups_
    assert not a.keep_[3]
    np.testing.assert_allclose(a.predict(x),b.predict(x),atol=1e-6)
    extreme=np.full((2,4),1e12)
    assert np.max(abs(a.transform(extreme)))<=8
    assert np.isfinite(a.predict(extreme)).all()
