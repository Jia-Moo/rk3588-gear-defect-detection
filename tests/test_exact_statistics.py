import numpy as np
import pytest
from app.common.statistics import linear_percentile


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('size',[1,2,3,17,40,101,2000,200001])
def test_linear_percentile_exactly_matches_numpy(dtype,size):
    rng=np.random.default_rng(size)
    for values in [rng.normal(size=size).astype(dtype),np.ones(size,dtype),rng.integers(-5,6,size).astype(dtype)]:
        original=values.copy()
        for q in [0,5,50,78,95,99,100]:
            assert linear_percentile(values,q)==np.percentile(values,q)
        assert np.array_equal(values,original)


@pytest.mark.parametrize('values',[np.array([1.,np.nan,2.]),np.array([-np.inf,0.,1.]),np.array([0.,1.,np.inf]),np.array([1,3,2])])
def test_unusual_values_follow_numpy_reference(values):
    with np.errstate(invalid='ignore'):
        for q in [0,5,50,95,100]:
            actual=linear_percentile(values,q)
            expected=np.percentile(values,q)
            assert np.array_equal(actual,expected,equal_nan=True)


def test_empty_percentile_preserves_numpy_error():
    with pytest.raises(IndexError):linear_percentile(np.array([],dtype=float),95)
