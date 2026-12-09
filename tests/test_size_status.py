import pytest
from app.measurement.size_status import size_status


@pytest.mark.parametrize('value,expected',[(54.499,'偏小'),(54.5,'刚好'),(55.,'刚好'),(55.5,'刚好'),(55.501,'偏大'),(None,'待测量'),(float('nan'),'待测量')])
def test_size_status_with_inclusive_half_mm_tolerance(value,expected):
    assert size_status(value,55.,.5)==expected


def test_size_status_uses_configured_nominal_and_tolerance():
    assert size_status(62.,62.,.2)=='刚好'
    assert size_status(62.201,62.,.2)=='偏大'
