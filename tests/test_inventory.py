import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inventory import eoq, reorder_point, safety_stock  # noqa: E402


def test_safety_stock_z_95():
    # z(0.95) = 1.645; sigma=10, lead=4 days -> 1.645*10*2 = 32.9
    assert safety_stock(10, 4, 0.95) == pytest.approx(32.9, abs=0.1)


def test_reorder_point():
    rop = reorder_point(100, 7, 10, 0.95)
    assert rop == pytest.approx(700 + safety_stock(10, 7, 0.95), abs=0.1)


def test_eoq_known_value():
    # sqrt(2*10000*50/2) = sqrt(500000) ~ 707.1
    assert eoq(10000, 50, 2) == pytest.approx(707.1, abs=0.1)


def test_higher_service_level_more_safety_stock():
    assert safety_stock(10, 7, 0.99) > safety_stock(10, 7, 0.90)
