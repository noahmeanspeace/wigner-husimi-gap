from fractions import Fraction as F
from math import factorial

import pytest
import sympy as sp

from src.qubit import compact_certificate, polar_and_disk, rice_moments


def test_exact_compact_interval_and_exterior():
    lower, tail = compact_certificate()
    assert len(lower) == 29
    assert min(lower) > F(3, 1000)
    assert tail < F(1, 1000) < lower[0]
    assert sum(F(10, 3)**j/factorial(j) for j in range(6)) > 20
    # pi=16 atan(1/5)-4 atan(1/239), alternating bounds.
    assert 16*(F(1, 5)-F(1, 3*5**3))-F(4, 239) > F(314, 100)


def test_shifted_wigner_polynomial():
    q, p, k = sp.symbols("q p k", real=True)
    polynomial = k*k + 2*sp.sqrt(2)*k*q + 2*(q*q+p*p)-1
    assert sp.expand(polynomial-((sp.sqrt(2)*q+k)**2+2*p*p-1)) == 0


@pytest.mark.parametrize("k", ["0", "1.375", "3", "8"])
def test_two_integral_geometries(k):
    m, b = rice_moments(k)
    m2, b2 = polar_and_disk(k)
    assert abs(m-m2) < 1e-47
    assert abs(b-b2) < 1e-48
    assert m*m-8*m.context.pi*b > 0
