import math

import mpmath as mp
import pytest
import sympy as sp

from src.baseline import fock_integrals, fock_reference, squeezed_integrals, wavefunction_wigner


@pytest.mark.parametrize("r", [0., 0.5, 1., 1.5])
def test_gaussian_normalization_and_husimi_tail(r):
    row = squeezed_integrals(r)
    for key in ["W", "W_abs", "Q"]:
        assert abs(row[key] - 1) < 5e-14
    assert abs(row["M"] - row["M_exact"]) < 5e-14
    assert abs(row["G"] - 8*math.pi*(math.cosh(r)-1)) < 1e-13
    if r == 0:
        assert abs(row["G"]) < 1e-13


@pytest.mark.parametrize("n", [1, 2])
def test_fock_mass_absolute_mass_and_purity(n):
    row = fock_integrals(n)
    assert abs(row["W"] - 1) < 2e-14
    assert abs(row["W_abs"] - fock_reference(n)) < 2e-14
    assert abs(row["W2"] - 1/(2*math.pi)) < 1e-14
    u = sp.symbols("u", nonnegative=True)
    polynomial = (-1)**n * sp.laguerre(n, 2*u)
    assert sp.integrate(polynomial*sp.exp(-u), (u, 0, sp.oo)) == 1
    assert sp.integrate(polynomial**2*sp.exp(-2*u), (u, 0, sp.oo)) == sp.Rational(1, 2)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_wigner_against_position_wavefunction(n):
    with mp.workdps(55):
        q, p = mp.mpf(".375"), mp.mpf(".625")
        u = q*q+p*p
        expected = (-1)**n * mp.laguerre(n, 0, 2*u)*mp.exp(-u)/mp.pi
        assert abs(wavefunction_wigner(n, q, p) - expected) < mp.mpf("1e-48")


def test_gaussian_covariance_identity():
    t = sp.symbols("t", positive=True)  # t=exp(r)
    det_vq = ((1+t**2)/2)*((1+t**-2)/2)
    assert sp.simplify(det_vq - ((t+1/t)/2)**2) == 0
