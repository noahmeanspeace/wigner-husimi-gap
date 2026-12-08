import json
from decimal import Decimal
from fractions import Fraction
from math import factorial
from pathlib import Path
import subprocess
import sys

import mpmath as mp
from mpmath.ctx_iv import MPIntervalContext
import pytest
import sympy as sp

from src.rigorous_verify import (_bounds, _polys, _square_hermitian, _squared,
                                 _state, certify)


def enclosed(interval, value):
    assert mp.mpf(interval[0]) <= value <= mp.mpf(interval[1])


@pytest.mark.parametrize("bad", [[], [["nan","0"]], [["0","0"]], [[0.1,"0"]],
                                  [["1/3","0"]], [["1","1","1"]]])
def test_exact_decimal_contract(bad):
    with pytest.raises(ValueError):
        certify({"coefficients": bad})


def test_vacuum_normalization_rounding_and_trailing_zeros():
    text = "0.10000000000000000000000000000000000000000000000000000001"
    result = certify({"coefficients": [[text,"-.3"], ["0","0"]]})
    assert Fraction(result["norm_squared_exact"]) == Fraction(text)**2 + Fraction(3,10)**2
    assert result["degree"] == 0
    assert result["G"] == ["0","0"]
    assert result["sign"] == "exact_zero"
    with mp.workdps(100):
        enclosed(result["integral_sqrt_Q"], mp.sqrt(8*mp.pi))
    iv = MPIntervalContext()
    iv.dps = 80
    for s in (1,-1):
        l, h = map(Decimal, _bounds(s*iv.mpf(1)/7, 16))
        assert Fraction(l) <= Fraction(s,7) <= Fraction(h)


@pytest.mark.parametrize("n", [1, 2])
def test_fock_phase_space_integrals(n):
    result = certify({"coefficients": [["0","0"]]*n+[["0","-.72"]]}, rings=48)
    assert result["budget"]["A"]["angular_sectors"] == 1
    t = sp.Symbol("t", nonnegative=True)
    v = (-1)**n*sp.laguerre(n,2*t)
    assert sp.integrate(v*sp.exp(-t), (t,0,sp.oo)) == 1
    assert sp.integrate(v**2*sp.exp(-2*t), (t,0,sp.oo)) == sp.Rational(1,2)
    with mp.workdps(80):
        zeros = [mp.mpf(str(x.evalf(85))) for x in sp.solve(v,t)]
        b = sum(abs(mp.quad(lambda x: mp.exp(-x)*mp.laguerre(n,0,2*x), [l,r]))
                for l,r in zip([0]+zeros, zeros+[mp.inf]))
        a = mp.power(2, mp.mpf(n)/2)*mp.gamma(1+mp.mpf(n)/2)/mp.sqrt(factorial(n))
        enclosed(result["A"], a)
        enclosed(result["B_integral_abs_W"], b)
        enclosed(result["G"], 8*mp.pi*(a*a-b))
        assert mp.mpf(result["G"][0]) > 0


def qubit_reference(c0, c1):
    # Gaussian norm of a translated 2D normal (Rice mean). The negative W disk
    # has radius 1/2 and centre of modulus nu/2 in coherent-amplitude units.
    nu = abs(c0/c1)
    amp = abs(c1)/mp.sqrt(abs(c0)**2+abs(c1)**2)
    x = nu**2/4
    a = amp*mp.sqrt(mp.pi/2)*mp.exp(-x)*(
        (1+2*x)*mp.besseli(0,x)+2*x*mp.besseli(1,x))
    def negative(r):
        return r*(1-4*r*r)*mp.exp(-2*r*r-nu**2/2)*mp.besseli(0,2*nu*r)
    b = 1+8*amp**2*mp.quad(negative,[0,mp.mpf("0.5")])
    return a, b, 8*mp.pi*(a*a-b)


def test_complex_grid_radius_refinement_and_tails():
    state = {"coefficients": [["0.6","0.3"], ["-.2",".8"]]}
    with mp.workdps(80):
        a,b,g = qubit_reference(mp.mpc(".6",".3"),mp.mpc("-.2",".8"))
        widths = []
        for r, nr, nt in [(2,8,8),(6,24,16),(8,64,32)]:
            result = certify(state, method="grid", radius=r, rings=nr, sectors=nt)
            enclosed(result["A"],a)
            enclosed(result["B_integral_abs_W"],b)
            enclosed(result["G"],g)
            widths.append(mp.mpf(result["G"][1])-mp.mpf(result["G"][0]))
            if r == 2:
                assert mp.mpf(result["budget"]["A"]["spatial_tail_upper"][1]) > mp.mpf(".1")
        assert widths[2] < widths[1] < widths[0]
        assert result["sign"] == "strict_positive"


def test_near_reference_and_global_phase():
    with mp.workdps(180):
        for eps in (".001","1e-10"):
            a,b,g = qubit_reference(mp.mpf(1), mp.mpc(0,eps))
            with mp.workdps(135):
                repeat = qubit_reference(mp.mpf(1), mp.mpc(0,eps))
            result = certify({"coefficients":[["0","-2"],[str(2*Decimal(eps)),"0"]]})
            assert result["method"] == "zero_free_disk"
            for key, exact, check in zip(("A","B_integral_abs_W","G"), (a,b,g), repeat):
                assert abs(check-exact) <= abs(exact)*mp.mpf("1e-85")
                enclosed(result[key],exact)
                enclosed(result[key],check)
            assert mp.mpf(result["G"][0]) > g*mp.mpf(".9999")


def test_w_polynomial_against_wavefunction_fourier():
    rows = [[".4","-.2"],[".7",".1"],["-.31",".19"],[".12",".33"]]
    vals, norm = _state({"coefficients":rows})
    iv = MPIntervalContext()
    iv.dps = 66
    _, w = _polys(iv, vals, norm)
    with mp.workdps(95):
        coeff = [mp.mpc(*row) for row in rows]
        scale = mp.sqrt(sum(abs(c)**2 for c in coeff))
        def psi(x):
            return mp.exp(-x*x/2)*sum(c*mp.hermite(k,x)/mp.sqrt(2**k*factorial(k))
                                     for k,c in enumerate(coeff))/(scale*mp.pi**mp.mpf(".25"))
        q, p = mp.mpf(".75"), mp.mpf("-.5")
        w_direct = mp.quad(lambda y: mp.re(psi(q+y)*mp.conj(psi(q-y))*mp.exp(-2j*p*y)),
                           [-mp.inf,0,mp.inf])/mp.pi
        z = iv.mpc(".75",".5")/iv.sqrt(2)
        zbar = iv.mpc(z.real,-z.imag)
        # Integer powers via multiplication avoid any branch choices.
        powers, conjugates = [iv.mpc(1)], [iv.mpc(1)]
        for _ in range(3):
            powers.append(powers[-1]*z)
            conjugates.append(conjugates[-1]*zbar)
        v = sum(c*powers[j]*conjugates[k] for (j,k),c in w.items())
        value = v.real*iv.exp(-iv.mpf(13)/16)/iv.pi
        enclosed(_bounds(value,60),w_direct)


def test_integer_dense_square_matches_direct_products():
    poly = {}
    for j in range(11):
        for k in range(j+1):
            a = (-1)**k*((1 << (41+j))-3*k)
            b = (j-k)*((-1)**j)*(1 << (27+k))
            poly[j,k] = a,b
            poly[k,j] = a,-b
    assert _square_hermitian(poly) == {k:v for k,v in _squared(poly).items() if v != (0,0)}


def test_high_fock_coarse_grid_returns_honest_interval():
    from scipy.special import roots_laguerre

    n = 24
    result = certify({"coefficients": [["0","0"]]*n+[["1","0"]]},
                     radius=9, rings=8, sectors=2)
    with mp.workdps(75):
        a = mp.power(2, n//2)*mp.factorial(n//2)/mp.sqrt(mp.factorial(n))
        roots = [mp.findroot(lambda t: mp.laguerre(n,0,2*t), mp.mpf(float(x))/2)
                 for x in roots_laguerre(n)[0]]
        assert len(set(roots)) == n
        # Polynomial antiderivative of exp(-t)*L_n(2t) on each sign interval.
        def upper(t):
            return mp.fsum((-2)**k * mp.binomial(n,k) * mp.gammainc(k+1,t)/mp.factorial(k)
                           for k in range(n+1))
        masses = [mp.mpf(1)] + [upper(t) for t in roots] + [mp.mpf(0)]
        b = mp.fsum(abs(u-v) for u,v in zip(masses,masses[1:]))
        enclosed(result["A"], a)
        enclosed(result["B_integral_abs_W"], b)
        enclosed(result["G"], 8*mp.pi*(a*a-b))
        assert result["sign"] == "unresolved"


def test_cli_exact_stdin():
    cli = Path(__file__).resolve().parents[1]/"scripts"/"certify.py"
    run = subprocess.run([sys.executable, "-B", str(cli), "-"], input='{"coefficients":[["0","2"]]}',
                         capture_output=True, text=True, check=True)
    result = json.loads(run.stdout)
    assert result["sign"] == "exact_zero"
    assert len(result["input_file_sha256"]) == 64
