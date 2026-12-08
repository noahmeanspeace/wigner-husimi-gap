"""Independent quadratures use the position oscillator or the physical x,p plane."""

from fractions import Fraction
from math import comb, factorial

import mpmath
import pytest
import sympy as sp

from src.perturbation import (
    bargmann_polynomial, square_root_defects, squeezed_gap_coefficients,
    vacuum_gap_quadratic, wigner_factor,
)


def context(dps=60):
    ctx = mpmath.mp.clone()
    ctx.dps = dps
    return ctx


def position_husimi_area(ctx, direction, r, theta, steps, order):
    """Integrate squared L1 coherent amplitude, scaled to one for vacuum.

    The coherent-position kernel against the scaled Hermite generating
    function gives exp(A*u+B*u^2). Integrate its modulus on physical x,p
    by a tensor Hermite rule, independent of the moment contraction in src.
    """
    s = ctx.exp(-r)
    nodes, weights = ctx.gauss_quadrature(order, "hermite")
    dx = ctx.sqrt(2 * (1 + s*s))
    dp = dx / s
    b = (1-s*s) / (1+s*s)
    scale = dx * dp * ctx.sqrt(2*s/(1+s*s)) / (4*ctx.pi)
    rotated = [c * ctx.exp(-ctx.j*n*theta/2) * ctx.sqrt(factorial(n)/ctx.mpf(2)**n)
               for n, c in enumerate(direction, 1)]
    norm = sum(abs(c)**2 for c in direction)
    totals = [ctx.zero for _ in steps]
    for i, xi in enumerate(nodes):
        for j, pj in enumerate(nodes):
            a = 2*s*(dx*xi - ctx.j*dp*pj)/(1+s*s)
            coefficients = [ctx.one]
            for n in range(1, len(rotated) + 1):
                previous = 2*b*coefficients[n-2] if n >= 2 else 0
                coefficients.append((a*coefficients[n-1] + previous)/n)
            relative = sum(c*h for c, h in zip(rotated, coefficients[1:]))
            weight = weights[i]*weights[j]
            for k, t in enumerate(steps):
                totals[k] += weight * abs(1+t*relative)
    return [(scale*total)**2 / (1+t*t*norm) for t, total in zip(steps, totals)]


def one_photon_area(ctx, t):
    """Exact angular integration of |1+t*z|, direct radial integration."""
    t = abs(t)
    cusp = 1/(2*t*t)

    def integrand(u):
        a = t*ctx.sqrt(2*u)
        parameter = 1 - ((1-a)/(1+a))**2
        return ctx.exp(-u) * 2*(1+a)*ctx.ellipe(parameter)/ctx.pi

    # The break at t*sqrt(2u)=1 isolates the angular cusp.
    knots = sorted({ctx.zero, ctx.one, ctx.mpf(20), cusp})
    mean = ctx.quad(integrand, [*knots, ctx.inf])
    return mean**2/(1+t*t)


def one_photon_wigner_excess(ctx, t, *, centered):
    """Integrate 2*negative mass in either of two polar coordinate systems, 0<t<1."""
    radius = 1/ctx.sqrt(2)
    distance = radius/t
    if centered:
        def density(s):
            return s*(1-2*s*s)*ctx.exp(-distance**2-s*s)*ctx.besseli(0, 2*distance*s)
        return 4*t*t*ctx.quad(density, [0, radius])/(1+t*t)

    def wedge(s):
        a = 1+t*t*(2*s*s-1)
        b = 2*ctx.sqrt(2)*t*s
        angle = ctx.acos(max(-1, min(1, a/b)))
        return s*ctx.exp(-s*s)*(b*ctx.sin(angle)-a*angle)
    return 4*ctx.quad(wedge, [distance-radius, distance, distance+radius])/(ctx.pi*(1+t*t))


def test_modulus_and_gaussian_moments_symbolically():
    t, a, b = sp.symbols("t a b", real=True)
    u = sp.symbols("u", positive=True)
    n = sp.symbols("n", integer=True, nonnegative=True)
    modulus = sp.sqrt((1+t*a)**2 + t*t*b*b)
    assert sp.simplify(modulus.diff(t, 2).subs(t, 0) - b*b) == 0
    assert sp.simplify(sp.integrate((2*u)**n*sp.exp(-u), (u, 0, sp.oo))
                       - 2**n*sp.factorial(n)) == 0
    assert sp.binomial(sp.Rational(1, 2), 2)**2 == sp.Rational(1, 64)
    c = [1+sp.I, sp.Rational(-1, 3), -2*sp.I]
    constant, linear, quadratic = squeezed_gap_coefficients(c, 0, 1)
    assert constant == linear == 0
    assert sp.simplify(quadratic-vacuum_gap_quadratic(c)) == 0


def test_displaced_parity_against_position_fourier():
    ctx = context()
    x, p = sp.symbols("x p", real=True)
    state = [1, 1+sp.I, 0, sp.I/2]
    z = sp.symbols("z")
    assert bargmann_polynomial(state, z).coeff(z, 3) == sp.I/(2*sp.sqrt(6))
    wr = wigner_factor(state, x, p)
    assert wigner_factor([1], x, p) == 1
    xp, pp = sp.Rational(2, 5), -sp.Rational(3, 7)
    q, k = ctx.mpf(2)/5, -ctx.mpf(3)/7
    fock = [1, 1+ctx.j, 0, ctx.j/2]

    def wave(y):
        poly = sum(c*ctx.hermite(n, y)/ctx.sqrt(2**n*factorial(n))
                   for n, c in enumerate(fock) if c)
        return poly*ctx.exp(-y*y/2)/ctx.root(ctx.pi, 4)

    direct = ctx.quad(lambda y: (ctx.conj(wave(q-y))*wave(q+y)
                                 *ctx.exp(-2*ctx.j*k*y)).real, [0, 1, ctx.inf])*2/ctx.pi
    expected = sp.exp(-xp*xp-pp*pp)*wr.subs({x: xp, p: pp})/sp.pi
    assert abs(direct-ctx.mpf(str(sp.re(expected).evalf(65)))) < ctx.mpf("1e-53")


@pytest.mark.parametrize("rational_r", [sp.S.Zero, sp.Rational(3, 5)])
def test_complex_direction_squeezed_area_against_position_kernel(rational_r):
    ctx = context()
    r = ctx.mpf(str(rational_r.evalf(65)))
    theta = ctx.mpf(4)/5
    eps = ctx.mpf("1e-7")
    v = [ctx.j/4, (1+2*ctx.j)/3, -ctx.one/5, ctx.j/7]
    exact = squeezed_gap_coefficients(
        [sp.I/4, (1+2*sp.I)/3, -sp.S.One/5, sp.I/7], rational_r, sp.Rational(4, 5))
    target = [ctx.mpf(str(x.evalf(62))) for x in exact]
    observed = []
    for order in (12, 18):
        minus, middle, plus = position_husimi_area(ctx, v, r, theta, [-eps, 0, eps], order)
        observed.append((middle-1, (plus-minus)/(2*eps), (plus+minus-2*middle)/(2*eps**2)))
    for index, tolerance in enumerate(("1e-55", "1e-11", "1e-10")):
        assert abs(observed[-1][index] - target[index]) < ctx.mpf(tolerance)
        assert abs(observed[0][index] - observed[1][index]) < ctx.mpf("1e-19")


def test_straight_displacement_tangent_quartic_and_negative_tail():
    ctx = context(70)
    t = ctx.mpf("0.1")
    disk = one_photon_wigner_excess(ctx, t, centered=True)
    wedge = one_photon_wigner_excess(ctx, t, centered=False)
    assert 0 < disk < ctx.mpf("1e-18")
    assert abs(wedge/disk - 1) < ctx.mpf("1e-45")
    coarser = context(55)
    repeat = one_photon_wigner_excess(coarser, coarser.mpf("0.1"), centered=True)
    assert abs(ctx.mpf(str(repeat))/disk - 1) < ctx.mpf("1e-28")
    # At 1e-4 the omitted excess is bounded by 2*t^2*R^2 exp(-(d-R)^2).
    t = ctx.mpf("0.0001")
    limit_error = (one_photon_area(ctx, t)-1)/t**4 - ctx.mpf("0.5")
    assert abs(limit_error) < ctx.mpf("1e-7")
    assert ctx.exp(-(1/t-1)**2/2)/t**2 < ctx.mpf("1e-60")


def test_squeeze_phase_cancels_two_photon_tangent():
    ctx = context(55)
    t = ctx.mpf("1e-6")
    c2 = (1+ctx.j)/3
    eta = ctx.sqrt(2)*c2
    for angle, expected in ((ctx.arg(eta), 0), (ctx.arg(eta)+ctx.pi, 4*abs(c2)**2)):
        (area,) = position_husimi_area(ctx, [0, c2], t*abs(eta), angle, [t], 12)
        assert abs((area-1)/t**2-expected) < ctx.mpf("5e-12")


def test_finite_cutoff_square_root_cauchy_identity():
    # The truncated exponential makes every tested lower-order deficit vanish.
    lam = sp.symbols("lam", positive=True)
    for degree in range(1, 7):
        a = [lam**j/factorial(j) for j in range(1, degree+1)]
        defects = [sp.expand(d) for d in square_root_defects(a)]
        assert defects[:-1] == [0]*degree
        expected = sp.Rational(2**degree-1, factorial(degree+1))
        assert sp.simplify(defects[-1] / lam**(2*(degree+1)) - expected) == 0
    assert all(d >= 0 for d in square_root_defects([1+sp.I, -sp.I/3, 0, 1]))


def test_concavity_along_vacuum_one_photon_mixture():
    ctx = context()
    u = ctx.mpf("0.3")

    def moment(v, k):
        def integrand(y):
            q = 1 + v*(2*y-1)
            return ctx.exp(-y)*ctx.sqrt(q)*((2*y-1)/q)**k
        return ctx.quad(integrand, [0, 1, ctx.inf])
    # W >= 0 along the entire segment 0 < u < 1/2.
    variance = (moment(u, 1)**2 - moment(u, 0)*moment(u, 2))/2
    curvature = ctx.diff(lambda v: moment(v, 0)**2-1, u, 2)
    assert variance < 0
    assert abs(variance-curvature) < ctx.mpf("1e-53")


def test_sharp_power_on_truncated_coherent_paths():
    ctx = context()
    eps = ctx.mpf("0.001")
    for degree in (2, 3):
        direction = [eps**n / ctx.sqrt(factorial(n)) for n in range(1, degree+1)]
        (area,) = position_husimi_area(ctx, direction, 0, 0, [1], 16)
        scaled = (area-1)/eps**(2*(degree+1))
        leading = ctx.mpf(2**degree-1)/factorial(degree+1)
        assert abs(scaled-leading) < ctx.mpf("3e-6")


def test_equal_vacuum_probability_decomposition():
    ctx = context()
    # Construct sqrt(rho) directly, with complex coherences and full rank.
    a = ctx.matrix([[4, ctx.j/3, 0], [-ctx.j/3, 1, 0], [0, 0, ctx.one/2]])
    rho = a*a
    trace = sum(rho[i, i] for i in range(3)).real
    a /= ctx.sqrt(trace)
    rho /= trace
    f = rho[0, 0].real
    _, vectors = ctx.eighe(a*(ctx.diag([1, 0, 0])-f*ctx.eye(3))*a)
    omega = ctx.exp(2*ctx.pi*ctx.j/3)
    ensemble = ctx.zeros(3)
    for k in range(3):
        u = a*vectors*ctx.matrix([omega**(k*j)/ctx.sqrt(3) for j in range(3)])
        ensemble += u*u.H
        assert abs(abs(u[0])**2/ctx.norm(u)**2-f) < ctx.mpf("1e-55")
    assert ctx.norm(ensemble-rho) < ctx.mpf("1e-55")


def test_qubit_audit_exact_taylor_coefficients_and_tail():
    # Direct ordinary power series with closed binomial coefficients; uses
    # neither the proof author's recurrence nor any of the author's code.
    q = Fraction
    a = [q((2*j+1)*comb(2*j, j), 4**j*factorial(j)) for j in range(29)]
    lower = []
    for n in range(29):
        positive = q(157, 100)*sum(a[k]*a[n-k] for k in range(n+1))
        negative = (1+n)*q(2**n, factorial(n)) + q(7, 6)**n/(2*factorial(n))
        lower.append((positive-negative)*q(factorial(n), 2**n))
    assert lower[0] == q(7, 100)
    assert lower.index(min(lower)) == 28
    assert min(lower) > q(3, 1000)
    tail = q(61*8**29, 2*factorial(29)) / (1-q(84, 305))
    assert tail < q(1, 1000) < lower[0]
    assert sum(q(10, 3)**j/factorial(j) for j in range(6)) == q(17959, 729) > 20
    assert 16*(q(1,5)-q(1,5)**3/3)-4*q(1,239) > q(314,100)


@pytest.mark.parametrize("lam", [0, 4, 9])
def test_qubit_audit_rice_projection_from_shifted_radial_integral(lam):
    ctx = context(55)
    k = ctx.sqrt(2*lam)

    def radial(r, j=0):
        return ctx.exp(-(r*r+k*k)/2)*ctx.besseli(j, k*r)

    intervals = sorted({ctx.zero, ctx.one, k, ctx.inf})
    def integrate(function):
        return ctx.quad(function, intervals)

    mean = integrate(lambda r: r*r*radial(r))
    inverse = integrate(lambda r: radial(r))
    overlap = integrate(lambda r: r*r*((r*r+k*k-2)*radial(r)-2*k*r*radial(r,1))/2)
    delta = ctx.quad(lambda r: (1-r*r)*r*radial(r), [0, 1])
    assert abs(overlap-inverse/2) < ctx.mpf("1e-49")
    assert abs(integrate(lambda r: r**3*radial(r))-(k*k+2)) < ctx.mpf("1e-49")
    deficit = mean**2-1-k*k
    assert deficit >= overlap**2 >= 1/(4*(k*k+2))
    assert deficit-2*delta > 0
    assert 2*delta <= ctx.exp(-5*ctx.mpf(lam)/6)/2
    if lam >= 4:
        assert deficit-2*delta >= 1/(4*(k*k+2))-ctx.exp(-5*ctx.mpf(lam)/6)/2 > 0
