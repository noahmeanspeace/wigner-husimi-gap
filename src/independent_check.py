"""Full-plane certificates and a separate polar integral for finite Fock vectors."""

from decimal import Decimal, MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from math import factorial, isqrt
import re

import mpmath
from mpmath.ctx_iv import MPIntervalContext
from mpmath.libmp import to_rational
import sympy as sp


def _read_state(payload):
    pairs = payload["coefficients"]
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("coefficients must be a nonempty list")
    state = {}
    for n, pair in enumerate(pairs):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("each Fock coefficient needs two decimal strings")
        values = []
        for s in pair:
            if not isinstance(s, str) or not re.fullmatch(
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", s
            ):
                raise ValueError("use finite decimal strings for real and imaginary parts")
            values.append(Fraction(Decimal(s)))
        if any(values):
            state[n] = tuple(values)
    if not state:
        raise ValueError("the zero vector has no normalization")
    return state


def _number(ctx, q):
    return ctx.mpf(int(q.numerator)) / int(q.denominator)


def ray_key(payload):
    """Exact phase/scale-invariant key; divide each coefficient by the first nonzero one."""
    state = _read_state(payload)
    x, y = next(iter(state.values()))
    norm = x*x+y*y
    return tuple((n, (a*x+b*y)/norm, (b*x-a*y)/norm) for n, (a, b) in state.items())


def _endpoint(x, upper, digits):
    num, den = to_rational(x._mpi_[int(upper)])
    with localcontext() as ctx:
        ctx.prec = digits
        ctx.Emax, ctx.Emin = MAX_EMAX, MIN_EMIN
        ctx.rounding = ROUND_CEILING if upper else ROUND_FLOOR
        return str(Decimal(num) / Decimal(den))


def _bounds(low, high, digits):
    return [_endpoint(low, False, digits), _endpoint(high, True, digits)]


def _extremum(iv, bounds, select):
    """Propagate both ends of a maximum/minimum of scalar bound expressions."""
    return iv.mpf([select(b.a for b in bounds), select(b.b for b in bounds)])


def _moment_squared(iv, n):
    # Integral of the nth Bargmann monomial against the radial Gaussian, squared.
    if n % 2 == 0:
        gamma_factor = Fraction(factorial(n // 2))
        pi_factor = iv.mpf(1)
    else:
        k = (n + 1) // 2
        gamma_factor = Fraction(factorial(2 * k), 4**k * factorial(k))
        pi_factor = iv.pi
    return _number(iv, Fraction(2**n, factorial(n)) * gamma_factor**2) * pi_factor


def _positive_roots(poly, digits):
    """Rational isolating intervals; multiplicities do not duplicate breakpoints."""
    return [
        (Fraction(left), Fraction(right))
        for (left, right), _ in poly.intervals(eps=sp.Rational(1, 10**digits), inf=0)
        if right > 0
    ]


def _fock_l1(iv, n, digits):
    t = sp.Symbol("t")
    poly = sp.Poly((-1)**n * sp.laguerre(n, 2*t), t)
    # exp(-t) * sum_j P^(j)(t) is the signed integral from t to infinity.
    primitive = poly
    derivative = poly
    for _ in range(n):
        derivative = derivative.diff()
        primitive += derivative
    coeffs = [_number(iv, Fraction(c)) for c in primitive.all_coeffs()]
    previous = iv.mpf(1)
    total = iv.mpf(0)
    for left, right in _positive_roots(poly, digits + 6):
        root = iv.mpf([_number(iv, left).a, _number(iv, right).b])
        value = iv.mpf(0)
        for c in coeffs:
            value = value * root + c
        current = iv.exp(-root) * value
        total += abs(previous - current)
        previous = current
    return total + abs(previous)


def _negative_exp(iv, x, digits):
    # Avoid constructing gigantic endpoint denominators for exponentially tiny tails.
    cap = 4 * (digits + 16)
    if x.a > cap:
        return iv.mpf([0, iv.exp(-iv.mpf(cap)).b])
    return iv.exp(-x)


def _vacuum_one(iv, p, digits):
    a = iv.sqrt(_number(iv, p[0]))
    ratio2 = p[0] / p[1]
    d = iv.sqrt(_number(iv, ratio2))
    photon = _number(iv, p[1])
    near = _extremum(iv, [iv.mpf(0), d - 1], max)
    l_low = 1 + photon / 2 * _negative_exp(iv, (d+1)**2 / 2, digits)
    l_high = 1 + photon / 2 * _negative_exp(iv, near**2 / 2, digits)
    if ratio2 < 2:
        return [], [], [l_low], [l_high]

    # h(x)=sum binom(1/2,k)^2 x^(2k) up to the crossing u=U.
    # Integrate finite moments as k!/U^k - exp(-U)*k!*sum_j U^(j-k)/j!.
    inv_u = _number(iv, 2 / ratio2)
    tail = _negative_exp(iv, _number(iv, ratio2 / 2), digits)
    lower = upper = iv.mpf(1)
    total_coeff = Fraction(1)
    binomial = Fraction(1)
    moment = correction = iv.mpf(1)
    order = 6
    for k in range(1, order + 1):
        binomial *= (Fraction(3, 2) - k) / k
        coeff = binomial**2
        total_coeff += coeff
        moment *= k * inv_u
        correction = 1 + k * inv_u * correction
        lower += _number(iv, coeff) * (moment - tail * correction)
        upper += _number(iv, coeff) * moment
    remainder = 4 / iv.pi - _number(iv, total_coeff)
    upper += remainder * moment * (order+1) * inv_u + tail * (1 + inv_u / 2)
    return [a * lower], [a * upper], [l_low], [l_high]


def certify(payload, digits=60):
    """Certified decimal endpoints for the normalized ray of exact decimal inputs."""
    if not isinstance(digits, int) or digits < 16:
        raise ValueError("certificates need at least 16 decimal digits")
    state = _read_state(payload)
    squares = {n: a*a + b*b for n, (a, b) in state.items()}
    norm2 = sum(squares.values())
    p = {n: q / norm2 for n, q in squares.items()}
    iv = MPIntervalContext()
    iv.dps = digits + 16
    one = iv.mpf(1)
    weights = [iv.sqrt(_number(iv, q) * _moment_squared(iv, n)) for n, q in p.items()]
    h_lo, h_hi = list(weights), [sum(weights)]
    degree = max(state)
    # Universal weighted Moyal bound, plus the parity derivative triangle bound.
    l_lo, l_hi = [one], [iv.sqrt(4*degree + 2)]
    parity_mass = sum(q * 3**n for n, q in p.items())
    l_hi.append(_number(iv, parity_mass))
    method = ["Bargmann Fourier coefficients", "parity derivative and weighted Moyal bounds"]
    if len(p) == 2:
        # Minkowski in the radial variable followed by the positive angular series.
        big = _extremum(iv, weights, max)
        small = _extremum(iv, weights, min)
        x2 = (small / big)**2
        h_lo.append(big * (1 + x2 / 4 + x2**2 / 64))
        method.append("two-support angular mean")
    if set(p) == {0, 1}:
        a, b, c, d = _vacuum_one(iv, p, digits)
        h_lo.extend(a)
        h_hi.extend(b)
        l_lo.extend(c)
        l_hi.extend(d)
        method.append("one-photon negative disk and split Bargmann moments")
    if len(p) == 1 and degree <= 16:
        fock = _fock_l1(iv, degree, digits)
        l_lo.append(fock)
        l_hi.append(fock)
        method.append("isolated Laguerre roots")
    h0, h1 = _extremum(iv, h_lo, max), _extremum(iv, h_hi, min)
    l0, l1 = _extremum(iv, l_lo, max), _extremum(iv, l_hi, min)
    low = 8 * iv.pi * (h0*h0 - l1)
    high = 8 * iv.pi * (h1*h1 - l0)
    if set(p) == {0, 1} and 100*p[1] <= p[0]:
        # Uniform quartic bounds retain the sign even below working precision
        # in H^2-1. See the inequalities in docs/independent.md.
        s = p[1] / p[0]
        scale = iv.pi * _number(iv, s*s/(1+s))
        lower_family, upper_family = scale/4, 16*scale
        if lower_family.a > low.a:
            low = lower_family
        if upper_family.b < high.b:
            high = upper_family
        method.append("uniform quartic bounds at |c1/c0| <= 0.1")
    endpoints = _bounds(low, high, digits)
    # Each interval follows one scalar analytic bound all the way from input.
    # Its width includes root isolation, elementary-function enclosures and serialization.
    g0, g1 = map(lambda s: _number(iv, Fraction(s)), endpoints)
    endpoint_allowance = max((low.b-g0.a).b, (g1.b-high.a).b)
    return {
        "G_low": endpoints[0], "G_high": endpoints[1],
        "H": _bounds(h0, h1, digits), "W_L1": _bounds(l0, l1, digits),
        "method": method,
        "budget": {
            "state_and_normalization": {
                "raw_norm_squared_exact": str(norm2), "raw_norm_squared_minus_one_exact": str(norm2-1),
                "normalized_norm_squared": "1",
                "finite_state_truncation": "0", "normalization_model_error": "0",
                "scope": "normalized finite ray of the supplied exact decimal coefficients",
            },
            "phase_space_tail": {"omitted_sqrt_Q": "0", "omitted_abs_W": "0", "domain": "entire plane"},
            "quadrature_and_rounding": {
                "quadrature_error": "0", "interval_working_digits": iv.dps,
                "propagated_G_endpoint_error_upper": _endpoint(endpoint_allowance, True, digits),
                "total_G_width_upper_including_analytic_slack": _endpoint(g1-g0, True, digits),
            },
            "independent_check": {
                "input": "coefficients only", "G_interval": endpoints,
                "strict_negative_upper": Decimal(endpoints[1]) < 0,
            },
        },
    }


def _radial_integral(ctx, integrand, crossings):
    points = sorted({ctx.mpf(0), ctx.mpf(1), ctx.mpf(8), ctx.mpf(32), *crossings})
    return ctx.quad(lambda t: ctx.exp(-t) * integrand(t), [*points, ctx.inf])


def _sparse_integrals(ctx, state):
    """Elliptic angular mean for Q; elementary angular sign integral for W."""
    t = sp.Symbol("t")
    norm = sum(a*a + b*b for a, b in state.values())
    p = {n: (a*a + b*b)/norm for n, (a, b) in state.items()}
    diag = sp.Poly(sum(q*(-1)**n * sp.laguerre(n, 2*t) for n, q in p.items()), t)
    off2 = sp.Poly(0, t)
    crossings = []
    magnitudes = {n: ctx.sqrt(_number(ctx, q / factorial(n))) for n, q in p.items()}
    if len(p) == 2:
        m, n = p.keys()
        k = n - m
        balance = p[m] * factorial(n) / (p[n] * factorial(m))
        crossings = [ctx.root(_number(ctx, balance), k) / 2]
        off2 = sp.Poly(4*p[m]*p[n]*Fraction(factorial(m), factorial(n))
                       * (2*t)**k * sp.assoc_laguerre(m, k, 2*t)**2, t)

    def q_mean(u):
        amplitudes = [weight * ctx.sqrt(2*u)**n for n, weight in magnitudes.items()]
        if len(amplitudes) == 1:
            return amplitudes[0]
        a, b = amplitudes
        if a+b == 0:
            return ctx.zero
        # Use the complementary parameter directly near the angular zero.
        complement = ((a-b)/(a+b))**2
        return 4 * (a+b) * ctx.elliprg(0, complement, 1) / ctx.pi

    a_poly = [_number(ctx, Fraction(c)) for c in diag.all_coeffs()]
    b2_poly = [_number(ctx, Fraction(c)) for c in off2.all_coeffs()]

    def w_mean(u):
        a = abs(ctx.polyval(a_poly, u))
        if len(p) == 1:
            return a
        b = ctx.sqrt(max(ctx.zero, ctx.polyval(b2_poly, u)))
        if a >= b:
            return a
        return 2 / ctx.pi * (ctx.sqrt((b-a)*(b+a)) + a * ctx.asin(a/b))

    # Split at all angular sign transitions. Work on the polynomial with rational
    # coefficients even when the state has irrational normalized amplitudes.
    switch = diag if len(p) == 1 else diag**2 - off2
    w_crossings = [_number(ctx, (lo+hi)/2) for lo, hi in _positive_roots(switch, ctx.dps+4)]
    return _radial_integral(ctx, q_mean, crossings), _radial_integral(ctx, w_mean, w_crossings)


def _integer_angle_table(powers, degree, count, scale):
    # Full harmonic range gives identical dot-product ordering for sparse/dense sums.
    return [(tuple(int(powers[k][j].real*scale) if k in powers else 0 for k in range(degree+1)),
             tuple(int(powers[k][j].imag*scale) if k in powers else 0 for k in range(degree+1)))
            for j in range(count)]


def _integer_means(ctx, amplitudes, harmonics, angles, scale, degree):
    def components(modes):
        vals = [modes.get(k, 0) for k in range(degree+1)]
        return [int(v.real*scale) for v in vals], [int(v.imag*scale) for v in vals]
    ar, ai = components(amplitudes)
    wr, wi = components(harmonics)
    q_sum = w_sum = 0
    for cos, sin in angles:
        re = sum(a*x-b*y for a,b,x,y in zip(ar,ai,cos,sin))
        im = sum(b*x+a*y for a,b,x,y in zip(ar,ai,cos,sin))
        w = sum(a*x-b*y for a,b,x,y in zip(wr,wi,cos,sin))
        q_sum += isqrt(re*re+im*im)
        w_sum += abs(w)
    denom = len(angles)*scale**2
    return ctx.mpf(q_sum)/denom, ctx.mpf(w_sum)/denom


def _sampled_integrals(ctx, state, order, nangles, *, integer_angles=False):
    """Independent displaced-parity matrix elements on a polar quadrature grid."""
    norm = ctx.sqrt(_number(ctx, sum(a*a+b*b for a, b in state.values())))
    c = {n: ctx.mpc(_number(ctx, a), _number(ctx, b))/norm for n, (a, b) in state.items()}
    fac = {n: ctx.sqrt(factorial(n)) for n in c}
    phases = [ctx.expj(2*ctx.pi*j/nangles) for j in range(nangles)]
    powers = {k: [v**k for v in phases] for k in {n-m for n in c for m in c if m <= n} | set(c)}
    scale = 1 << (ctx.prec + 32)
    angles = _integer_angle_table(powers, max(c), nangles, scale) if integer_angles else None
    nodes, weights = ctx.gauss_quadrature(order, "laguerre")
    h = l1 = ctx.zero
    for u, weight in zip(nodes, weights):
        r = ctx.sqrt(2*u)
        amplitudes = {n: v*r**n/fac[n] for n, v in c.items()}
        harmonics = {}
        for m, cm in c.items():
            for n, cn in c.items():
                if n < m:
                    continue
                k = n-m
                entry = ((-1)**m * fac[m]/fac[n] * r**k * ctx.laguerre(m, k, 2*u)
                         * cm.conjugate()*cn)
                harmonics[k] = harmonics.get(k, 0) + (2 if k else 1)*entry
        if integer_angles:
            q_mean, w_mean = _integer_means(ctx, amplitudes, harmonics, angles, scale, max(c))
            h += weight*q_mean
            l1 += weight*w_mean
            continue
        for j in range(nangles):
            h += weight * abs(sum(v*powers[n][j] for n, v in amplitudes.items())) / nangles
            l1 += weight * abs(sum((v*powers[k][j]).real for k, v in harmonics.items())) / nangles
    return h, l1


def direct_grid(payload, radial_order, angle_count, dps=76):
    """One high-order numerical polar pass, independent of all certificate endpoints."""
    if dps < 50 or radial_order < 4 or angle_count < 4:
        raise ValueError("use >=50 digits and >=4 nodes on each axis")
    ctx = mpmath.mp.clone()
    ctx.dps = dps
    h, l1 = _sampled_integrals(ctx, _read_state(payload), radial_order, angle_count, integer_angles=True)
    return {"H": ctx.nstr(h, dps), "W_L1": ctx.nstr(l1, dps), "G": ctx.nstr(8*ctx.pi*(h*h-l1), dps),
            "working_digits": dps, "radial_order": radial_order, "angle_count": angle_count}


def direct_integral(payload, dps=60, order=20):
    """Two full-plane numerical integrations; arithmetic precision and mesh error differ."""
    if not isinstance(dps, int) or dps < 50 or not isinstance(order, int) or order < 4:
        raise ValueError("use at least 50 decimal digits and radial order >= 4")
    state = _read_state(payload)
    sparse = len(state) <= 2 and max(state) <= 24
    runs = []
    values = []
    for level in range(2):
        ctx = mpmath.mp.clone()
        ctx.dps = dps + 16*level
        radial_order = order * (1+level)
        nangles = max(2*order, 2*max(state)+3) * (1+level)
        if sparse:
            h, l1 = _sparse_integrals(ctx, state)
        else:
            h, l1 = _sampled_integrals(ctx, state, radial_order, nangles)
        g = 8*ctx.pi*(h*h-l1)
        numeric = [h, l1, g]
        values.append(numeric)
        row = {key: ctx.nstr(x, ctx.dps) for key, x in zip(("H", "W_L1", "G"), numeric)}
        row["working_digits"] = ctx.dps
        if not sparse:
            row["radial_order"] = radial_order
            row["angle_count"] = nangles
        runs.append(row)
    changes = [abs(b - ctx.mpf(a)) for a, b in zip(*values)]
    return {
        "method": ("split radial integral with exact angular means" if sparse
                   else "Gauss-Laguerre radial and periodic angular cubature"),
        "runs": runs,
        "absolute_changes": {k: ctx.nstr(v, 10) for k, v in zip(("H", "W_L1", "G"), changes)},
        "all_absolute_changes_below_1e-50": all(v < ctx.mpf("1e-50") for v in changes),
        "rigorous": False,
    }
