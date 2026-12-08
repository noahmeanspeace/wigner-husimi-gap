"""Outward enclosures for G of an exactly specified finite Fock ray.

See docs/certification.md for the cell-moment and zero-free-disk proofs.
All interval contexts are private to a call. No binary float is used in a bound.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from math import comb, factorial, isqrt
import re

import mpmath
from mpmath.ctx_iv import MPIntervalContext


def _rational(iv, x):
    return iv.mpf(x.numerator) / x.denominator


def _fraction_text(value):
    numerator = str(Decimal(value.numerator))
    return numerator if value.denominator == 1 else numerator + "/" + str(Decimal(value.denominator))


def _state(payload):
    rows = payload.get("coefficients") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("coefficients must be a nonempty list of decimal pairs")
    values = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2 or not all(
            isinstance(x, str) and re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", x)
            for x in row
        ):
            raise ValueError("each coefficient requires two finite decimal strings")
        values.append(tuple(Fraction(Decimal(x)) for x in row))
    while values and values[-1] == (0, 0):
        values.pop()
    if not values:
        raise ValueError("the all-zero vector has no normalized ray")
    return values, sum(a*a + b*b for a, b in values)


def _decimal(endpoint, digits, rounding):
    # Convert the exact dyadic endpoint. Decimal division performs the sole rounding.
    sign, mantissa, exponent, _ = endpoint._mpi_[0]
    mantissa = -mantissa if sign else mantissa
    ctx = Context(prec=digits, rounding=rounding, Emin=-999999999, Emax=999999999)
    return str(ctx.divide(Decimal(mantissa << max(0, exponent)),
                          Decimal(1 << max(0, -exponent))))


def _bounds(x, digits):
    return [_decimal(x.a, digits, ROUND_FLOOR), _decimal(x.b, digits, ROUND_CEILING)]


def _polys(iv, values, norm):
    den = iv.sqrt(_rational(iv, norm))
    b = {n: iv.mpc(_rational(iv, a), _rational(iv, t)) / (den * iv.sqrt(factorial(n)))
         for n, (a, t) in enumerate(values) if a or t}
    p = {(n, 0): value for n, value in b.items()}
    w = {}
    for m, bm in b.items():
        for n, bn in b.items():
            if n > m:
                continue
            product = bm * iv.mpc(bn.real, -bn.imag)
            for ell in range(n + 1):
                j, k = m - ell, n - ell
                weight = (-1)**ell * comb(m, ell) * comb(n, ell) * factorial(ell) * 2**(j+k)
                w[j, k] = w.get((j, k), 0) + product * weight
    for (j, k), value in list(w.items()):
        if j == k:
            w[j, k] = iv.mpc(value.real, 0)
        else:
            w[k, j] = iv.mpc(value.real, -value.imag)
    return p, w


def _tail(iv, poly, radius, a, multiplier):
    # Bounds T[k] = integral_R^infinity r^(k+1) exp(-a*r^2) dr.
    top = max(j+k for j, k in poly)
    base = iv.exp(-a * radius**2) / (2*a)
    moments = [base, base * (radius + 1/(2*a*radius))]
    for k in range(2, top+1):
        moments.append(base * radius**k + k * moments[k-2] / (2*a))
    return (multiplier * sum(abs(v) * moments[j+k] for (j, k), v in poly.items())).b


def _near(iv, p, w, n, bits):
    if (0, 0) not in p:
        return None
    c = abs(p[0, 0])
    relative = {j: v / p[0, 0] for (j, _), v in p.items() if j}
    # A cap controls cost for extremely small amplitudes. Every accepted radius
    # independently satisfies both strict polynomial inequalities.
    def disk(radius):
        osc = sum((abs(v) * (2*radius)**j for j, v in relative.items()), iv.zero)
        margin = w[0, 0].real - sum(abs(v) * radius**(j+k)
                                    for (j, k), v in w.items() if j+k)
        return osc, margin
    lo, hi = 0, 2*isqrt(bits) + 17
    while hi-lo > 1:
        mid = (lo+hi)//2
        osc, margin = disk(mid)
        if osc < 1 and margin > 0:
            lo = mid
        else:
            hi = mid
    if lo < 4:
        return None
    r = lo
    osc, margin = disk(r)
    contour, contour_osc = 2*r, osc
    for _ in range(bits.bit_length()+8):
        nxt = sum((abs(v)*(2*contour)**j for j, v in relative.items()), iv.zero)
        if not nxt < 1:
            break
        contour, contour_osc = 2*contour, nxt
    order = min(32, max(8, n+3))
    series = [iv.mpc(1)]
    for k in range(1, order+1):
        cross = sum((series[i] * series[k-i] for i in range(1, k)), iv.mpc(0))
        series.append((relative.get(k, 0) - cross) / 2)
    x = iv.mpf(r*r) / 2
    exp_tail = iv.exp(-x)
    partial, term, exp_sum = iv.one, iv.one, iv.one
    for k in range(1, order+1):
        term = term * x / k
        exp_sum += term
        moment = 2**k * factorial(k) * (1 - exp_tail * exp_sum)
        partial += abs(series[k])**2 * moment
    # The constant's radial integral already includes the exterior disk.
    lower = c * partial
    # On the contour |sqrt(1+D)-1| <= |D| by the principal square root.
    residual = c * contour_osc**2 * 4 * 2**(order+1) * factorial(order+1) / (3*contour**(2*order+2))
    qtail = _tail(iv, p, r, iv.mpf(1)/2, 1)
    upper = lower + residual + qtail - c*exp_tail
    # Global concavity of sqrt applied after angular Parseval.
    jensen = c * (1 + sum(abs(v)**2 * 2**j * factorial(j) for j, v in relative.items())/2)
    a = iv.mpf([lower.a, min(upper.b, jensen.b)])
    wtail = _tail(iv, w, r, iv.mpf(2), 4)
    b = iv.mpf([1, (1 + 2*wtail).b])
    return a, b, {
        "radius_alpha": r, "sqrt_series_order": order,
        "cauchy_contour_radius": contour, "relative_oscillation_on_contour": contour_osc.b,
        "w_polynomial_core_lower": margin.a, "relative_oscillation_at_2R": osc.b,
        "A_series_remainder_upper": residual.b, "A_spatial_tail_upper": qtail,
        "B_spatial_tail_upper": wtail, "B_negative_mass_correction_upper": (2*wtail).b,
        "A_lower_evaluation_width": lower.delta.b,
        "A_upper_evaluation_width": max(upper.delta.b, jensen.delta.b),
        "B_upper_evaluation_width": (1 + 2*wtail).delta.b,
        "A_global_jensen_upper": jensen.b, "discretization": 0,
    }


def _quantize(iv, x, scale):
    # Select a nearby integer by truncation. The error uses both directed endpoints.
    scaled = x * scale
    center = int(scaled.a)
    return center, abs(scaled - center).b


def _fixed_poly(iv, poly, r, scale, hermitian):
    result, error = {}, iv.zero
    for (j, k), v in poly.items():
        if hermitian and j < k:
            continue
        u = v * r**(j+k)
        real, er = _quantize(iv, u.real, scale)
        imag, ei = _quantize(iv, u.imag, scale)
        if real or imag:
            result[j, k] = real, imag
            if hermitian and j > k:
                result[k, j] = real, -imag
        error += (2 if hermitian and j > k else 1) * (er + ei)
    return result, (error / scale).b


def _squared(poly):
    """Exact integer coefficients of |poly|^2. Store only one Hermitian triangle."""
    out = {}
    for (j, k), (a, b) in poly.items():
        for (l, m), (c, d) in poly.items():
            x, y = j+m, k+l
            if x < y:
                continue
            re0, im0 = out.get((x, y), (0, 0))
            out[x, y] = re0 + a*c + b*d, im0 + b*c - a*d
    return out


def _square_hermitian(poly):
    """Square a dense real-valued polynomial using exact integer row products."""
    degree = max((max(j, k) for j, k in poly), default=0)
    if len(poly) < max(96, (degree+1)**2//5):
        return _squared(poly)
    # Encoding one variable in a power-of-two base is injective on the result:
    # each real/imaginary result coefficient is smaller than half that base.
    norm = sum(abs(a)+abs(b) for a, b in poly.values())
    width = (2*norm.bit_length()+9)//8
    shift = 8*width
    base = 1 << shift
    rows = [[0, 0] for _ in range(degree+1)]
    for (j, k), (u, v) in poly.items():
        rows[j][0] += u << (shift*k)
        rows[j][1] += v << (shift*k)
    products = [[0, 0] for _ in range(2*degree+1)]
    for j, (a, b) in enumerate(rows):
        for k in range(j+1):
            c, d = rows[k]
            factor = 1 if j == k else 2
            ac, bd = a*c, b*d
            products[j+k][0] += factor*(ac-bd)
            products[j+k][1] += factor*((a+b)*(c+d)-ac-bd)
    out = {}
    for j, pair in enumerate(products):
        parts = []
        for value in pair:
            raw = value.to_bytes((2*degree+2)*width, "little", signed=True)
            carry, digits = 0, []
            for k in range(j+1):
                digit = int.from_bytes(raw[k*width:(k+1)*width], "little") + carry
                carry = int(digit >= base//2)
                digits.append(digit - carry*base)
            parts.append(digits)
        for k, coeff in enumerate(zip(*parts)):
            if coeff != (0, 0):
                out[j, k] = coeff
    return out


def _harmonics(poly, real):
    groups = {}
    for (j, k), (u, v) in poly.items():
        if real and j < k:
            continue
        if real and j > k:
            u, v = 2*u, 2*v
        groups.setdefault(j-k, []).append((j+k, u, v))
    return groups


def _primitive(iv, u, x, degree, eps):
    """Integral from 0 to u of t^(d+1) exp(-x*t^2), for every d <= degree."""
    if u == 0:
        return [iv.zero] * (degree+1)
    y = x*u*u
    gaussian = iv.exp(-y)
    out = [iv.zero] * (degree+1)
    for d in range(degree, max(-1, degree-2), -1):
        term, total = iv.one, iv.one
        i = 0
        while True:
            i += 1
            ratio = 2*y / (d+2+2*i)
            term *= ratio
            total += term
            if ratio < iv.mpf(1)/2 and term < eps:
                break
        out[d] = u**(d+2) * gaussian * (total + iv.mpf([0, term.b])) / (d+2)
    for d in range(degree-2, -1, -1):
        out[d] = (u**(d+2)*gaussian + 2*x*out[d+2]) / (d+2)
    return out


def _angular(iv, harmonics, count, scale):
    roots = {}
    tables, error = {}, iv.zero
    for h in harmonics:
        if h == 0:
            tables[h] = [(scale, 0)]*count
            continue
        if h % count == 0:
            tables[h] = [(0, 0)]*count
            continue
        angle = iv.pi*h/count
        sinc = iv.sin(angle)/angle
        row = []
        for j in range(count):
            k = h*(2*j+1) % (2*count)
            if k not in roots:
                theta = iv.pi*k/count
                roots[k] = iv.cos(theta), iv.sin(theta)
            co, si = roots[k]
            u, e1 = _quantize(iv, co*sinc, scale)
            v, e2 = _quantize(iv, si*sinc, scale)
            row.append((u, v))
            error = max(error, e1, e2)
        tables[h] = row
    return tables, error


@dataclass
class _Moment:
    terms: dict
    real: bool
    denominator: int
    coeff_norm: int

    @classmethod
    def build(cls, poly, real, den):
        terms = _harmonics(poly, real)
        size = sum(abs(u)+abs(v) for row in terms.values() for _, u, v in row)
        return cls(terms, real, den, size)

    def sample(self, radial, angular, sectors, scale, kernel_error):
        # The projected average is returned in units of 1/scale.
        re, im = [0]*sectors, [0]*sectors
        for h, row in self.terms.items():
            a = sum(radial[d]*u for d, u, _ in row)
            b = sum(radial[d]*v for d, _, v in row)
            for j, (co, si) in enumerate(angular[h]):
                re[j] += a*co - b*si
                if not self.real:
                    im[j] += a*si + b*co
        divisor = self.denominator * scale
        re = [v//divisor for v in re]
        if not self.real:
            im = [v//divisor for v in im]
        # Both quantized kernel factors have absolute value <= 1 (radial is clipped).
        err = 1 + (self.coeff_norm * kernel_error + self.denominator-1)//self.denominator
        return re, im, err


def _radial_grid(iv, x, degree, rings, scale):
    prev = [iv.zero] * (degree+1)
    eps = iv.one / 2**iv.prec
    rows = []
    for i in range(1, rings+1):
        u = iv.mpf(i)/rings
        prev_u = iv.mpf(i-1)/rings
        weight = (iv.exp(-x*prev_u**2) - iv.exp(-x*u**2)) / (2*x)
        current = _primitive(iv, u, x, degree, eps)
        radial, radial_err = [scale], iv.zero
        for d in range(1, degree+1):
            val = (current[d]-prev[d])/weight
            lo, hi = max(iv.zero, val.a), min(iv.one, val.b)
            k, err = _quantize(iv, iv.mpf([lo, hi]), scale)
            radial.append(k)
            radial_err = max(radial_err, err)
        rows.append((radial, int(radial_err.b)+1, weight._mpi_))
        prev = current
    return rows


def _disk(iv, poly, r, rings, requested_sectors, scale, a, multiplier, cache):
    real = multiplier == 4
    fixed, poly_error = _fixed_poly(iv, poly, r, scale, real)
    # Exact rotational phase cancels from the modulus for a single harmonic.
    harmonics = {j-k for j, k in fixed}
    if len(harmonics) == 1 and not real:
        # Replace z^j zbar^k by |z|^(j+k). An independent angular index of zero
        # retains the radial degree, including odd powers.
        collapsed = {0: [(j+k, u, v) for (j, k), (u,v) in fixed.items()]}
        first = _Moment(collapsed, False, scale, sum(abs(u)+abs(v) for u,v in fixed.values()))
    else:
        first = _Moment.build(fixed, real, scale)
    square = _square_hermitian(fixed) if real else _squared(fixed)
    second = _Moment.build(square, True, scale**2)
    hs = set(first.terms) | set(second.terms)
    sectors = requested_sectors if any(hs) else 1
    key = ("angular", tuple(sorted(hs)), sectors, scale, iv.prec)
    if key not in cache:
        table, err = _angular(iv, hs, sectors, scale)
        cache[key] = table, int(err.b)+1
    angular, angle_err = cache[key]
    degree = max((d for moment in (first, second) for row in moment.terms.values()
                  for d, _, _ in row), default=0)
    x = a*r*r
    key = ("radial", r, multiplier, rings, degree, scale, iv.prec)
    if key not in cache:
        cache[key] = _radial_grid(iv, x, degree, rings, scale)
    nom_lo, nom_hi, err_lo, err_hi = [iv.zero]*4
    for radial, radial_err, endpoints in cache[key]:
        weight = iv.make_mpf(endpoints)
        kernel_error = angle_err+radial_err
        re, im, e1 = first.sample(radial, angular, sectors, scale, kernel_error)
        squares, _, e2 = second.sample(radial, angular, sectors, scale, kernel_error)
        low = sum(isqrt(v*v+w*w) for v,w in zip(re, im))
        high = sum(isqrt(max(0, v)*scale) + 1 for v in squares)
        hi_safe = sum(isqrt(max(0, v+e2)*scale) + 1 for v in squares)
        mass = multiplier*r*r*weight / (scale*sectors)
        nom_lo += mass*low
        nom_hi += mass*high
        err_lo += mass*sectors*(e1 if real else 2*e1)
        err_hi += mass*(hi_safe-high)
    total_mass = multiplier*(1-iv.exp(-x))/(2*a)
    conversion = poly_error*total_mass
    lo, hi = nom_lo - err_lo - conversion, nom_hi + err_hi + conversion
    tail = _tail(iv, poly, r, a, multiplier)
    return iv.mpf([max(iv.zero, lo.a), (hi+tail).b]), {
        "angular_sectors": sectors, "nominal_cell_lower_sum": nom_lo,
        "nominal_cell_upper_sum": nom_hi,
        "nominal_cell_bracket_width_upper": max(iv.zero, (nom_hi-nom_lo).b),
        "polynomial_rounding_integrated_upper": conversion.b,
        "moment_rounding_lower_allowance": err_lo.b,
        "moment_rounding_upper_allowance": err_hi.b,
        "accumulation_and_endpoint_width_upper": max(lo.delta.b, (hi+tail).delta.b),
        "spatial_tail_upper": tail,
    }


def certify(payload, *, radius=None, rings=48, sectors=64, dps=55, method="auto",
            _geometry_cache=None):
    """Certify the normalized ray defined by JSON decimal strings; return JSON data."""
    vals, norm = _state(payload)
    n = len(vals)-1
    r = 8 + isqrt(2*n + 1) if radius is None else radius
    if any(type(v) is not int or v < 1 for v in (r, rings, sectors, dps)) or dps < 16:
        raise ValueError("radius, rings and sectors must be positive integers and dps >= 16")
    if method not in ("auto", "grid", "near"):
        raise ValueError("method must be auto, grid or near")
    iv = MPIntervalContext()
    bits = (3322*dps+999)//1000 + 2*n*((4*r*r//max(n,1)).bit_length()+4) + 16
    iv.prec = bits + 3*r*r + 32
    scale = 1 << bits
    p, w = _polys(iv, vals, norm)
    if n == 0 and method != "grid":
        branch = "vacuum"
        a, b, detail = iv.one, iv.one, {"spatial_tail": 0, "discretization": 0,
                                          "normalized_A_B_rounding": 0}
    else:
        near = None if method == "grid" else _near(iv, p, w, n, bits)
        if method == "near" and near is None:
            raise ValueError("zero-free and W-positive disk conditions did not pass")
        if near is not None:
            branch = "zero_free_disk"
            a, b, detail = near
        else:
            branch = "polar_cell_moments"
            cache = {} if _geometry_cache is None else _geometry_cache
            a, qa = _disk(iv, p, r, rings, sectors, scale, iv.mpf(1)/2, 1, cache)
            raw_b, wb = _disk(iv, w, r, rings, sectors, scale, iv.mpf(2), 4, cache)
            b = iv.mpf([max(iv.one, raw_b.a), raw_b.b])
            detail = {"radius_alpha": r, "radial_rings": rings, "A": qa, "B": wb}
    g_low = 8*iv.pi*(a.a**2-b.b)
    g_high = 8*iv.pi*(a.b**2-b.a)
    g = iv.mpf([g_low.a, g_high.b])
    normalization = 1 / iv.sqrt(_rational(iv, norm))
    def export(item):
        if isinstance(item, dict):
            return {k: export(v) for k, v in item.items()}
        if isinstance(item, int):
            return item
        return _bounds(item, dps)
    gl, gh = _bounds(g, dps)
    sign = ("strict_positive" if Decimal(gl)>0 else "strict_negative" if Decimal(gh)<0
            else "exact_zero" if Decimal(gl)==Decimal(gh)==0 else "unresolved")
    return {
        "schema": "finite-fock-G/v1", "coefficients": payload["coefficients"],
        "state": "exact decimal vector divided by its exact Euclidean norm",
        "degree": n, "norm_squared_exact": _fraction_text(norm),
        "raw_norm_squared_minus_one_exact": _fraction_text(norm-1),
        "raw_to_normalized_amplitude_factor": _bounds(normalization, dps),
        "normalized_norm_squared_exact": "1", "fock_truncation_error": 0,
        "model_reduction_error": 0, "closure_error": 0,
        "method": branch, "options": {"method": method, "radius": radius, "rings": rings,
                                     "sectors": sectors, "dps": dps},
        "arithmetic": {"library": "mpmath.iv", "version": mpmath.__version__,
                       "working_bits": iv.prec, "fixed_point_fraction_bits": bits,
                       "decimal_endpoint_digits": dps},
        "A": _bounds(a, dps), "integral_sqrt_Q": _bounds(iv.sqrt(8*iv.pi)*a, dps),
        "B_integral_abs_W": _bounds(b, dps), "G": [gl, gh], "sign": sign,
        "G_endpoint_arithmetic_width_upper": _bounds(max(g_low.delta.b, g_high.delta.b), dps),
        "budget": export(detail),
    }
