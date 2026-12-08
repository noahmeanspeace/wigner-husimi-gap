"""Finite Fock rays for the single-mode Gagatsos search (hbar=1, dq dp).

The exported decimal pair vector defines a ray: normalize it in l2. S_D is
the exponential of the D-dimensional generator, not a projected true squeeze.
All phase-space functions are those of that vector in the infinite oscillator.
"""

from dataclasses import dataclass, replace
from decimal import Decimal
from math import comb, factorial, pi, sqrt

import numpy as np
from scipy import linalg, special
from scipy.integrate import quad_vec


FAMILIES = ("orbit", "cat2", "cat3", "cat4", "sparse", "gkp", "cubic")


def unit(vector):
    c = np.asarray(vector, dtype=complex)
    if c.ndim != 1 or not np.isfinite(c).all():
        raise ValueError("expected a finite one-dimensional vector")
    scale = np.max(np.abs(c), initial=0.)
    if scale == 0:
        raise ValueError("zero ray")
    scaled = c / scale
    return scaled / np.linalg.norm(scaled)


def coefficient_record(c):
    # Decimal.from_float preserves all bits, including subnormal coefficients.
    return {"coefficients": [[str(Decimal.from_float(float(x.real))),
                              str(Decimal.from_float(float(x.imag)))] for x in c]}


def read_ray(record):
    return unit([complex(float(re), float(im)) for re, im in record["coefficients"]])


def ladder(d):
    return np.diag(np.sqrt(np.arange(1, d)), 1)


def squeeze(c, r, theta):
    """theta is the quadrature-axis angle, periodic modulo pi."""
    c = unit(c)
    if r == 0:
        return c
    a2 = np.diag(np.sqrt(np.arange(1, len(c)-1) * np.arange(2, len(c))), 2)
    term = np.exp(-2j * theta) * a2
    return unit(linalg.expm((r / 2) * (term - term.conj().T)) @ c)


def gaussian_coefficients(d, center, width):
    """P_D of (pi w^2)^(-1/4) exp(-(q-center)^2/(2 w^2))."""
    c = np.zeros(d)
    den = 1 + width**2
    c[0] = sqrt(2 * width / den) * np.exp(-center**2 / (2 * den))
    slope, curvature = sqrt(2) * center / den, (width**2 - 1) / den
    for n in range(d-1):
        previous = sqrt(n) * c[n-1] if n else 0.
        c[n+1] = (slope * c[n] + curvature * previous) / sqrt(n+1)
    return c


def hermite_functions(x, count):
    """Normalized oscillator functions, rows indexed by photon number."""
    x = np.asarray(x)
    h = np.empty((count, *x.shape))
    h[0] = np.exp(-x*x/2) / pi**0.25
    if count > 1:
        h[1] = sqrt(2) * x * h[0]
    for n in range(1, count-1):
        h[n+1] = sqrt(2/(n+1)) * x * h[n] - sqrt(n/(n+1)) * h[n-1]
    return h


def sample_shape(family, d, index, expanded, seed):
    """Independent PCG64 stream per point. Parameter units are oscillator units."""
    rng = np.random.default_rng(np.random.SeedSequence(
        [seed, FAMILIES.index(family), int(expanded), index]))
    rmax = 1.45 if expanded else 0.85
    r, theta = rng.uniform(0, rmax), rng.uniform(0, pi)
    if index == 0:
        r = 0.
    if family == "orbit":
        length = int(rng.integers(2, min(d, 9 if expanded else 6) + 1))
        weights = rng.normal(size=(length, 2)) / np.sqrt(1+np.arange(length)[:, None])
        size = 1.3 if expanded else .6
        shape = dict(weights=weights.tolist(), rotation=rng.uniform(-pi, pi),
                     displacement=rng.uniform(-size, size, size=2).tolist())
    elif family.startswith("cat"):
        k = int(family[-1])
        radius = rng.uniform(.3, 3.3 if expanded else 2.1)
        angles = 2*pi*np.arange(k)/k + rng.uniform(-.25, .25, k)
        aspect = rng.uniform(.4, 1.6)
        alpha = radius * (np.cos(angles) + 1j * aspect * np.sin(angles))
        weights = np.exp(rng.uniform(-3, .5, k) + 1j*rng.uniform(-pi, pi, k))
        if index % 4 == 0:
            # A dilute satellite tests the near-coherent boundary explicitly.
            alpha -= alpha[0]
            weights[0] = 1
            weights[1:] *= 10**rng.uniform(-4., -1.)
        shape = dict(centers=np.column_stack((alpha.real, alpha.imag)).tolist(),
                     weights=np.column_stack((weights.real, weights.imag)).tolist())
    elif family == "sparse":
        k = int(rng.integers(2, 5))
        upper = d-1 if expanded else max(6, 2*d//3)
        levels = [0, *sorted(rng.choice(np.arange(1, upper), k-2, replace=False).tolist()),
                  int(rng.integers(upper, d))]
        weights = np.exp(rng.uniform(-3, .5, k) + 1j*rng.uniform(-pi, pi, k))
        weights[0] = 1
        shape = dict(levels=levels, weights=np.column_stack((weights.real, weights.imag)).tolist())
    elif family == "gkp":
        shape = dict(width=rng.uniform(.16 if expanded else .29, .85),
                     envelope=rng.uniform(2., 7. if expanded else 4.5),
                     period=2*sqrt(pi)*rng.uniform(.82, 1.18),
                     offset=int(rng.integers(2)) / 2, phase=rng.uniform(-pi, pi),
                     pairs=int(rng.integers(1, 5 if expanded else 4)))
    elif family == "cubic":
        bound = 1.25 if expanded else .55
        shape = dict(width=rng.uniform(.5, 1.65 if expanded else 1.25),
                     gamma=rng.uniform(-bound, bound))
    else:
        raise ValueError(family)
    return shape, float(r), float(theta)


def base_ray(family, d, shape):
    def pairs(name):
        return np.asarray(shape[name]) @ np.array([1., 1j])

    c = np.zeros(d, complex)
    if family == "orbit":
        weights = pairs("weights")
        c[:len(weights)] = weights
        c *= np.exp(-1j * shape["rotation"] * np.arange(d))
        a = ladder(d)
        alpha = complex(*shape["displacement"])
        c = linalg.expm(alpha*a.T - alpha.conjugate()*a) @ c
    elif family.startswith("cat"):
        n = np.arange(d)
        for alpha, weight in zip(pairs("centers"), pairs("weights"), strict=True):
            c += weight * np.exp(-abs(alpha)**2 / 2) * alpha**n / np.sqrt(special.factorial(n))
    elif family == "sparse":
        c[shape["levels"]] = pairs("weights")
    elif family == "gkp":
        for j in range(-shape["pairs"], shape["pairs"]+1):
            x = (j + shape["offset"]) * shape["period"]
            weight = np.exp(-.5*(x/shape["envelope"])**2 + 1j*j*shape["phase"])
            c += weight * gaussian_coefficients(d, x, shape["width"])
    elif family == "cubic":
        w, gamma = shape["width"], shape["gamma"]

        def integrand(x):
            psi = np.exp(-.5*(x/w)**2 + 1j*gamma*x**3) / (pi*w*w)**.25
            return psi * hermite_functions(x, d)

        # Each omitted overlap <= sqrt(erfc(10)) by Cauchy-Schwarz.
        c, err = quad_vec(integrand, -10*w, 10*w, epsabs=2e-12, epsrel=2e-12)
        if err > 2e-10:
            raise ArithmeticError(f"cubic projection quadrature residual {err}")
    else:
        raise ValueError(family)
    return unit(c)


def mixing_blocks(d):
    """Real beamsplitter coefficients, exact integer binomial sums before scaling.

    In X=sqrt(2)q, Y=sqrt(2)y the two creation operators become
    (a_X^dag +/- a_Y^dag)/sqrt(2). Fourier transform of h_k(Y) gives (-i)^k h_k(P).
    """
    blocks = []
    for total in range(2*d-1):
        n = np.arange(max(0, total-d+1), min(d-1, total)+1)
        matrix = np.empty((total+1, len(n)))
        for col, left in enumerate(map(int, n)):
            right = total-left
            for k in range(total+1):
                integers = sum((-1)**j * comb(right, j) * comb(left, k-j)
                               for j in range(max(0, k-left), min(k, right)+1))
                matrix[k, col] = integers * sqrt(factorial(k)*factorial(total-k) /
                                                 (2**total*factorial(left)*factorial(right)))
        blocks.append((n, matrix))
    return blocks


def wigner_matrix(c, blocks):
    mat = np.zeros((2*len(c)-1, 2*len(c)-1))
    for total, (n, mix) in enumerate(blocks):
        k = np.arange(total+1)
        amplitudes = mix @ (c[n] * c[total-n].conj())
        mat[total-k, k] = (amplitudes * ((-1j)**(k % 4))).real / sqrt(pi)
    return mat


def tail_sqrt_q(c, radius):
    """Analytic radial triangle bound on the missed M, evaluated in float64."""
    n = np.arange(len(c))
    scale = np.exp(.5*n*np.log(2) + special.gammaln(1+n/2) - .5*special.gammaln(1+n))
    return float(sqrt(8*pi) * np.dot(np.abs(c)*scale, special.gammaincc(1+n/2, radius**2/4)))


@dataclass(frozen=True)
class Grid:
    angle: float
    center: tuple
    half: tuple
    step: tuple


def adaptive_grid(c, step):
    """Use full-oscillator moments, including the vacuum term at the top Fock level."""
    n = np.arange(len(c))
    mean_a = np.vdot(c[:-1], np.sqrt(n[1:])*c[1:])
    a2 = np.vdot(c[:-2], np.sqrt(n[2:]*(n[2:]-1))*c[2:]) - mean_a**2
    isotropic = float(np.dot(n, abs(c)**2)) + .5 - abs(mean_a)**2
    angle = float(.5*np.angle(a2)) if abs(a2) > 1e-14 else 0.
    variances = np.maximum(isotropic + np.array([abs(a2), -abs(a2)]), 0.)
    mean = sqrt(2)*mean_a*np.exp(-1j*angle)
    center = np.array([mean.real, mean.imag])
    # Axis with strong conjugate momentum needs finer positional sampling.
    steps = step / (1 + .18*np.sqrt(variances[::-1]))
    half = np.minimum(7.8*np.sqrt(variances+.5), abs(center)+sqrt(2*len(c))+8)
    return Grid(angle, tuple(center), tuple(half), tuple(steps))


def expanded_grid(grid, c):
    radius = 8.
    while tail_sqrt_q(c, radius) > 1e-15:
        radius += 1
    half = np.maximum(1.25*np.array(grid.half), np.abs(grid.center)+radius)
    return replace(grid, half=tuple(half))


def fields(c, matrix, q, p):
    q, p = np.asarray(q), np.asarray(p)
    hq = hermite_functions(sqrt(2)*q, len(matrix))
    hp = hermite_functions(sqrt(2)*p, len(matrix))
    w = hq.T @ matrix @ hp
    z = (q[:, None] - 1j*p[None, :]) / sqrt(2)
    exp_factor = np.exp(-.5*(abs(z)**2))
    coeff = c / np.sqrt(special.factorial(np.arange(len(c))))
    amplitude = exp_factor * abs(np.polynomial.polynomial.polyval(z, coeff)) / sqrt(2*pi)
    return w, amplitude


def integrate_grid(c, matrix, grid, offset=(.5, .5), epsilon=2e-4):
    """Midpoint-style product rule. Off-centre offsets shift nodes within each cell."""
    count = np.ceil(2*np.array(grid.half)/grid.step).astype(int)
    delta = 2*np.array(grid.half)/count
    q, p = [grid.center[j]-grid.half[j]+(np.arange(count[j])+offset[j])*delta[j]
            for j in range(2)]
    w, amp = fields(c, matrix, q, p)
    area = np.prod(delta)
    m, b = area*amp.sum(), area*abs(w).sum()
    # Fixed integrable mollifier limits total absolute bias in each norm by epsilon.
    soft = epsilon*np.exp(-.5*(q[:, None]**2+p[None, :]**2))/(2*pi)
    ms, bs = area*np.hypot(amp, soft).sum(), area*np.hypot(w, soft).sum()
    radius = max(0., min(np.array(grid.half)-np.abs(grid.center)))
    return dict(G=float(m*m-8*pi*b), proxy=float(ms*ms-8*pi*bs), M=float(m), B=float(b),
                W=float(area*w.sum()), Q=float(area*np.sum(amp**2)),
                purity=float(area*np.sum(w*w)), M_tail_bound_float=tail_sqrt_q(c, radius),
                nodes=count.tolist(), spacing=delta.tolist(), half=list(grid.half),
                center=list(grid.center), angle=grid.angle, offset=list(offset))


def evaluation(c, blocks, step, audit=False):
    """Always compute unsmoothed G. The audit separates mesh, tail and nodal sensitivity."""
    c = unit(c)
    grid = adaptive_grid(c, step)
    rotated = c * np.exp(-1j * grid.angle * np.arange(len(c)))
    matrix = wigner_matrix(rotated, blocks)
    values = {"coarse": integrate_grid(rotated, matrix, grid)}
    if audit:
        fine = replace(grid, step=tuple(np.array(grid.step)/2))
        wide = expanded_grid(fine, c)
        values["dense"] = integrate_grid(rotated, matrix, fine)
        values["wide"] = integrate_grid(rotated, matrix, wide)
        values["shifted"] = integrate_grid(rotated, matrix, wide, offset=(.23, .73))
    return values
