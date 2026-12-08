"""Untruncated squeezed Bargmann amplitudes for finite Fock and coherent seeds."""
from math import cosh, factorial, pi, sinh, sqrt, tanh

import numpy as np
from scipy.special import eval_genlaguerre


def normalize_seed(kind, atoms, weights):
    weights = np.asarray(weights, dtype=complex)
    if kind == "fock":
        norm2 = np.vdot(weights, weights).real
    elif kind == "coherent":
        a = np.asarray(atoms)
        gram = np.exp(a.conj()[:, None]*a[None, :]
                      -(abs(a)**2)[:, None]/2-(abs(a)**2)[None, :]/2)
        norm2 = np.vdot(weights, gram @ weights).real
    else:
        raise ValueError(kind)
    if norm2 <= 0:
        raise ValueError("degenerate seed")
    return weights / sqrt(norm2)


def normal_grid(limit, spacing):
    count = int(np.ceil(2*limit/spacing))
    h = 2*limit/count
    x = (np.arange(count)+0.5)*h-limit
    density = h*np.exp(-x*x/2)/sqrt(2*pi)
    return x, density[:, None]*density[None, :]


def orbit_husimi(kind, atoms, weights, r, theta, grid):
    """M/sqrt(8pi), with theta the principal-axis angle in quadrature space."""
    x, measure = grid
    t, c = tanh(r), cosh(r)
    z = x[:, None]/sqrt(1+t) - 1j*x[None, :]/sqrt(1-t)
    if kind == "fock":
        # Remove the final rotation and factor out the common squeezed vacuum.
        active = {n: w*np.exp(-1j*theta*n) for n, w in zip(atoms, weights)}
        basis = np.array([1.])
        coeff = np.zeros(max(atoms)+1, dtype=complex)
        for n in range(max(atoms)+1):
            if n in active:
                coeff[:n+1] += active[n]*basis
            if n < max(atoms):
                shifted = np.r_[0., basis]/c
                shifted[:n] += sinh(r)*np.arange(1, n+1)*basis[1:]
                basis = shifted/sqrt(n+1)
        value = np.polynomial.polynomial.polyval(z, coeff)
    else:
        a = np.array(atoms)*np.exp(-1j*theta)
        value = sum(w*np.exp(-abs(v)**2/2+t*v*v/2+v*z/c) for v, w in zip(a, weights))
    return sqrt(c)*np.sum(measure*abs(value))


def seed_wigner(kind, atoms, weights, q, p):
    beta = (q+1j*p)/sqrt(2)
    if kind == "coherent":
        result = np.zeros(beta.shape, dtype=complex)
        for a, wa in zip(atoms, weights):
            for b, wb in zip(atoms, weights):
                result += wa*wb.conjugate()*np.exp(
                    -2*abs(beta)**2 + 2*beta.conj()*a + 2*beta*b.conjugate()
                    -b.conjugate()*a - (abs(a)**2+abs(b)**2)/2)
        return result.real/pi
    u = 4*abs(beta)**2
    value = np.zeros(beta.shape)
    for n, cn in zip(atoms, weights):
        for m, cm in zip(atoms, weights):
            if n < m:
                continue
            term = ((-1)**m * cn*cm.conjugate() * sqrt(factorial(m)/factorial(n))
                    * (2*beta.conj())**(n-m) * eval_genlaguerre(m, n-m, u))
            value += (1 if m == n else 2)*term.real
    return np.exp(-u/2)*value/pi


def wigner_integrals(kind, atoms, weights, limit, spacing):
    n = int(np.ceil(2*limit/spacing))
    h = 2*limit/n
    x = (np.arange(n)+.5)*h-limit
    w = seed_wigner(kind, atoms, weights, x[:, None], x[None, :])
    return float(h*h*abs(w).sum()), float(h*h*w.sum()), float(h*h*(w*w).sum())
