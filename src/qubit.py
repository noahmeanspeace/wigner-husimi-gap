"""Exact rational compact-parameter proof and independent evaluations for 0/1 states."""
from fractions import Fraction
from math import comb, factorial

import mpmath as mp


def compact_certificate():
    """Positive Taylor coefficients through 28, then one whole-tail majorant."""
    degree = 28
    a = [Fraction(1)]
    for j in range(degree):
        a.append(a[-1] * Fraction(2*j+3, 2*j+2))
    coefficients = []
    for n in range(degree+1):
        convolution = sum(comb(n, j)*a[j]*a[n-j] for j in range(n+1))
        lower = (Fraction(157, 100)*convolution/2**n - (1+n)
                 - Fraction(1, 2)*Fraction(7, 12)**n)
        coefficients.append(lower)

    n = degree+1
    first = (n+Fraction(3, 2))*Fraction(8**n, factorial(n))
    ratio = Fraction(8, n+1)*(n+Fraction(5, 2))/(n+Fraction(3, 2))
    return coefficients, first/(1-ratio)


def rice_moments(k, dps=55):
    """Direct noncentral radial integrals; k = |c0/c1|."""
    c = mp.mp.clone()
    c.dps = dps
    k = c.mpf(k)
    if k < 0:
        raise ValueError("k must be nonnegative")
    def pdf(r):
        return r*c.exp(-(r*r+k*k)/2)*c.besseli(0, k*r)
    mean = c.quad(lambda r: r*pdf(r), sorted(set([0, 1, k, k+2, c.inf])))
    defect = c.quad(lambda r: (1-r*r)*pdf(r), [0, 1])
    b2 = 1/(1+k*k)
    return c.sqrt(8*c.pi*b2)*mean, 1+2*b2*defect


def polar_and_disk(k, dps=55):
    """Unshifted Husimi angle integral and Cartesian slices of the W<0 disk."""
    c = mp.mp.clone()
    # The elliptic parameter approaches unity quadratically at r=k.
    c.dps = dps + 30
    k = c.mpf(k)
    if k < 0:
        raise ValueError("k must be nonnegative")
    def angular_husimi(r):
        if r+k == 0:
            return c.zero
        elliptic_parameter = 4*k*r/(r+k)**2
        return (r*c.exp(-r*r/2) * 2*(r+k)/c.pi
                * c.ellipe(min(1, elliptic_parameter)))
    mean = c.quad(angular_husimi, sorted(set([0, k, k+2, c.inf])))
    def disk_slice(phi):
        x, h = c.sin(phi), c.cos(phi)
        mass = c.sqrt(2*c.pi)*c.erf(h/c.sqrt(2))
        return h*c.exp(-(x-k)**2/2)*((h*h-1)*mass+2*h*c.exp(-h*h/2))/(2*c.pi)
    defect = c.quad(disk_slice, [-c.pi/2, 0, c.pi/2])
    b2 = 1/(1+k*k)
    return c.sqrt(8*c.pi*b2)*mean, 1+2*b2*defect
