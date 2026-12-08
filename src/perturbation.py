"""Exact expressions for the dimensionless deficit g = G/(8*pi).

Directions start at |1>. State vectors start at |0>. The square-root
lemma takes ordinary polynomial coefficients, without Fock factorials.
The squeeze convention is S(zeta) = exp((conj(zeta) a^2 - zeta a^dagger^2)/2).
"""

import sympy as sp


def bargmann_polynomial(state, z):
    """Unnormalized analytic part of <alpha|psi>, z = conjugate(alpha)."""
    return sum((c * z**n / sp.sqrt(sp.factorial(n))
                for n, c in enumerate(state)), sp.S.Zero)


def wigner_factor(state, x, p):
    """Return pi*exp(x^2+p^2)*W for a possibly unnormalized vector."""
    z = sp.Dummy("z")
    polynomial = bargmann_polynomial(state, z)
    arg = sp.sqrt(2) * (x - sp.I * p)
    terms = []
    for k in range(len(state)):
        value = polynomial.subs(z, arg)
        terms.append((-1)**k * value * sp.conjugate(value) / sp.factorial(k))
        polynomial = sp.diff(polynomial, z)
    return sp.Add(*terms)


def vacuum_gap_quadratic(direction):
    """Coefficient of t^2 for (|0>+t*v)/sqrt(1+t^2*||v||^2), real t."""
    return sum(((2**(n-1) - 1) * sp.Abs(c)**2
                for n, c in enumerate(direction, start=1)), sp.S.Zero)


def _paired_moment(m, n, u2, v2, uv):
    """sqrt(m!n!) [u^m v^n] exp(u2*u^2+v2*v^2+uv*u*v)."""
    if (m - n) % 2:
        return sp.S.Zero
    terms = []
    for k in range(m % 2, min(m, n) + 1, 2):
        i, j = (m - k) // 2, (n - k) // 2
        terms.append(u2**i * v2**j * uv**k /
                     (sp.factorial(i) * sp.factorial(j) * sp.factorial(k)))
    return sp.sqrt(sp.factorial(m) * sp.factorial(n)) * sum(terms)


def squeezed_gap_coefficients(direction, r, theta):
    """Constant, linear and quadratic coefficients for S(r exp(i theta)) psi_t.

    Real r, theta and t. Uses the Gaussian moments of the relative squeezed
    Bargmann polynomial. No Fock truncation of the squeezed state.
    """
    b = sp.exp(sp.I * theta) * sp.tanh(r)
    u2 = -sp.conjugate(b) / 2
    modes = [(n, sp.sympify(c)) for n, c in enumerate(direction, 1) if c != 0]
    mean = sum((c * _paired_moment(n, 0, u2, u2, 0) for n, c in modes), sp.S.Zero)
    square = sp.S.Zero
    modulus = sp.S.Zero
    for m, cm in modes:
        for n, cn in modes:
            square += cm * cn * _paired_moment(m, n, u2, u2, -2 * sp.conjugate(b))
            modulus += cm * sp.conjugate(cn) * _paired_moment(m, n, u2, -b / 2, 2)
    norm = sum((sp.Abs(c)**2 for _, c in modes), sp.S.Zero)
    scale = sp.cosh(r)
    linear = sp.re(mean)
    imag_variance_term = sp.re(modulus - square) / 2  # E[(Im H)^2]
    return (scale - 1, 2 * scale * linear,
            scale * (linear**2 + imag_variance_term - norm))


def square_root_defects(coefficients):
    """Cauchy deficits at degrees 1,...,N+1 in the finite-cutoff lemma.

    coefficients = (a_1,...,a_N) for 1+sum(a_j z^j).  The final a_(N+1)
    is exactly zero. The entries are unnormalized squared-norm differences.
    """
    a = [sp.S.One, *map(sp.sympify, coefficients), sp.S.Zero]
    h = [sp.S.One]
    defects = []
    for j in range(1, len(a)):
        h.append((a[j] - sum(h[k] * h[j-k] for k in range(1, j))) / 2)
        weighted_sum = sum(sp.Abs(h[k] * h[j-k])**2 / sp.binomial(j, k)
                           for k in range(j + 1))
        defects.append(sp.factorial(j) * (2**j * weighted_sum - sp.Abs(a[j])**2))
    return tuple(defects)
