"""Reference calculations in physical quadratures with hbar=1."""
from math import cosh, exp, factorial, pi, sqrt

import mpmath as mp
from scipy.integrate import quad
from scipy.special import eval_laguerre, roots_laguerre


def squeezed_integrals(r):
    """Integrate Cartesian marginals on the entire line (no window cutoff)."""
    def integrate_gaussian(var, power):
        def integrand(x):
            density_scale = (2*pi*var)**(-0.5 * power)
            return density_scale * exp(-power*x*x/(2*var))
        return quad(integrand, -float("inf"), float("inf"), epsabs=2e-14,
                    epsrel=2e-14)[0]

    variances = (exp(-2*r)/2, exp(2*r)/2)
    q_variances = tuple(v + 0.5 for v in variances)
    w_mass, q_mass, amplitude = (
        integrate_gaussian(v[0], power) * integrate_gaussian(v[1], power)
        for v, power in [(variances, 1), (q_variances, 1), (q_variances, 0.5)]
    )
    return dict(r=r, W=w_mass, W_abs=w_mass, Q=q_mass, M=amplitude,
                M_exact=sqrt(8*pi*cosh(r)), G=amplitude**2-8*pi*w_mass)


def fock_integrals(n):
    """Integrate radially in u=q^2+p^2, splitting at every Laguerre zero."""
    def radial(u):
        return (-1)**n * exp(-u) * eval_laguerre(n, 2*u) if u < 740 else 0.
    boundaries = [0., *(roots_laguerre(n)[0]/2 if n else []), float("inf")]
    masses = [quad(radial, a, b, epsabs=1e-14)[0]
              for a, b in zip(boundaries[:-1], boundaries[1:])]
    purity = quad(lambda u: radial(u)**2/pi, 0, float("inf"), epsabs=2e-14)[0]
    return dict(n=n, W=sum(masses), W_abs=sum(map(abs, masses)), W2=purity)


def fock_reference(n):
    if n == 1:
        return 4*exp(-0.5) - 1
    if n == 2:
        a, b = 1-1/sqrt(2), 1+1/sqrt(2)
        return 1 + 2*((1+2*b*b)*exp(-b) - (1+2*a*a)*exp(-a))
    raise ValueError("Closed-form reference supplied for n=1,2")


def wavefunction_wigner(n, q, p, dps=55):
    """Independent Fourier integral of Hermite wavefunctions (even in y)."""
    ctx = mp.mp.clone()
    ctx.dps = dps
    q, p = ctx.mpf(q), ctx.mpf(p)
    def psi(x):
        return (ctx.hermite(n, x)*ctx.exp(-x*x/2) /
                ctx.sqrt(ctx.sqrt(ctx.pi)*2**n*factorial(n)))
    value = ctx.quad(lambda y: psi(q+y)*psi(q-y)*ctx.cos(2*p*y),
                     [0, 1, 3, ctx.inf])
    return 2*value/ctx.pi
