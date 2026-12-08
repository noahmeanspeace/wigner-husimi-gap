"""Physical Gaussian measurement of position wavefunctions, without a Fock cutoff."""
from math import pi

import numpy as np


def packet(x, kind, cfg):
    w = cfg["width"]
    gaussian = (pi*w*w)**(-.25)
    if kind == "cubic":
        return gaussian*np.exp(-.5*(x/w)**2 + 1j*cfg["gamma"]*x**3)
    centers, weights, norm = comb_components(cfg)
    return gaussian*sum(a*np.exp(-.5*((x-v)/w)**2) for a, v in zip(weights, centers))/norm


def comb_components(cfg):
    j = np.arange(-cfg["pairs"], cfg["pairs"]+1)
    centers = j*cfg["period"]
    weights = np.exp(-.5*(centers/cfg["envelope"])**2 + 1j*j*cfg["phase"])
    gram = np.exp(-.25*((centers[:, None]-centers[None, :])/cfg["width"])**2)
    norm = np.sqrt(np.vdot(weights, gram@weights).real)
    return centers, weights, norm


def heterodyne_grid(kind, cfg, limit, nx, dq):
    dx = 2*limit/nx
    x = np.arange(nx)*dx-limit
    dp = 2*pi/(nx*dx)
    q = np.arange(-limit, limit+1.e-12, dq)
    return packet(x, kind, cfg), x[None, :]-q[:, None], dx, dq, dp


def heterodyne_h(grid, r, theta):
    """M/sqrt(8pi) using the inverse-transformed vacuum as the measurement window."""
    psi, offsets, dx, dq, dp = grid
    vx = (np.exp(2*r)*np.cos(theta)**2+np.exp(-2*r)*np.sin(theta)**2)/2
    cov = np.sinh(2*r)*np.cos(theta)*np.sin(theta)
    gaussian = (2*pi*vx)**(-.25)*np.exp(-(.25+.5j*cov)*offsets**2/vx)
    overlaps = dx*np.fft.fft(gaussian*psi, axis=1)
    return dq*dp*np.sum(abs(overlaps))/(4*pi)


def wigner_l1(kind, cfg, limit, nx, spacing):
    w = cfg["width"]
    if kind == "cubic":
        # Translation of momentum by 3*gamma*q^2 has unit Jacobian.
        dy = 2*limit/nx
        y = np.arange(nx)*dy-limit
        integrand = np.exp(-(y/w)**2 - 2j*cfg["gamma"]*y**3)
        transform = dy*np.fft.ifft(np.fft.ifftshift(integrand))*nx
        return (pi/(nx*dy))*np.sum(abs(transform))/pi
    centers, weights, norm = comb_components(cfg)
    q = np.arange(-limit, limit+1e-12, spacing)
    p = q/w
    field = np.zeros((len(q), len(p)), dtype=complex)
    for i, a in enumerate(centers):
        for j, b in enumerate(centers):
            qfac = np.exp(-((q-(a+b)/2)/w)**2)
            pfac = np.exp(-(w*p)**2-1j*(a-b)*p)
            field += weights[i]*weights[j].conjugate()*qfac[:, None]*pfac[None, :]
    return spacing**2*np.sum(abs(field.real))/(w*pi*norm**2)
