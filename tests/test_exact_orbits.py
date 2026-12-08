from math import cosh, exp, pi

import numpy as np

from src.gaussian_orbits import normal_grid, normalize_seed, orbit_husimi, seed_wigner


def test_untruncated_squeezed_gaussians_and_displacement():
    grid = normal_grid(12, .13)
    for r, theta in [(0.4, .6), (1.5, 1.8)]:
        for kind, atoms in [("fock", [0]), ("coherent", [1.3+.7j])]:
            h = orbit_husimi(kind, atoms, [1], r, theta, grid)
            assert abs(h*h-cosh(r)) < 1e-12


def test_overlap_and_displaced_parity():
    atoms = [0j, 1.5+.4j]
    weights = normalize_seed("coherent", atoms, [1, .4j])
    w = seed_wigner("coherent", atoms, weights, np.array(0.), np.array(0.))
    parity = sum(a.conjugate()*b*np.exp(-abs(x)**2/2-abs(y)**2/2-x.conjugate()*y)
                 for x, a in zip(atoms, weights) for y, b in zip(atoms, weights))
    assert abs(w-parity.real/pi) < 1e-14
    assert abs(seed_wigner("fock", [1], [1.], np.array(1.), np.array(0.))-exp(-1)/pi) < 1e-15
