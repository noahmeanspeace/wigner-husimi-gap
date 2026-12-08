import numpy as np
import pytest
from scipy.integrate import quad

from src.wavepackets import heterodyne_grid, heterodyne_h, packet, wigner_l1


@pytest.mark.parametrize("kind,cfg", [("cubic",dict(width=.9,gamma=0)),
                                     ("comb",dict(width=.9,pairs=0,period=3,envelope=2,phase=1.))])
def test_physical_packet_against_exact_rotated_gaussian(kind,cfg):
    grid = heterodyne_grid(kind, cfg, 16, 512, .13)
    r, theta = .42, .57
    rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    seed = .5*np.diag([.9**2,.9**-2])
    window = .5*rot@np.diag(np.exp([2*r,-2*r]))@rot.T
    expected = np.sqrt(np.linalg.det(seed+window))
    assert abs(heterodyne_h(grid,r,theta)**2-expected) < 2e-12
    assert abs(wigner_l1(kind,cfg,16,1024,.11)-1) < 2e-12


def test_complex_comb_normalization():
    cfg = dict(width=.65,pairs=2,period=2.2,envelope=3.,phase=.8)
    mass = quad(lambda x: abs(packet(x,"comb",cfg))**2, -15, 15)[0]
    assert abs(mass-1) < 2e-13
