"""Checks against exact and diffusion results."""
import numpy as np
from loops import diffusion_density, loop_statistics

s = np.array([0.5, 2, 5, 10, 20, 30.])
for g in (0.0, 0.8):
    r = loop_statistics(200_000, g, s, radii=(6.0, 12.0))
    exact = 2 * (s - (1 - np.exp(-s)))                             # mean square distance of the walk, any g
    assert np.allclose(r["r2"], exact, rtol=0.01), (r["r2"], exact)
    k = s >= 10
    d = diffusion_density(s, 0.5)
    assert np.all(np.abs(r["p"][k] - d[k]) < 4 * r["err"][k] + 0.08 * d[k]), (g, r["p"][k], d[k])
    D = r["dwell"]                                                  # diffusion: R^2/2 + c*R
    c = [D[i] / R - R / 2 for i, R in enumerate((6, 12))]
    assert abs(c[0] - c[1]) < 0.15 and 0.5 < c[0] < 1.0, c
assert abs(diffusion_density(5.0, 1e-3) / diffusion_density(5.0) - 1) < 1e-3
print("PASS photon-closed-loops")
