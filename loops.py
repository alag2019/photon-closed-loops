"""Closed photon loops in a non-absorbing scattering medium (Monte Carlo with Numba)."""
import math
import numba as nb
import numpy as np


@nb.njit(inline="always")
def _hg(g, u):
    if g == 0.0:
        return 2.0 * u - 1.0
    t = (1.0 - g * g) / (1.0 - g + 2.0 * g * u)
    return min(1.0, max(-1.0, (1.0 + g * g - t * t) / (2.0 * g)))


@nb.njit(inline="always")
def _rot(ux, uy, uz, ct, phi):
    st = math.sqrt(max(0.0, 1.0 - ct * ct)); cp = math.cos(phi); sp = math.sin(phi)
    if abs(uz) > 0.99999:
        return st * cp, st * sp, ct * (1.0 if uz > 0 else -1.0)
    d = math.sqrt(1.0 - uz * uz)
    nx = st * (ux * uz * cp - uy * sp) / d + ux * ct
    ny = st * (uy * uz * cp + ux * sp) / d + uy * ct
    nz = -st * cp * d + uz * ct
    n = math.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / n, ny / n, nz / n


@nb.njit(parallel=True)
def _run(n, seed, g, s_grid, r0, radii, blocks):
    ns, nr = len(s_grid), len(radii)
    C = np.zeros((blocks, ns)); F = np.zeros((blocks, nr)); M = np.zeros((blocks, ns))
    s_max = s_grid[-1]
    for b in nb.prange(blocks):
        np.random.seed(seed + b)
        for _ in range(b, n, blocks):
            x = y = z = ux = uy = s = 0.0; uz = 1.0; j = k = 0; left = False
            while j < ns or k < nr:
                step = -math.log(1.0 - np.random.random())
                while j < ns and s_grid[j] <= s + step:
                    t = s_grid[j] - s
                    r2 = (x + ux * t)**2 + (y + uy * t)**2 + (z + uz * t)**2
                    M[b, j] += r2
                    left = left or r2 > 4 * r0 * r0
                    if left and r2 < r0 * r0:
                        C[b, j] += 1.0
                    j += 1
                ex = x + ux * step; ey = y + uy * step; ez = z + uz * step; e2 = ex * ex + ey * ey + ez * ez
                while k < nr and e2 >= radii[k]**2:
                    bb = x * ux + y * uy + z * uz; cc = x * x + y * y + z * z - radii[k]**2
                    F[b, k] += s + max(0.0, -bb + math.sqrt(max(0.0, bb * bb - cc)))
                    k += 1
                x = ex; y = ey; z = ez; s += step
                left = left or e2 > 4 * r0 * r0
                ux, uy, uz = _rot(ux, uy, uz, _hg(g, np.random.random()), 2.0 * math.pi * np.random.random())
    return C, M, F


def loop_statistics(photons, g, s, r0=0.5, radii=(1.0, 2.0, 4.0), seed=1, blocks=16):
    """Follow photons from a point; lengths are in transport mean free paths l* = 1/(mus*(1-g)).

    s      increasing path lengths; r0 radius of the small sphere that counts as "returned"
    Returns a dict: p return density at each s (1/l*^3; photon must first have moved 2*r0
    away), err its standard error, r2 mean square distance, dwell mean path needed to leave
    a sphere of each radius.
    """
    ls = 1 / (1 - g)
    C, M, F = _run(photons, seed, g, np.asarray(s, float) * ls, r0 * ls, np.asarray(radii, float) * ls, blocks)
    V = 4 / 3 * np.pi * r0**3
    p = C.sum(0) / photons / V
    return dict(p=p, err=np.sqrt(np.maximum(C.sum(0), 1)) / photons / V, r2=M.sum(0) / photons / ls**2, dwell=F.sum(0) / photons / ls)


def diffusion_density(s, r0=0.0):
    """Return density of diffusion theory, averaged over a sphere r0: (4*pi*s/3)^-1.5 for r0 = 0."""
    s = np.asarray(s, float)
    if r0 == 0:
        return (4 * np.pi * s / 3)**-1.5
    a = r0 / np.sqrt(4 * s / 3)
    erf = np.vectorize(math.erf)(a)
    return (erf - 2 * a / np.sqrt(np.pi) * np.exp(-a * a)) / (4 / 3 * np.pi * r0**3)


def localisation_numbers(mus, g, wavelength_um, n, radius_mm, s, p, dwell):
    """Numbers that decide between ordinary diffusion and random feedback or localisation.

    mus 1/mm, radius_mm size of the scattering region, s and p from loop_statistics, dwell
    mean path to leave that region in units of l*. Returns k*l* (localisation needs about 1),
    loop_probability (chance that a wave returns within one wavelength-sized cell and
    direction), relative_dD weak-localisation correction of the diffusion constant,
    gain_loop and gain_leak (1/mm): net gain needed for a resonant closed loop and for the
    whole region to lase without resonance. gain_leak < gain_loop means that phase-coherent
    loops do not set the threshold.
    """
    lam = wavelength_um * 1e-3 / n
    lst = 1 / (mus * (1 - g))
    tail = 2 * (4 * np.pi / 3)**-1.5 / np.sqrt(s[-1])
    J = np.trapezoid(p, s) + tail
    c = np.concatenate([[0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(s))])
    median = float(np.interp(0.5 * J, c, s))
    prob = (lam / lst)**2 * J / (4 * np.pi)
    return dict(k_lstar=2 * np.pi * lst / lam, loop_probability=prob, relative_dD=-(lam / lst)**2 * J / np.pi,
                gain_loop=np.log(1 / prob) / (median * lst), gain_leak=np.pi**2 / (6 * dwell * lst))
