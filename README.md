# Closed photon loops in scattering media

Decide whether light returning to its starting point in tissue can act as a laser cavity or cause localisation.

![Output of the example](example.png)

## Background

In a random medium some light paths close on themselves. If such loops kept their phase, they could work as cavities (random laser) or stop diffusion (localisation). The tool counts returning photons by Monte Carlo, compares them with diffusion theory, and converts the result to the chance that a wave really closes a loop and to the gain a loop would need.

## Requirements

Python 3.9 or newer with NumPy (tested with Python 3.12.10, NumPy 2.5.5 and SciPy 1.18.1). Matplotlib is needed only for the figure.

Numba and NumPy 2.0 or newer are needed; the first start takes longer because Numba compiles the code.

## How to run

1. Download this repository and open a terminal in it.
2. Type:

```
pip install numpy numba matplotlib
python test_tool.py      # checks the installation, prints PASS
python run_example.py    # runs the example and draws the figure
```

## Files

| File | Content |
|---|---|
| `loops.py` | Closed photon loops in a non-absorbing scattering medium (Monte Carlo with Numba). |
| `run_example.py` | Example that draws the figure above |
| `test_tool.py` | Checks; prints PASS |

## Functions: inputs and outputs

```text
loop_statistics(photons, g, s, r0=0.5, radii=(1.0, 2.0, 4.0), seed=1, blocks=16)
    Follow photons from a point; lengths are in transport mean free paths l* = 1/(mus*(1-g)).

    s      increasing path lengths; r0 radius of the small sphere that counts as "returned"
    Returns a dict: p return density at each s (1/l*^3; photon must first have moved 2*r0
    away), err its standard error, r2 mean square distance, dwell mean path needed to leave
    a sphere of each radius.

diffusion_density(s, r0=0.0)
    Return density of diffusion theory, averaged over a sphere r0: (4*pi*s/3)^-1.5 for r0 = 0.

localisation_numbers(mus, g, wavelength_um, n, radius_mm, s, p, dwell)
    Numbers that decide between ordinary diffusion and random feedback or localisation.

    mus 1/mm, radius_mm size of the scattering region, s and p from loop_statistics, dwell
    mean path to leave that region in units of l*. Returns k*l* (localisation needs about 1),
    loop_probability (chance that a wave returns within one wavelength-sized cell and
    direction), relative_dD weak-localisation correction of the diffusion constant,
    gain_loop and gain_leak (1/mm): net gain needed for a resonant closed loop and for the
    whole region to lase without resonance. gain_leak < gain_loop means that phase-coherent
    loops do not set the threshold.
```

## Checks

`test_tool.py` checks: Exact mean square distance of the random walk for two values of g, return density against diffusion theory at long paths, and the mean path needed to leave a sphere.

## Limits

The Monte Carlo has no interference; wave effects enter through estimates in `localisation_numbers`, which give orders of magnitude.

## Origin

- Author: G. Alagappan
- Original codes: 2026-12-06
- Rewritten, documented and tested as a stand-alone tool in December 2026.

## Authors and dates

Author: G. Alagappan. Original codes 2026-12-06; rewritten or packaged in December 2026.

## Please cite

No publication of the author on this topic was found. If you use this code, please cite this repository: G. Alagappan, "Closed photon loops in scattering media", with the year and the web address of the repository.

## Licence

No licence has been chosen yet. Please ask the author before you reuse or redistribute this code.
