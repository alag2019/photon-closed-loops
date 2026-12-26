"""Can closed loops in skin-like tissue act as laser cavities? (650 nm, scattering 10 /mm)"""
import numpy as np
from loops import diffusion_density, localisation_numbers, loop_statistics

s, R = np.geomspace(0.5, 60, 30), 1.0                              # path (l*), region radius (mm)
print("  g     k l*   loop probability   gain, closed loop (1/mm)   gain, leakage only (1/mm)")
res = {}
for g in (0.0, 0.8, 0.9):
    lst = 1 / (10 * (1 - g))
    res[g] = r = loop_statistics(300_000, g, s, radii=(R / lst,))
    q = localisation_numbers(10, g, 0.65, 1.34, R, s, r["p"], r["dwell"][0])
    print(f"{g:4.2f} {q['k_lstar']:8.0f} {q['loop_probability']:14.1e} {q['gain_loop']:20.1f} {q['gain_leak']:26.2f}")
print("k l* is far above 1 (no localisation), and resonant loops need much more gain than simple leakage.")
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for g, r in res.items():
        plt.errorbar(s, np.where(r["p"] > 0, r["p"], np.nan), r["err"], fmt="o", ms=3, label=f"Monte Carlo, g = {g}")
    plt.loglog(s, diffusion_density(s, 0.5), "k--", label="diffusion theory"); plt.legend(); plt.grid(alpha=0.3)
    plt.xlabel("loop length / transport mean free path"); plt.ylabel("return density (1/l*$^3$)"); plt.ylim(1e-5, 1)
    plt.tight_layout(); plt.savefig("example.png", dpi=130)
except ImportError:
    print("matplotlib not installed: no figure")
