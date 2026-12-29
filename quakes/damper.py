"""python -m quakes.damper : effect of a tuned mass damper on a vibrating building."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def optimal_tuning(mass_ratio):
    """Den Hartog: best frequency ratio and damping for an undamped structure."""
    return 1 / (1 + mass_ratio), np.sqrt(3 * mass_ratio / (8 * (1 + mass_ratio)))


def amplification(r, mass_ratio=0.0, structure_damping=0.0):
    """Peak movement / static movement when the force has frequency r * (building frequency)."""
    r = np.asarray(r, dtype=float)
    k = 1 - r**2 + 2j * structure_damping * r
    if mass_ratio == 0:
        return np.abs(1 / k)
    f, z = optimal_tuning(mass_ratio)
    damper = f**2 + 2j * z * f * r
    # Equations of motion of the two masses, solved for the building
    return np.abs((damper - r**2) / (k * (damper - r**2) - mass_ratio * r**2 * damper))


def main() -> None:
    r = np.linspace(0.6, 1.4, 1200)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(r, amplification(r, 0, 0.01), color="#94a3b8", label="No damper")
    for mass_ratio, color in [(0.01, "#fbbf24"), (0.05, "#b45309")]:
        curve = amplification(r, mass_ratio, 0.01)
        ax.plot(r, curve, color=color, label=f"Damper = {mass_ratio:.0%} of the building's mass")
        print(f"damper {mass_ratio:.0%}: peak {curve.max():.1f}")
    print(f"no damper: peak {amplification(r, 0, 0.01).max():.1f}")
    ax.set(title="A small tuned mass removes the resonance peak", ylim=(0, 30),
           xlabel="Shaking frequency / building frequency", ylabel="Amplification")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path("docs").mkdir(exist_ok=True)
    fig.savefig("docs/damper.png", dpi=150)


if __name__ == "__main__":
    main()
