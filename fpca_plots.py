"""Reconstruction diagnostics and PNGs for the Python FPCA run."""

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pace_model import FVE_TARGET

BLUE = "#246CA7"
ORANGE = "#BA4C25"
UNITS = {
    "az_mps2": "Vertical acceleration (m/s^2)", "gs_mps": "Groundspeed (m/s)",
    "hdot_2_mps": "Vertical speed (m/s)", "theta_rad": "Pitch (rad)",
    "phi_rad": "Roll (rad)", "rud_rad": "Rudder (rad)",
    "flap_te_pos": "Flap position (recorded units)",
    "n11_rpm": "Engine 1 N1 fan speed (% of reference RPM)",
}


def _runs(mask):
    edges = np.diff(np.r_[0, mask, 0].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def flap_diagnostics(t, original, fitted, duration_s):
    """Check observed stable levels and sustained changes, not flap detents."""
    dt = np.diff(t) * duration_s
    dy = np.diff(original)
    continuous = dt <= 2 + 1e-8
    spans = []
    for a, b in _runs(continuous & (np.abs(dy) <= 5)):
        raw, rec = original[a:b + 1], fitted[a:b + 1]
        if (t[b] - t[a]) * duration_s >= 5 - 1e-8 and np.ptp(raw) <= 5:
            good = abs(np.median(rec) - np.median(raw)) <= 5 and np.ptp(rec) <= 10
            spans.append(("plateau", a, b, bool(good)))
    for sign in (1, -1):
        for a, b in _runs(continuous & (sign * dy >= 8)):
            change = original[b] - original[a]
            if b - a >= 2 and abs(change) >= 75:
                ratio = (fitted[b] - fitted[a]) / change
                spans.append(("transition", a, b, bool(0.8 <= ratio <= 1.2)))
    return spans


def save_plots(folder, parameter, fit, curves, ids, errors, flap_spans):
    def save(fig, name):
        fig.savefig(folder / name, dpi=155, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def panel(title, y, x="Landing progress (0 = start, 1 = touchdown)"):
        fig, ax = plt.subplots(figsize=(8.7, 4.7), layout="constrained")
        ax.set(title=f"{parameter}: {title}", xlabel=x, ylabel=y)
        ax.grid(alpha=0.2)
        return fig, ax

    fig, ax = panel("mean trajectory", UNITS[parameter])
    ax.plot(fit.grid, fit.mean, color=BLUE, linewidth=2)
    save(fig, "Mean_Trajectory.png")
    fig, ax = panel("leading eigenfunctions", "Eigenfunction")
    for i in range(min(3, np.count_nonzero(fit.eigenvalues > 0))):
        label = f"FPC {i+1}" + (" (not retained)" if i >= fit.retained else "")
        ax.plot(fit.grid, fit.eigenfunctions[i], label=label, linewidth=1.8)
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.legend()
    save(fig, "Eigenfunctions.png")
    components = np.arange(1, len(fit.eigenvalues) + 1)
    fig, ax = panel("scree plot", "Variance explained (%)", "FPC")
    ax.bar(components, fit.fraction * 100, color=np.where(components <= fit.retained, BLUE, "#BAC7D0"))
    save(fig, "Scree.png")
    fig, ax = panel("cumulative variance", "Cumulative variance (%)", "FPC")
    ax.plot(components, fit.cumulative * 100, color=BLUE)
    ax.axhline(100 * FVE_TARGET, color="0.5", linewidth=1, label=f"{100 * FVE_TARGET:g}% target")
    ax.scatter(fit.retained, fit.cumulative[fit.retained-1] * 100, color=ORANGE,
               zorder=3, label=f"Retained: {fit.retained}")
    ax.legend(loc="lower right")
    save(fig, "Cumulative_Explained_Variance.png")

    ranks = np.argsort(errors, kind="stable")
    indices = np.unique(ranks[np.round(np.linspace(0.1, 0.9, min(6, len(ids))) * (len(ids)-1)).astype(int)])
    fig, axes = plt.subplots(math.ceil(len(indices)/2), 2, squeeze=False,
                             figsize=(13, 3.1*math.ceil(len(indices)/2)+0.7), layout="constrained")
    for ax, i in zip(axes.flat, indices):
        t, y = curves[i]
        if flap_spans:
            for kind, a, b, _ in flap_spans[i]:
                ax.axvspan(t[a], t[b], color="#81BD9A" if kind == "plateau" else "#F2C879", alpha=.24)
        ax.scatter(t, y, s=6, color=BLUE, alpha=.72, label="Recorded values")
        ax.plot(fit.grid, fit.reconstructed[i], color=ORANGE, linewidth=1.7, label="PACE reconstruction")
        ax.set(title=f"{ids[i]} | RMSE {errors[i]:.4g}", xlim=(0, 1),
               xlabel="Landing progress", ylabel=UNITS[parameter])
        ax.title.set_fontsize(10)
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(indices):]:
        ax.set_axis_off()
    axes.flat[0].legend(fontsize=8)
    subtitle = "\nGreen bands: observed plateaus. Amber bands: observed sustained changes." if flap_spans else ""
    fig.suptitle(f"{parameter}: observed and reconstructed examples{subtitle}", fontsize=14)
    save(fig, "Original_vs_Reconstructed.png")
