"""FDApy covariance fit and PACE scores on recorded, unequal time grids."""

from copy import copy
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
from FDApy.preprocessing import UFPCA
from FDApy.representation import (
    DenseArgvals, DenseFunctionalData, DenseValues,
    IrregularArgvals, IrregularFunctionalData, IrregularValues,
)
from tqdm import tqdm

SUPPORTED_FDAPY = "1.0.3"
FVE_TARGET = 0.95
AXIS = "input_dim_0"


@dataclass
class Fit:
    grid: np.ndarray
    mean: np.ndarray
    eigenvalues: np.ndarray
    eigenfunctions: np.ndarray
    fraction: np.ndarray
    cumulative: np.ndarray
    retained: int
    scores: np.ndarray
    reconstructed: np.ndarray
    noise_variance: float
    noise_floor: float
    pace_max_abs_check_error: float
    min_covariance_pair_count: int
    fit_representation: str


def occupied_bins(t, grid_size):
    """Assign observed normalized times to their nearest regular grid node."""
    return np.floor(t * (grid_size - 1) + 0.5).astype(int).clip(0, grid_size - 1)


def _bin_observations(curves, grid):
    """Use every valid value in a bin average; empty bins remain unobserved."""
    args, values = {}, {}
    mask = np.zeros((len(curves), len(grid)), dtype=np.int32)
    for i, (t, y) in enumerate(curves):
        bins = occupied_bins(t, len(grid))
        counts = np.bincount(bins, minlength=len(grid))
        totals = np.bincount(bins, weights=y, minlength=len(grid))
        present = counts > 0
        mask[i, present] = 1
        args[i] = DenseArgvals({AXIS: grid[present]})
        values[i] = totals[present] / counts[present]
    if mask.all():
        data = DenseFunctionalData(DenseArgvals({AXIS: grid}), DenseValues(np.vstack(list(values.values()))))
        return data, len(curves)
    pair_count = int((mask.T @ mask).min())
    # FDApy's LP covariance would otherwise treat an unsupported grid pair
    # as zero. Do not fit on such a surface or fill any observations.
    if pair_count == 0:
        raise ValueError("Some fitting-grid pairs have no jointly observed flight. "
                         "Check time coverage or rerun with a smaller --grid-size.")
    return IrregularFunctionalData(IrregularArgvals(args), IrregularValues(values)), pair_count


def _pace_score(model, grid, t, y, eigenvalues, phi, retained, floor, verify=False):
    """Call the documented dense PACE path using only this flight's valid samples.

    FDApy 1.0.3's irregular transform interpolates observations to their union
    grid. Its dense transform instead accepts a matching observation/model
    grid. A shallow fitted view supplies model quantities on this flight's
    grid, without changing the fitted model or any measured value.
    """
    args = DenseArgvals({AXIS: t})
    mean = np.interp(t, grid, model.mean.values[0])
    basis = np.vstack([np.interp(t, grid, row) for row in phi])
    covariance = basis.T @ (eigenvalues[:, None] * basis)
    cov_args = DenseArgvals({AXIS: t, "input_dim_1": t})
    view = copy(model)
    # Isolate the pinned version's read-only fitted attributes in this adapter.
    view._mean = DenseFunctionalData(args, DenseValues(mean[None, :]))
    view._eigenfunctions = DenseFunctionalData(args, DenseValues(basis[:retained]))
    view._eigenvalues = eigenvalues[:retained]
    view._covariance = DenseFunctionalData(cov_args, DenseValues(covariance[None, :, :]))
    observed = DenseFunctionalData(args, DenseValues(y[None, :]))
    score = np.asarray(view.transform(observed, method="PACE", method_smoothing=None, tol=floor))[0]
    if score.shape != (retained,) or not np.isfinite(score).all():
        raise ValueError("FDApy returned a non-finite or incorrectly shaped PACE score")
    error = 0.0
    if verify:
        noise = max(float(model._noise_variance), floor)
        expected = eigenvalues[:retained] * (basis[:retained] @ np.linalg.solve(
            covariance + noise * np.eye(len(t)), y - mean))
        error = float(np.max(np.abs(score - expected)))
        if not np.allclose(score, expected, rtol=1e-6, atol=1e-7 * np.sqrt(eigenvalues.sum())):
            raise RuntimeError("FDApy PACE scores did not agree with the conditional-expectation check")
    return score, error


def fit_and_score(curves, ids, grid_size, mean_bandwidth, cov_bandwidth):
    """Fit the full FDApy spectrum and score the smallest set reaching the FVE target."""
    if version("FDApy") != SUPPORTED_FDAPY:
        raise RuntimeError(f"Install FDApy=={SUPPORTED_FDAPY} for the tested PACE adapter.")
    grid = np.linspace(0, 1, grid_size)
    binned, pair_count = _bin_observations(curves, grid)
    model = UFPCA(method="covariance", n_components=None, normalize=False)
    print(f"  Fitting FDApy covariance FPCA on {grid_size} grid points ...", flush=True)
    model.fit(binned, points=DenseArgvals({AXIS: grid}), method_smoothing="LP",
              kwargs_mean={"bandwidth": mean_bandwidth, "degree": 1},
              kwargs_covariance={"bandwidth": cov_bandwidth, "degree": 1})
    eigenvalues = np.asarray(model.eigenvalues)
    phi = np.asarray(model.eigenfunctions.values)
    mean = np.asarray(model.mean.values[0])
    if not all(np.isfinite(a).all() for a in (eigenvalues, phi, mean)):
        raise ValueError("FDApy returned a non-finite mean or covariance eigenspectrum")
    # The pinned library does not guarantee its full spectrum is sorted.
    order = np.argsort(-eigenvalues, kind="stable")
    eigenvalues, phi = eigenvalues[order], phi[order]
    total = float(eigenvalues.sum())
    if eigenvalues.shape != (grid_size,) or not np.isfinite(total) or total <= 0 or np.any(eigenvalues < 0):
        raise ValueError("FDApy did not return a full nonnegative, nonzero covariance spectrum")
    fraction = eigenvalues / total
    cumulative = np.cumsum(fraction)
    retained = int(np.searchsorted(cumulative, FVE_TARGET)) + 1
    noise_variance = float(model._noise_variance)
    if not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("FDApy could not estimate a valid measurement noise variance")
    floor = max(total * 1e-6, 1e-12)
    positive = eigenvalues > 0
    scores = np.empty((len(curves), retained))
    errors = []
    print(f"  Estimating {retained} FPC scores with FDApy PACE ...", flush=True)
    for i, (t, y) in enumerate(tqdm(curves, desc="PACE scoring", unit="flight")):
        verify = i in {0, len(curves) // 2, len(curves) - 1}
        try:
            scores[i], error = _pace_score(model, grid, t, y, eigenvalues[positive],
                                           phi[positive], retained, floor, verify=verify)
        except Exception as exc:
            raise RuntimeError(f"PACE scoring failed for {ids[i]}: {exc}") from exc
        if verify:
            errors.append(error)
    reconstructed = mean + scores @ phi[:retained]
    if not np.isfinite(reconstructed).all():
        raise ValueError("Non-finite reconstructed values")
    return Fit(grid, mean, eigenvalues, phi, fraction, cumulative, retained,
               scores, reconstructed, noise_variance, floor, max(errors), pair_count, type(binned).__name__)
