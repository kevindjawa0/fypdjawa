"""Run separate Python FDApy/PACE analyses on eight cleaned QAR parameters by default."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter
import warnings

try:
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from tqdm import tqdm
    from pace_model import FVE_TARGET, SUPPORTED_FDAPY, fit_and_score, occupied_bins
    from fpca_plots import flap_diagnostics, save_plots
except ImportError as exc:
    raise SystemExit(f"Missing or incompatible package: {exc}. Install src/fpca/requirements.txt first.") from exc

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT / "Data" / "CLEANING" / "Cleaned_CSV"
DEFAULT_OUTPUT = PROJECT / "Data" / "CLEANING" / "FPCA update"
PARAMETERS = ("az_mps2", "gs_mps", "hdot_2_mps", "theta_rad", "phi_rad", "rud_rad", "flap_te_pos", "n11_rpm")
DEFAULT_PARAMETERS = PARAMETERS
METADATA = ("flight_id", "flight_filename", "landing_duration_s")


@dataclass
class Flight:
    id: str
    filename: str
    duration: float
    curves: dict[str, tuple[np.ndarray, np.ndarray]]


def read_flight(path, audit, grid_size, min_observations, parameters):
    """Filter nonfinite time/value pairs independently without changing row order."""
    required = {"time_s", "wow", *parameters}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        duplicate = sorted(c for c, n in Counter(header).items() if c in required and n > 1)
        if duplicate:
            raise ValueError("Duplicate required column(s): " + ", ".join(duplicate))
        stream.seek(0)
        frame = pd.read_csv(stream, usecols=lambda c: c in required)
    audit["input_rows"] = len(frame)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(sorted(missing)))
    if len(frame) < 2:
        raise ValueError("Fewer than two rows")
    t = pd.to_numeric(frame["time_s"], errors="coerce").to_numpy(dtype=float)
    wow = pd.to_numeric(frame["wow"], errors="coerce").to_numpy(dtype=float)
    finite_time = np.isfinite(t)
    audit["invalid_time_rows"] = int((~finite_time).sum())
    raw = {p: pd.to_numeric(frame[p], errors="coerce").to_numpy(dtype=float) for p in parameters}
    for p, y in raw.items():
        audit[f"{p}_invalid_values"] = int((~np.isfinite(y)).sum())
        audit[f"{p}_invalid_pairs"] = int((~(finite_time & np.isfinite(y))).sum())
    if not finite_time[[0, -1]].all() or np.any(np.diff(t[finite_time]) <= 0):
        raise ValueError("time_s must have finite endpoints and strictly increasing valid timestamps")
    if tuple(wow[-2:]) != (1, 0):
        raise ValueError("Final WOW rows do not verify touchdown (expected 1, 0)")
    duration = float(t[-1] - t[0])
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Nonpositive or invalid landing duration")
    progress = (t - t[0]) / duration
    audit["landing_duration_s"] = duration
    curves, reasons = {}, []
    for p, y in raw.items():
        good = finite_time & np.isfinite(y)
        a, b = progress[good], y[good]
        audit[f"{p}_valid_pairs"] = len(a)
        if len(a) < min_observations:
            reasons.append(f"{p}: {len(a)} valid observations (minimum {min_observations})")
        elif np.unique(occupied_bins(a, grid_size)).size < 2:
            reasons.append(f"{p}: valid observations cover fewer than two fitting bins")
        curves[p] = (a, b)
    if reasons:
        raise ValueError("; ".join(reasons))
    return Flight(path.stem, path.name, duration, curves)


def load_flights(paths, grid_size, min_observations, parameters):
    flights, rows = [], []
    duplicates = Counter(p.stem.casefold() for p in paths)
    for i, path in enumerate(tqdm(paths, desc="Loading flights", unit="CSV"), 1):
        audit = dict(flight_id=path.stem, flight_filename=path.name, status="used", reason="")
        try:
            if duplicates[path.stem.casefold()] > 1 or not path.stem.strip():
                raise ValueError("Missing or duplicate flight ID")
            flights.append(read_flight(path, audit, grid_size, min_observations, parameters))
        except (ValueError, OSError) as exc:
            audit.update(status="excluded", reason=str(exc))
            tqdm.write(f"Excluded {path.name}: {exc}")
        rows.append(audit)
        if i % 500 == 0:
            tqdm.write(f"Loading flights: {i:,} / {len(paths):,}")
    return flights, pd.DataFrame(rows)


def summarize_fit(parameter, fit, flights, curves, folder):
    ids = [f.id for f in flights]
    rmse, residual_rows, flap_spans, flap_rows = [], [], [], []
    sum_squared = sum_abs = 0.0
    observations = 0
    for i, ((t, y), f) in enumerate(zip(curves, flights, strict=True)):
        fitted = np.interp(t, fit.grid, fit.reconstructed[i])
        residual = fitted - y
        rss = float(np.dot(residual, residual))
        abs_err = float(np.abs(residual).sum())
        value = float(np.sqrt(rss / len(y)))
        rmse.append(value)
        sum_squared += rss
        sum_abs += abs_err
        observations += len(y)
        residual_rows.append(dict(parameter=parameter, flight_id=f.id, valid_observations=len(y),
                                  RMSE=value, MAE=abs_err / len(y)))
        if parameter == "flap_te_pos":
            spans = flap_diagnostics(t, y, fitted, f.duration)
            flap_spans.append(spans)
            for kind, a, b, good in spans:
                flap_rows.append(dict(flight_id=f.id, segment=kind, start_progress=t[a],
                                      end_progress=t[b], passed_screen=good))
    pd.DataFrame(residual_rows).to_csv(folder / "Reconstruction_Errors.csv", index=False)
    flap_note = ""
    if parameter == "flap_te_pos":
        pd.DataFrame(flap_rows, columns=["flight_id", "segment", "start_progress", "end_progress",
                                         "passed_screen"]).to_csv(folder / "Flap_Reconstruction_Check.csv", index=False)
        flap_note = "; ".join(
            f"{sum(r['passed_screen'] for r in flap_rows if r['segment']==kind)} / "
            f"{sum(r['segment']==kind for r in flap_rows)} {kind} segments passed"
            for kind in ("plateau", "transition"))
    save_plots(folder, parameter, fit, curves, ids, rmse, flap_spans)
    return dict(parameter=parameter, flights_analyzed=len(flights), valid_observations=observations,
                retained_fpcs=fit.retained, retained_cumulative_pct=float(100*fit.cumulative[fit.retained-1]),
                first_three_cumulative_pct=float(100*fit.cumulative[min(2, len(fit.cumulative)-1)]),
                RMSE=float(np.sqrt(sum_squared/observations)), MAE=sum_abs/observations,
                median_flight_RMSE=float(np.median(rmse)), fit_representation=fit.fit_representation,
                minimum_joint_bin_flights=fit.min_covariance_pair_count, noise_variance=fit.noise_variance,
                noise_floor=fit.noise_floor, pace_max_abs_check_error=fit.pace_max_abs_check_error,
                flap_diagnostic=flap_note)


def write_validation(folder, args, manifest, analyses, status, elapsed, message=""):
    used = manifest["status"].eq("used")
    exclusions = manifest.loc[~used, "reason"].value_counts()
    lines = ["# Python PACE FPCA validation", "", f"**Status: {status}**", "",
             f"- Source: {args.input_dir}",
             f"- CSV files found: {len(manifest):,}",
             f"- Flights passing all input checks: {used.sum():,}",
             f"- Excluded flights: {len(manifest)-used.sum():,}",
             f"- Selected parameters: {', '.join(args.parameters)}",
             f"- Parameters successfully processed: {len(analyses)}/{len(args.parameters)}",
             f"- Elapsed: {elapsed:.1f} seconds",
             "- See FPCA_Input_Manifest.csv and FPCA_Excluded_Flights.csv for exact filenames and reasons.",
             ""]
    if message:
        lines.extend([message, ""])
    if exclusions.size:
        lines.extend(["## Exclusion reasons", ""])
        lines.extend(f"- {count}: {reason}" for reason, count in exclusions.items())
        lines.append("")
    lines.extend(["## Method and checks", "",
                  f"- FDApy {version('FDApy')}; covariance UFPCA with normalize=False.",
                  "- Time normalized with each flight's original endpoints. Invalid observation pairs omitted, not filled.",
                  f"- Fit only: nearest-node bin means on {args.grid_size} nodes, with local-linear mean and covariance "
                  f"bandwidths {args.mean_bandwidth:g} and {args.cov_bandwidth:g}. FDApy smooths off-diagonal covariance.",
                  "- PACE score input: every valid recorded sample on its observed timestamp. Model mean and eigenfunctions "
                  "are evaluated there, not the observations on the fitting grid.",
                  "- Actual scoring call: UFPCA.transform(observed, method='PACE', method_smoothing=None). "
                  "Compared with the conditional-expectation equation for three flights per fitted parameter.",
                  "- FVE denominator: sum of the full nonnegative FDApy covariance eigenspectrum. "
                  "Model FVE is not the same as reconstruction accuracy at the recorded samples.",
                  "- Reconstruction errors are in original channel units, evaluated at valid observed timestamps "
                  "on the fitted cohort. They are not held-out prediction errors.",
                  ""])
    if status == "COMPLETE":
        lines.extend([f"- Flights successfully scored for all selected parameters: {used.sum():,}.",
                      "- All combined scores are finite.",
                      "- Score flight IDs and row order match the input manifest.",
                      f"- Each fit reaches at least {100 * FVE_TARGET:g}% of estimated functional variance.", ""])
    lines.extend(["## Input observation audit", "",
                  "Missing, nonnumeric and infinite values count as invalid. A pair can be invalid "
                  "because of its time or its measurement.", "",
                  "| Parameter | Invalid pairs in used flights | Valid pairs in used flights |",
                  "|---|---:|---:|"])
    for p in args.parameters:
        invalid = manifest.loc[used].get(f"{p}_invalid_pairs", pd.Series(dtype=float)).sum()
        valid = manifest.loc[used].get(f"{p}_valid_pairs", pd.Series(dtype=float)).sum()
        lines.append(f"| {p} | {int(invalid):,} | {int(valid):,} |")
    if analyses:
        lines.extend(["", "## FVE and in-sample reconstruction error", "",
                      "| Parameter | Flights | Retained | Retained FVE | First 3 FVE | RMSE | MAE |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for r in analyses:
            lines.append(f"| {r['parameter']} | {r['flights_analyzed']:,} | {r['retained_fpcs']} | "
                         f"{r['retained_cumulative_pct']:.4f}% | {r['first_three_cumulative_pct']:.4f}% | "
                         f"{r['RMSE']:.6g} | {r['MAE']:.6g} |")
        flap = next((r for r in analyses if r["parameter"] == "flap_te_pos"), None)
        if flap:
            lines.extend(["", f"Flap reconstruction screen: {flap['flap_diagnostic']}.",
                          "A plateau is an observed run of at least 5 s within a 5-unit range. "
                          "Its reconstructed median must be within 5 units and its range at most 10 units.",
                          "A transition is at least two consecutive same-direction steps of at least 8 units "
                          "with a net change of at least 75 units. The reconstruction must preserve 80-120% "
                          "of its signed change over that same window. Gaps above 2 s break both checks.",
                          "These are descriptive checks in recorded flap units, not a cockpit setting conversion."])
    lines.extend(["", "No source CSV was modified. No score standardization or clustering was performed."])
    (folder / "FPCA_Validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    start = perf_counter()
    if version("FDApy") != SUPPORTED_FDAPY:
        raise ValueError(f"Use FDApy=={SUPPORTED_FDAPY} from requirements.txt")
    args.input_dir = args.input_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    protected = (args.input_dir, PROJECT / "Data" / "FPCA", DEFAULT_OUTPUT.parent / "FPCA New")
    if any(output.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("The output must be outside the cleaned input and previous R FPCA folders")
    paths = sorted((p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv"),
                   key=lambda p: p.name.casefold())
    if not paths:
        raise ValueError(f"No CSV files in {args.input_dir}")
    print(f"Found {len(paths):,} CSV files in {args.input_dir}", flush=True)
    print(f"Selected parameters: {', '.join(args.parameters)}", flush=True)
    folder = output / datetime.now(timezone.utc).strftime("Run_%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True)
    print(f"Output: {folder}", flush=True)
    flights, manifest = load_flights(paths, args.grid_size, args.min_observations, args.parameters)
    manifest.to_csv(folder / "FPCA_Input_Manifest.csv", index=False)
    manifest.loc[manifest["status"].eq("excluded")].to_csv(folder / "FPCA_Excluded_Flights.csv", index=False)
    print(f"Input checks passed: {len(flights):,}; excluded: {len(paths)-len(flights):,}", flush=True)
    for p in args.parameters:
        invalid = manifest.get(f"{p}_invalid_values", pd.Series(dtype=int)).dropna()
        print(f"{p}: {int(invalid.sum()):,} missing or invalid values in "
              f"{int(invalid.gt(0).sum()):,} of {len(invalid):,} checked flights (see input manifest).", flush=True)
    analyses, summary_rows, notices = [], [], []
    parameter = "input validation"
    try:
        if len(flights) < 3:
            raise ValueError("At least three common valid flights are required")
        if args.validate_only:
            write_validation(folder, args, manifest, analyses, "INPUT CHECK ONLY", perf_counter()-start)
            return folder
        ids = [f.id for f in flights]
        combined = pd.DataFrame([(f.id, f.filename, f.duration) for f in flights], columns=METADATA)
        expected = manifest.loc[manifest.status.eq("used"), "flight_id"].tolist()
        if ids != expected or not combined.flight_id.is_unique:
            raise ValueError("Invalid common flight order or duplicate IDs")
        for i, parameter in enumerate(args.parameters, 1):
            print(f"\n[{i}/{len(args.parameters)}] Processing {parameter} ...", flush=True)
            curves = [f.curves[parameter] for f in flights]
            # Avoid multithread overhead from thousands of per-flight PACE inversions.
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1, user_api="blas"):
                warnings.simplefilter("always")
                fit = fit_and_score(curves, ids, args.grid_size, args.mean_bandwidth, args.cov_bandwidth)
            for message, count in Counter(str(w.message) for w in caught).items():
                notices.append(dict(parameter=parameter, warning=message, count=count))
                print(f"  FDApy warning ({count}): {message}", flush=True)
            if fit.scores.shape != (len(ids), fit.retained) or fit.cumulative[fit.retained-1] < FVE_TARGET:
                raise ValueError(f"Score-row count or {100 * FVE_TARGET:g}% FVE check failed")
            target = folder / parameter
            target.mkdir()
            print("  Saving scores and plots ...", flush=True)
            cols = [f"{parameter}_FPC{j}" for j in range(1, fit.retained+1)]
            scores = pd.DataFrame(fit.scores, columns=cols, index=pd.Index(ids, name="flight_id"))
            if scores.index.tolist() != combined["flight_id"].tolist():
                raise ValueError("Parameter score IDs differ from the common flight order")
            combined = combined.join(scores, on="flight_id", validate="one_to_one")
            scores.to_csv(target / "FPC_Scores.csv")
            analyses.append(summarize_fit(parameter, fit, flights, curves, target))
            stats = analyses[-1]
            for j, (value, share, cumulative) in enumerate(zip(fit.eigenvalues, fit.fraction, fit.cumulative), 1):
                summary_rows.append(dict(parameter=parameter, flights_analyzed=len(ids), retained_fpcs=fit.retained,
                                         component=j, retained=j <= fit.retained, eigenvalue=value,
                                         explained_variance_pct=100*share, cumulative_explained_variance_pct=100*cumulative,
                                         first_three_cumulative_pct=stats["first_three_cumulative_pct"],
                                         retained_cumulative_pct=stats["retained_cumulative_pct"]))
            print(f"  Completed {parameter}: {fit.retained} FPCs, "
                  f"{stats['retained_cumulative_pct']:.3f}% FVE", flush=True)
        if combined.flight_id.tolist() != ids or not np.isfinite(combined.iloc[:, len(METADATA):]).all().all():
            raise ValueError("Final combined scores are nonfinite or reordered")
        pd.DataFrame(summary_rows).to_csv(folder / "FPCA_Summary.csv", index=False)
        pd.DataFrame(analyses).to_csv(folder / "FPCA_Model_Diagnostics.csv", index=False)
        pd.DataFrame(notices, columns=["parameter", "warning", "count"]).to_csv(folder / "FPCA_Warnings.csv", index=False)
        combined.to_csv(folder / "FPCA_Combined_Scores.csv", index=False)
        write_validation(folder, args, manifest, analyses, "COMPLETE", perf_counter()-start)
    except Exception as exc:
        write_validation(folder, args, manifest, analyses, "FAILED", perf_counter()-start,
                         f"Failed at {parameter}: {exc}")
        raise RuntimeError(f"{parameter}: {exc}. Partial results and validation: {folder}") from exc
    finally:
        print(f"\nElapsed: {perf_counter()-start:.1f} s\nOutput folder: {folder}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--grid-size", type=int, default=51)
    parser.add_argument("--mean-bandwidth", type=float, default=0.05)
    parser.add_argument("--cov-bandwidth", type=float, default=0.10)
    parser.add_argument("--min-observations", type=int, default=10)
    parser.add_argument("--parameters", nargs="+", choices=PARAMETERS, default=DEFAULT_PARAMETERS,
                        help="Parameters to fit separately (default: all eight)")
    parser.add_argument("--validate-only", action="store_true", help="Audit input and IDs without fitting")
    args = parser.parse_args()
    if len(set(args.parameters)) != len(args.parameters):
        parser.error("List each parameter at most once.")
    if (not 21 <= args.grid_size <= 201 or args.min_observations < 3
            or not all(0 < x <= 1 for x in (args.mean_bandwidth, args.cov_bandwidth))):
        parser.error("Use 21-201 grid nodes, at least 3 observations, and bandwidths in (0, 1].")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"FPCA error: {exc}") from exc


if __name__ == "__main__":
    main()
