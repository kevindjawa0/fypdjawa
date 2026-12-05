"data cleaning"

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import sys
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT = Path(r"D:\UNDERGRADUATE THESIS")
INPUT_DIR = PROJECT / "Data" / "RAW"
OUTPUT_DIR = PROJECT / "Data" / "CLEANING" / "Data_Cleaning"
TIME_COLUMN = "time_s"
ALTITUDE_COLUMN = "hbaroc_1_m"
START_ALTITUDE_M = 1000.0
WHOLE_SECOND_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Source:
    path: Path
    member: str | None = None
    inner_zip: str | None = None

    @property
    def label(self):
        return " / ".join(str(p) for p in (self.path, self.inner_zip, self.member) if p)

    @property
    def name(self):
        return PurePosixPath((self.member or self.path.name).replace("\\", "/")).name


def discover_sources(folder: Path):
    sources, issues = [], []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            sources.append(Source(path))
        elif path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    members = [m for m in archive.infolist() if not m.is_dir()]
                    names = [m.filename for m in members]
                    if len(names) != len(set(names)):
                        raise ValueError("Duplicate ZIP member names require manual review")
                    for member in sorted(members, key=lambda m: m.filename):
                        if member.filename.lower().endswith(".csv"):
                            sources.append(Source(path, member.filename))
                        elif member.filename.lower().endswith(".zip"):
                            try:
                                with zipfile.ZipFile(BytesIO(archive.read(member))) as inner:
                                    entries = [m.filename for m in inner.infolist() if not m.is_dir()]
                                    if len(entries) != len(set(entries)):
                                        raise ValueError("Duplicate nested ZIP member names")
                                    for entry in sorted(entries):
                                        if entry.lower().endswith(".csv"):
                                            sources.append(Source(path, entry, member.filename))
                                        elif entry.lower().endswith(".zip"):
                                            raise ValueError("More than one nested ZIP level is unsupported")
                            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                                issues.append({"source": f"{path} / {member.filename}", "error": str(exc)})
            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                issues.append({"source": str(path), "error": str(exc)})
    return sources, issues


@contextmanager
def open_source(source: Source):
    if source.member is None:
        with source.path.open("rb") as stream:
            yield stream
    else:
        with zipfile.ZipFile(source.path) as archive:
            if source.inner_zip is None:
                with archive.open(source.member) as stream:
                    yield stream
            else:
                with zipfile.ZipFile(BytesIO(archive.read(source.inner_zip))) as inner:
                    with inner.open(source.member) as stream:
                        yield stream


def read_flight(stream):
    # Inspect before pandas can silently rename duplicate/unnamed headers.
    payload = stream.read()
    header = next(csv.reader(payload.decode("utf-8-sig").splitlines()), None)
    if not header or any(not name for name in header) or len(header) != len(set(header)):
        raise ValueError("Empty, unnamed or duplicate CSV header")
    frame = pd.read_csv(BytesIO(payload), dtype=str, na_filter=False,
                        skip_blank_lines=False, encoding="utf-8-sig")
    if list(frame.columns) != header or frame.empty:
        raise ValueError("Empty data or header could not be preserved")
    if TIME_COLUMN not in frame:
        raise ValueError(f"Missing column: {TIME_COLUMN}")
    time = pd.to_numeric(frame[TIME_COLUMN], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError("time_s must be finite and strictly increasing; rows were not reordered")
    return frame


def select_whole_second_rows(frame):
    time = pd.to_numeric(frame[TIME_COLUMN], errors="raise").to_numpy(dtype=float)
    rounded = np.rint(time)
    keep = np.isclose(time, rounded, rtol=0.0, atol=WHOLE_SECOND_TOLERANCE)
    selected = frame.loc[keep].copy().reset_index(drop=True)
    selected[TIME_COLUMN] = [str(int(t)) for t in rounded[keep]]
    if len(selected) < 2:
        raise ValueError("Fewer than two whole-second observations")
    if (np.diff(rounded[keep]) <= 0).any():
        raise ValueError("Whole-second rounding would produce duplicate timestamps")
    return selected


def handle_missing_values(frame):
    result = frame.copy()
    time = pd.to_numeric(frame[TIME_COLUMN], errors="raise").to_numpy(dtype=float)
    recognized = recognize_missing(frame)
    reports = []
    for column in frame:
        series = recognized[column]
        numeric = pd.to_numeric(series, errors="coerce")
        invalid = numeric.notna() & ~np.isfinite(numeric)
        if invalid.any():
            raise ValueError(f"Nonfinite numeric values in {column}; manual review required")
        count = int(numeric.nunique(dropna=True))
        before = int(series.isna().sum())
        missing = series.isna()
        filled_count = 0
        if column == TIME_COLUMN:
            method = "time_reference_unchanged"
        elif series.notna().any() and not numeric.notna().any():
            method = "non_numeric_left_unchanged"
        elif count == 0:
            method = "all_missing_left_unchanged"
        elif (series.notna() & numeric.isna()).any():
            raise ValueError(f"Mixed numeric and nonnumeric values in {column}; manual review required")
        elif count <= 2:
            method = "previous_value_fill"
            filled = series.ffill()
            use = missing & filled.notna()
            result.loc[use, column] = filled.loc[use]
            filled_count = int(use.sum())
        else:
            method = "linear_interpolation_by_time_s"
            filled = pd.Series(numeric.to_numpy(dtype=float), index=time).interpolate(
                method="index", limit_area="inside")
            filled = pd.Series(filled.to_numpy(), index=frame.index)
            use = missing & filled.notna()
            result.loc[use, column] = filled.loc[use].map(str)
            filled_count = int(use.sum())
        after = before - filled_count
        reports.append({"column": column, "method": method,
                        "unique_numeric_values": count, "nan_before": before,
                        "nan_filled": before - after, "nan_remaining": after})
    return result, reports


def recognize_missing(frame):
    # Match pandas' default NA recognition without altering observed field text.
    return pd.read_csv(BytesIO(frame.to_csv(index=False).encode("utf-8")),
                       dtype=str, keep_default_na=True, skip_blank_lines=False)


def find_cut_points(recorded, threshold=START_ALTITUDE_M):
    if not np.isfinite(threshold):
        raise ValueError("Altitude threshold must be finite")
    missing = {ALTITUDE_COLUMN, "wow"}.difference(recorded.columns)
    if missing:
        raise ValueError("Missing selection columns: " + ", ".join(sorted(missing)))
    height = pd.to_numeric(recorded[ALTITUDE_COLUMN], errors="coerce").to_numpy(dtype=float)
    wow = pd.to_numeric(recorded["wow"], errors="coerce").to_numpy(dtype=float)
    landings = np.flatnonzero((wow[:-1] == 1) & (wow[1:] == 0)) + 1
    if not len(landings):
        raise ValueError("No recorded adjacent WOW 1 -> 0 touchdown transition")
    end = int(landings[-1])
    if np.isfinite(height[end]) and height[end] > threshold:
        raise ValueError("Final ground-row altitude exceeds threshold")
    anchors = np.flatnonzero(np.isfinite(height[:end]) & (height[:end] >= threshold))
    if not len(anchors):
        raise ValueError("No recorded altitude boundary before final touchdown")
    anchor = int(anchors[-1])
    start = anchor
    if height[anchor] != threshold:
        below = np.flatnonzero(np.isfinite(height[anchor + 1:end]) &
                               (height[anchor + 1:end] <= threshold))
        if not len(below):
            raise ValueError("No recorded below-threshold sample before touchdown")
        start = anchor + 1 + int(below[0])
    if start >= end or np.any(height[start:end + 1] > threshold):
        raise ValueError("Invalid retained altitude window")
    if start > end - 1:
        raise ValueError("Window does not retain both terminal WOW records")
    return start, end


def write_csv(frame, destination):
    with destination.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False, na_rep="NaN")


def unique_name(source, used):
    stem = Path(source.name).stem
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .") or "flight"
    if stem.lower().endswith("_1hz"):
        stem = stem[:-4]
    base, number = stem, 1
    while (stem + "_1hz.csv").casefold() in used:
        number += 1
        stem = f"{base}__{number}"
    name = stem + "_1hz.csv"
    used.add(name.casefold())
    return name


def run(input_dir, output_dir, threshold=START_ALTITUDE_M):
    started = perf_counter()
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")
    if output_dir == input_dir or output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise ValueError("Input and output folders must not overlap")
    if not np.isfinite(threshold):
        raise ValueError("Altitude threshold must be finite")
    print(f"Input: {input_dir}\nScanning CSV and ZIP files ...", flush=True)
    sources, issues = discover_sources(input_dir)
    if not sources and not issues:
        raise FileNotFoundError("No CSVs found, including inside ZIPs")
    folder = output_dir / datetime.now(timezone.utc).strftime("Run_%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True, exist_ok=False)
    stages = [folder / name for name in ("01_1Hz", "02_Missing_Handled", "03_Analysis_Window")]
    for stage in stages:
        stage.mkdir()
    print(f"CSV sources found: {len(sources)}\nOutput: {folder}", flush=True)
    for issue in issues:
        tqdm.write(f"ARCHIVE ERROR: {issue['source']}: {issue['error']}")
    fields = ["source", "status", "stage", "error", "raw_rows", "one_hz_rows",
              "window_rows", "nan_before", "nan_filled", "nan_remaining",
              "window_nan_remaining", "start_time_s", "end_time_s", "duration_s",
              "first_altitude_m", "output_filename"]
    column_fields = ["source", "column", "method", "unique_numeric_values",
                     "nan_before", "nan_filled", "nan_remaining"]
    used, completed, flagged = set(), 0, 0
    with (folder / "File_Summary.csv").open("x", newline="", encoding="utf-8") as file_log, \
            (folder / "Missing_Value_Summary.csv").open("x", newline="", encoding="utf-8") as column_log:
        writer = csv.DictWriter(file_log, fieldnames=fields)
        columns = csv.DictWriter(column_log, fieldnames=column_fields)
        writer.writeheader()
        columns.writeheader()
        for source in tqdm(sources, desc="Preparing flights", unit="flight", file=sys.stdout):
            row = dict.fromkeys(fields, "")
            row.update(source=source.label, status="flagged", stage="reading")
            try:
                before = source.path.stat()
                with open_source(source) as stream:
                    raw = read_flight(stream)
                after = source.path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError("Source changed while being read")
                row["raw_rows"] = len(raw)
                name = unique_name(source, used)
                row["stage"] = "whole_second_selection"
                one_hz = select_whole_second_rows(raw)
                row["one_hz_rows"] = len(one_hz)
                write_csv(one_hz, stages[0] / name)
                row["stage"] = "missing_value_handling"
                filled, details = handle_missing_values(one_hz)
                columns.writerows({"source": source.label, **entry} for entry in details)
                for metric in ("nan_before", "nan_filled", "nan_remaining"):
                    row[metric] = sum(entry[metric] for entry in details)
                write_csv(filled, stages[1] / name)
                row["stage"] = "window_cutting"
                start, end = find_cut_points(one_hz, threshold)
                window = filled.iloc[start:end + 1].copy()
                if (pd.to_numeric(window[ALTITUDE_COLUMN], errors="coerce") > threshold).any():
                    raise ValueError("Filled altitude window exceeds threshold")
                destination = name[:-4] + "_1000m_CUT.csv" if threshold == 1000 else name[:-4] + "_CUT.csv"
                write_csv(window, stages[2] / destination)
                remaining = int(recognize_missing(window).isna().sum().sum())
                row.update(status="success", stage="complete", window_rows=len(window),
                           window_nan_remaining=remaining, start_time_s=window.iloc[0][TIME_COLUMN],
                           end_time_s=window.iloc[-1][TIME_COLUMN],
                           duration_s=float(window.iloc[-1][TIME_COLUMN]) - float(window.iloc[0][TIME_COLUMN]),
                           first_altitude_m=window.iloc[0][ALTITUDE_COLUMN], output_filename=destination)
                completed += 1
                if row["nan_remaining"] or remaining:
                    tqdm.write(f"MISSING REMAIN: {source.name}: {row['nan_remaining']} full-flight, {remaining} in window")
            except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, pd.errors.ParserError) as exc:
                row["error"] = str(exc)
                flagged += 1
                tqdm.write(f"FLAGGED: {source.label} ({row['stage']}): {exc}")
            writer.writerow(row)
            file_log.flush()
            column_log.flush()
    summary = {"input_folder": str(input_dir), "output_folder": str(folder),
               "sources_found": len(sources), "successful_windows": completed,
               "flagged_sources": flagged, "archive_issues": issues,
               "start_altitude_m": threshold, "boundary_interpolation": False,
               "boundary_signals": "recorded, unfilled altitude and WOW",
               "missing_value_rule": "<=2 numeric levels: forward fill; otherwise internal time-linear interpolation",
               "maximum_interpolation_gap_s": None,
               "later_thesis_quality_screens_applied": False,
               "elapsed_seconds": round(perf_counter() - started, 2)}
    with (folder / "Run_Summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(f"Finished: {completed} windows; {flagged} flagged; {len(issues)} archive issues.")
    print(f"Elapsed: {summary['elapsed_seconds']} s\nOutput folder: {folder}")
    return 1 if flagged or issues else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--start-altitude", type=float, default=START_ALTITUDE_M)
    args = parser.parse_args(argv)
    try:
        return run(args.input_dir, args.output_dir, args.start_altitude)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
