"""Collective K-means on FPCA scores, with original QAR curve comparisons."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
from time import perf_counter

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import pairwise_distances, silhouette_samples
    from threadpoolctl import threadpool_limits
    from tqdm import tqdm
except ImportError as exc:
    raise SystemExit(f"Missing package: {exc}. Install this script's requirements.txt first.") from exc


PROJECT = Path(__file__).resolve().parents[3]
CLEANING = PROJECT / "Data" / "CLEANING"
SCORES = CLEANING / "FPCA update" / "run 5" / "FPCA_Combined_Scores.csv"
QAR = CLEANING / "Cleaned_CSV"
OUTPUT = CLEANING / "Kmeans update"
PARAMETERS = {
    "az_mps2": "Vertical acceleration (m/s^2)",
    "gs_mps": "Groundspeed (m/s)",
    "hdot_2_mps": "Vertical speed (m/s)",
    "theta_rad": "Pitch (rad)",
    "phi_rad": "Roll (rad)",
    "rud_rad": "Rudder position (rad)",
    "flap_te_pos": "Flap position (recorded units)",
    "n11_rpm": "Engine 1 N1 fan speed (% of reference RPM)",
}
#
CLUSTER_PARAMETERS = ("gs_mps", "flap_te_pos", "n11_rpm")
EXCLUDE_PARAMETERS = set()
KS = tuple(range(2, 9))
TRAJECTORY_KS = (2, 3, 4, 5)
FIGURE_SIZE = (16, 9)
TITLE_FONT_SIZE = 14
TEXT_FONT_SIZE = 12
COLORS = ["#0072B2", "#D55E00", "#009E73", "#AC4988",
          "#A77300", "#6258AD", "#536C7A", "#434343"]


def load_scores(path, *, exclude_parameters=None):
    """Verify IDs and discover consecutive FPC columns in each requested group."""
    if exclude_parameters is None:
        exclude_parameters = EXCLUDE_PARAMETERS
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        if not header or len(set(header)) != len(header):
            raise ValueError("Empty score file or duplicate column names")
        stream.seek(0)
        table = pd.read_csv(stream, dtype={"flight_id": "string", "flight_filename": "string"},
                            float_precision="round_trip")
    if "flight_id" not in table:
        raise ValueError("Score table is missing flight_id")
    ids = table["flight_id"]
    filenames = table.get("flight_filename", ids + ".csv")
    for name, values in (("flight_id", ids), ("flight_filename", filenames)):
        if (values.isna().any() or values.str.strip().eq("").any()
                or values.str.strip().ne(values).any() or values.str.casefold().duplicated().any()):
            raise ValueError(f"Missing, padded or duplicate {name} in score table")
    if any(Path(name).name != name or any(c in name for c in "/\\:") or
           Path(name).suffix.lower() != ".csv" for name in filenames):
        raise ValueError("flight_filename must contain CSV basenames only")
    groups = {}
    for parameter in PARAMETERS:
        pattern = re.compile(re.escape(parameter) + r"_FPC([1-9]\d*)")
        entries = sorted((int(m[1]), c) for c in table.columns if (m := pattern.fullmatch(c)))
        if not entries or [i for i, _ in entries] != list(range(1, len(entries) + 1)):
            raise ValueError(f"Missing or nonconsecutive FPC columns for {parameter}")
        groups[parameter] = [c for _, c in entries]
    columns = [c for cols in groups.values() for c in cols]
    unknown = [c for c in table if "_FPC" in c and c not in columns]
    if unknown:
        raise ValueError(f"Unexpected FPC columns: {', '.join(unknown)}")
    invalid_exclusions = exclude_parameters - groups.keys()
    if invalid_exclusions:
        raise ValueError(f"Unknown excluded parameter groups: {', '.join(sorted(invalid_exclusions))}")
    groups = {p: cols for p, cols in groups.items() if p not in exclude_parameters}
    if not groups:
        raise ValueError("At least one parameter group must remain for clustering")
    columns = [c for cols in groups.values() for c in cols]
    scores = table[columns].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(scores.to_numpy(dtype=float))
    if bad.any():
        samples = [f"{ids.iloc[i]} / {columns[j]}" for i, j in np.argwhere(bad)[:5]]
        raise ValueError(f"{bad.sum()} missing, nonnumeric or infinite scores: {', '.join(samples)}")
    if len(scores) <= max(KS) or len(scores.drop_duplicates()) < max(KS):
        raise ValueError(f"Need more than {max(KS)} flights and at least {max(KS)} distinct score vectors")
    row_map = pd.DataFrame({"matrix_row_1_based": np.arange(1, len(ids) + 1),
                            "flight_id": ids, "flight_filename": filenames})
    return scores, row_map, groups


def balance_scores(scores, groups):
    """Apply Method A unless the input already has the required moments."""
    sizes = np.array([len(cols) for cols in groups.values() for _ in cols])
    x = scores.to_numpy(dtype=float)
    divisor = np.sqrt(sizes)
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    if np.any(sd <= 0) or not np.isfinite(sd).all():
        raise ValueError("A score column has zero or invalid variance")
    centered = np.allclose(mean, 0, atol=1e-5, rtol=0)
    sample_sd = x.std(axis=0, ddof=1)

    def matches(target):
        return centered and any(np.allclose(s, target, rtol=1e-3, atol=1e-6) for s in (sd, sample_sd))

    if matches(1 / divisor):
        balanced = x.copy()
        mode = "Already balanced by moment check; values unchanged."
    elif matches(1):
        balanced = x / divisor
        mode = "Already Z-scored by moment check; applied only the group divisor."
    else:
        balanced = ((x - mean) / sd) / divisor
        mode = "Applied Method A: population Z-score, then divided by sqrt(group size)."
    if not np.isfinite(balanced).all():
        raise ValueError("Nonfinite values after balancing")
    matrix = pd.DataFrame(balanced, columns=scores.columns)
    factors = pd.DataFrame({
        "feature": scores.columns,
        "parameter_group": [g for g, cols in groups.items() for _ in cols],
        "group_size": sizes, "group_divisor": divisor,
        "input_mean": mean, "input_population_sd": sd,
        "output_population_sd": balanced.std(axis=0, ddof=0),
    })
    return matrix, factors, mode


def fit_models(matrix, row_map, factors):
    """Fit in the full feature space and reuse its Euclidean distances."""
    x = matrix.to_numpy()
    models = {}
    for k in tqdm(KS, desc="K-means", unit="K"):
        tqdm.write(f"Fitting K = {k} ...")
        fit = KMeans(n_clusters=k, random_state=42, n_init=50, max_iter=300, algorithm="lloyd").fit(x)
        if len(np.unique(fit.labels_)) != k:
            raise ValueError(f"K={k} returned an empty cluster; check distinct score vectors")
        models[k] = fit

    print("[3/5] Calculating Elbow and Silhouette scores ...", flush=True)
    distances = pairwise_distances(x, metric="euclidean")
    evaluation, assignments, sizes, centroids, differences = [], [], [], [], []
    total_ss = float(np.sum((x - x.mean(axis=0))**2))
    previous = None
    for k, fit in tqdm(models.items(), desc="Silhouettes", unit="K"):
        labels = fit.labels_ + 1
        counts = np.bincount(labels, minlength=k+1)[1:]
        widths = silhouette_samples(distances, labels, metric="precomputed")
        evaluation.append(dict(K=k, WCSS=fit.inertia_, total_ss=total_ss,
                               between_ss_pct=100*(1-fit.inertia_/total_ss),
                               WCSS_drop_pct=np.nan if previous is None else 100*(1-fit.inertia_/previous),
                               mean_silhouette=widths.mean(), smallest_cluster_pct=100*counts.min()/len(x),
                               iterations=fit.n_iter_))
        previous = fit.inertia_
        assignments.append(row_map.assign(K=k, cluster=labels, silhouette=widths))
        sizes.extend(dict(K=k, cluster=j, flights=n, percentage=100*n/len(x),
                          mean_silhouette=widths[labels == j].mean())
                     for j, n in enumerate(counts, 1))
        centroids.append(pd.DataFrame(fit.cluster_centers_, columns=matrix.columns)
                         .assign(K=k, cluster=np.arange(1, k+1)))
        bss = (counts[:, None] * (fit.cluster_centers_ - x.mean(axis=0))**2).sum(axis=0)
        differences.append(factors[["feature", "parameter_group"]].assign(
            K=k, between_ss=bss, separation_share_pct=100*bss/bss.sum()))
    return (models, pd.DataFrame(evaluation), pd.concat(assignments, ignore_index=True),
            pd.DataFrame(sizes), pd.concat(centroids, ignore_index=True)[["K", "cluster", *matrix.columns]],
            pd.concat(differences, ignore_index=True))


def recommend(evaluation):
    """Combine a WCSS chord elbow with silhouette and cluster-size context."""
    k = evaluation.K.to_numpy()
    w = evaluation.WCSS.to_numpy()
    elbow = None
    if w[0] > w[-1]:
        depth = (1 - (k-k[0])/(k[-1]-k[0])) - (w-w[-1])/(w[0]-w[-1])
        i = int(np.argmax(depth))
        if depth[i] >= .03:
            elbow = int(k[i])
    best = int(evaluation.loc[evaluation.mean_silhouette.idxmax(), "K"])
    eligible = evaluation[evaluation.smallest_cluster_pct >= 5]
    if eligible.empty:
        eligible = evaluation
    near = eligible[eligible.mean_silhouette >= eligible.mean_silhouette.max() - .02]
    chosen = elbow if elbow is not None and elbow in near.K.values else int(near.K.min())
    return chosen, best, elbow


def save(fig, folder, name):
    """Apply consistent typography and preserve the exact 16:9 image canvas."""
    fig.set_size_inches(*FIGURE_SIZE)
    for text in fig.findobj(match=Text):
        text.set_fontsize(TEXT_FONT_SIZE)
        text.set_fontweight("normal")
    for ax in fig.axes:
        ax.tick_params(axis="both", labelsize=TEXT_FONT_SIZE)
        ax.title.set(fontsize=TITLE_FONT_SIZE, fontweight="bold")
        legend = ax.get_legend()
        if legend is not None:
            for text in [*legend.get_texts(), legend.get_title()]:
                text.set(fontsize=TEXT_FONT_SIZE, fontweight="bold")
    if fig._suptitle is not None:
        fig._suptitle.set(fontsize=TITLE_FONT_SIZE, fontweight="bold")
    # Tight bounding-box cropping would change the requested aspect ratio.
    with plt.rc_context({"savefig.bbox": None, "font.size": TEXT_FONT_SIZE}):
        fig.savefig(folder / name, dpi=165, facecolor="white", bbox_inches=None)
    plt.close(fig)


def plot_diagnostics(evaluation, chosen, best, elbow, folder):
    for metric, ylabel, title, name, marked in (
        ("WCSS", "Within-cluster sum of squares", "K-means elbow", "Elbow_Method.png", elbow),
        ("mean_silhouette", "Mean silhouette", "Silhouette on the full balanced matrix",
         "Silhouette_Method.png", best),
    ):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
        ax.plot(evaluation.K, evaluation[metric], "o-", color=COLORS[0])
        if marked is not None:
            value = evaluation.loc[evaluation.K.eq(marked), metric].iloc[0]
            ax.scatter(marked, value, s=65, color=COLORS[1], zorder=3,
                       label=f"{'Elbow' if metric == 'WCSS' else 'Highest silhouette'}: K = {marked}")
            ax.legend()
        ax.set(title=title, xlabel="Number of clusters (K)", ylabel=ylabel, xticks=KS)
        ax.axvline(chosen, color="0.6", linewidth=.8, zorder=0)
        ax.grid(alpha=.2)
        save(fig, folder, name)


def plot_clusters(matrix, models, sizes, centroids, groups, candidates, folder):
    # One shared projection for comparison, never used as K-means input.
    pca = PCA(n_components=2, svd_solver="full")
    xy = pca.fit_transform(matrix.to_numpy())
    v1, v2 = 100*pca.explained_variance_ratio_
    spans = np.ptp(xy, axis=0)
    padding = np.maximum(spans * .05, .01)
    limits = np.vstack([xy.min(axis=0) - padding, xy.max(axis=0) + padding])
    rows = centroids[centroids.K.isin(candidates)]
    limit = max(float(np.abs(rows[matrix.columns].to_numpy()).max()), 1e-12)
    for k in candidates:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
        for j in range(k):
            points = xy[models[k].labels_ == j]
            ax.scatter(*points.T, s=9, color=COLORS[j], alpha=.55, linewidths=0, label=f"Cluster {j+1}")
        ax.set(title=f"Collective K-means: K = {k} (PCA projection)",
               xlabel=f"PC1 ({v1:.1f}% explained)", ylabel=f"PC2 ({v2:.1f}% explained)",
               xlim=limits[:, 0], ylim=limits[:, 1])
        ax.legend()
        ax.grid(alpha=.18)
        save(fig, folder, f"KMeans_PCA_Scatter_K{k}.png")

        fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
        data = sizes[sizes.K.eq(k)]
        bars = ax.bar(data.cluster, data.flights, color=COLORS[:k])
        ax.bar_label(bars, [f"{n:,}\n{p:.1f}%" for n, p in zip(data.flights, data.percentage)],
                     fontsize=TEXT_FONT_SIZE, padding=2)
        ax.set(title=f"Cluster sizes: K = {k}", xlabel="Cluster", ylabel="Flights", xticks=data.cluster,
               ylim=(0, 1.18*sizes.flights.max()))
        save(fig, folder, f"KMeans_Cluster_Sizes_K{k}.png")

        values = centroids.loc[centroids.K.eq(k), matrix.columns]
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
        sns.heatmap(values, ax=ax, cmap="vlag", center=0, vmin=-limit, vmax=limit,
                    xticklabels=[c.split("_FPC")[-1] for c in values],
                    yticklabels=[f"Cluster {j}" for j in range(1, k+1)],
                    cbar_kws={"label": "Group-balanced centroid"})
        offset = 0
        for group, cols in groups.items():
            ax.axvline(offset, color="white", linewidth=1.5)
            ax.text(offset + len(cols)/2, 1.015, group, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=TEXT_FONT_SIZE)
            offset += len(cols)
        ax.set(xlabel="FPC number within each parameter group", ylabel="Cluster")
        ax.tick_params(axis="y", labelrotation=0)
        ax.tick_params(axis="x", labelrotation=0)
        fig.suptitle(f"Balanced feature centroids: K = {k}")
        save(fig, folder, f"KMeans_Feature_Heatmap_K{k}.png")
    return v1, v2


def align_curve(time, values, grid, max_gap):
    """Interpolate only between valid observations separated by at most max_gap."""
    valid = np.isfinite(time) & np.isfinite(values)
    t, y = time[valid], values[valid]
    target = time[0] + grid * (time[-1] - time[0])
    result = np.full(len(grid), np.nan)
    if not len(t):
        return result
    right = np.searchsorted(t, target)
    nearby = right.clip(0, len(t)-1)
    left = (right - 1).clip(0, len(t)-1)
    nearby = np.where(abs(t[left] - target) < abs(t[nearby] - target), left, nearby)
    exact = np.isclose(t[nearby], target, rtol=0, atol=1e-8)
    result[exact] = y[nearby[exact]]
    between = np.flatnonzero((right > 0) & (right < len(t)) & ~exact)
    hi = right[between]
    short = t[hi] - t[hi-1] <= max_gap + 1e-8
    ii, hi = between[short], hi[short]
    fraction = (target[ii] - t[hi-1]) / (t[hi] - t[hi-1])
    result[ii] = y[hi-1] + fraction*(y[hi] - y[hi-1])
    return result


def load_trajectories(qar, row_map, grid, max_gap, parameters=None):
    if parameters is None:
        parameters = PARAMETERS
    arrays = {p: np.full((len(row_map), len(grid)), np.nan) for p in parameters}
    issues = []
    wanted = {"time_s", "wow", *parameters}
    for i, row in enumerate(tqdm(row_map.itertuples(index=False), total=len(row_map),
                                 desc="Loading QAR trajectories", unit="flight")):
        try:
            data = pd.read_csv(qar / row.flight_filename, usecols=lambda c: c in wanted)
            if len(data) < 2 or not {"time_s", "wow"}.issubset(data):
                raise ValueError("missing time/WOW data or fewer than two rows")
            t = pd.to_numeric(data.time_s, errors="coerce").to_numpy(dtype=float)
            wow = pd.to_numeric(data.wow, errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(t[[0, -1]]).all() or np.any(np.diff(t[np.isfinite(t)]) <= 0):
                raise ValueError("invalid time endpoints or non-increasing timestamps")
            if tuple(wow[-2:]) != (1, 0):
                raise ValueError("last two WOW readings are not 1, 0")
        except (OSError, ValueError) as exc:
            issues.append((row.flight_id, row.flight_filename, "all", 0, str(exc)))
            continue
        for p, array in arrays.items():
            if p not in data:
                issues.append((row.flight_id, row.flight_filename, p, 0, "missing column"))
                continue
            y = pd.to_numeric(data[p], errors="coerce").to_numpy(dtype=float)
            array[i] = align_curve(t, y, grid, max_gap)
            available = int(np.isfinite(array[i]).sum())
            if available < len(grid):
                issues.append((row.flight_id, row.flight_filename, p, available,
                               "grid points left blank for gaps or unsupported endpoints"))
    return arrays, pd.DataFrame(issues, columns=["flight_id", "flight_filename", "parameter",
                                                "supported_grid_points", "reason"])


def plot_trajectories(arrays, models, candidates, grid, folder):
    rows = []
    for p, values in tqdm(arrays.items(), desc="Plotting original QAR", unit="parameter"):
        finite_values = values[np.isfinite(values)]
        if finite_values.size:
            lower, upper = float(finite_values.min()), float(finite_values.max())
            padding = max((upper - lower) * .05, .01)
            y_limits = (lower - padding, upper + padding)
        else:
            y_limits = None
        for k in candidates:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
            for j in range(k):
                block = values[models[k].labels_ == j]
                n = np.isfinite(block).sum(axis=0)
                available = n > 0
                quantiles = np.full((3, len(grid)), np.nan)
                if available.any():
                    quantiles[:, available] = np.nanpercentile(block[:, available], [10, 50, 90], axis=0)
                lo, median, hi = quantiles
                rows.append(pd.DataFrame(dict(parameter=p, K=k, cluster=j+1, landing_progress=grid,
                                              p10=lo, median=median, p90=hi, flights_available=n,
                                              cluster_flights=len(block))))
                ax.plot(grid, median, color=COLORS[j], linewidth=1.55, label=f"C{j+1} (n={len(block)})")
                ax.fill_between(grid, lo, hi, color=COLORS[j], alpha=.16, linewidth=0)
            ax.set(title=f"{p} : {PARAMETERS[p]}",
                   xlabel="Normalized landing progress (0 = start; 1 = verified touchdown)",
                   ylabel=PARAMETERS[p], xlim=(0, 1))
            if y_limits is not None:
                ax.set_ylim(y_limits)
            ax.grid(alpha=.2)
            ax.legend(ncol=2, loc="best")
            save(fig, folder, f"Trajectory_{p}_K{k}.png")
    return pd.concat(rows, ignore_index=True)


def write_report(folder, args, matrix, groups, duplicates, mode, evaluation, sizes, features, issues,
                 candidates, chosen, best, elbow, pc, elapsed):
    lines = ["# Collective Python K-means", "",
             f"Flights: **{len(matrix):,}**. FPC features: **{matrix.shape[1]}**.",
             f"Scores: {args.scores}. Original trajectory source: {args.qar_dir}.", "",
             f"Scaling: {mode} Scaling detection uses near-zero means and matching population or sample SDs; "
             "it is a moment check, not a guarantee of preprocessing provenance.",
             "Groups: " + ", ".join(f"{p}: {len(c)}" for p, c in groups.items()) + ".",
             "Groups excluded from clustering: " + (", ".join(sorted(PARAMETERS.keys() - groups.keys())) or "none") + ".",
             f"Repeated score vectors beyond their first row: {duplicates}. Distinct flight IDs were kept.",
             "Identifiers, filenames and other metadata are not part of the feature matrix.", "",
             "## Evaluation and candidate K", "",
             "K = 2-8; scikit-learn KMeans (Lloyd), random_state=42, n_init=50, max_iter=300. "
             "Silhouette uses Euclidean distances in the full balanced score space.", "",
             "| K | WCSS | Mean silhouette | Smallest cluster |", "|---:|---:|---:|---:|"]
    for row in evaluation.itertuples(index=False):
        lines.append(f"| {row.K} | {row.WCSS:.3f} | {row.mean_silhouette:.4f} | {row.smallest_cluster_pct:.1f}% |")
    elbow_text = f"K = {elbow}" if elbow is not None else "no clear chord elbow"
    lines += ["", f"**Provisional candidate: K = {chosen}.** Highest silhouette: K = {best}; elbow: {elbow_text}.",
              "The elbow is the largest normalized drop below the line joining K=2 and K=8 "
              "(minimum depth 0.03). Prefer solutions with no cluster under 5% when possible. "
              "Among those within 0.02 of the best eligible silhouette, prefer the elbow if present, "
              "otherwise the smaller K. These are comparison heuristics, not a forced final choice.",
              f"Plots compare K = {', '.join(map(str, candidates))}. "
              f"PC1 and PC2 explain {pc[0]:.2f}% and {pc[1]:.2f}% of balanced feature variance, respectively. "
              "The PCA projection was not used for clustering.", "", "## Candidate cluster profiles", ""]
    for k in candidates:
        ss = sizes[sizes.K.eq(k)]
        top = features[features.K.eq(k)].nlargest(4, "separation_share_pct")
        top_groups = (features[features.K.eq(k)].groupby("parameter_group").separation_share_pct.sum().nlargest(3))
        lines += [f"- K = {k}: " + ", ".join(f"C{r.cluster}: {r.flights:,} ({r.percentage:.1f}%)"
                                             for r in ss.itertuples(index=False)) + ".",
                  "  Largest feature contributions: " +
                  ", ".join(f"{r.feature} ({r.separation_share_pct:.1f}%)" for r in top.itertuples(index=False)) + ".",
                  "  Largest group contributions: " + ", ".join(f"{g} ({v:.1f}%)" for g, v in top_groups.items()) + "."]
    lines += ["", "Contributions are shares of the weighted squared centroid separation, not causal effects.",
              "Clusters are descriptive and have no good/bad performance label.", "",
              "## Original QAR trajectories", "",
              "Trajectory plots include only the clustering parameter groups, with separate images for "
              "K = 2, 3, 4 and 5. All PNGs use a 16:9 canvas, 14-point bold titles, and 12-point "
              "other text with bold legends. Scatterplots, cluster-size plots and centroid heatmaps "
              "are saved separately for each plotted K.",
              f"Plots use 201 normalized grid points and a {args.max_gap_seconds:g} s maximum interpolation gap. "
              "There is no extrapolation or interpolation across larger gaps. "
              "Bands summarize available original observations, not FPCA reconstructions. "
              "See QAR_Trajectory_Summary.csv for support counts at each grid point.",
              f"Trajectory coverage/read entries: {len(issues):,}; see QAR_Trajectory_Issues.csv. "
              "Trajectory issues do not change cluster assignments.", "",
              f"Elapsed: {elapsed:.1f} s. No original files or earlier results were changed."]
    (folder / "KMeans_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    start = perf_counter()
    args.scores = args.scores.resolve(strict=True)
    args.qar_dir = args.qar_dir.resolve(strict=True)
    if not args.qar_dir.is_dir():
        raise ValueError("QAR path is not a directory")
    output = args.output_dir.resolve()
    protected = (args.qar_dir, args.scores.parent, CLEANING / "FPCA update", CLEANING / "FPCA New",
                 PROJECT / "Data" / "FPCA", PROJECT / "Data" / "KMeans")
    if any(output.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Output must be outside the input and previous analysis folders")
    print("[1/5] Loading and preparing FPCA scores ...", flush=True)
    selected = set(CLUSTER_PARAMETERS)
    if selected - PARAMETERS.keys():
        raise ValueError(f"Unknown clustering groups: {', '.join(sorted(selected - PARAMETERS.keys()))}")
    excluded = PARAMETERS.keys() - selected
    scores, row_map, groups = load_scores(args.scores, exclude_parameters=excluded)
    matrix, factors, mode = balance_scores(scores, groups)
    repeated = scores.duplicated()
    print(f"Verified {len(matrix):,} flights, {matrix.shape[1]} scores, {len(groups)} groups.", flush=True)
    print(f"Clustering groups: {', '.join(groups)}.", flush=True)
    print(f"Excluded from clustering: {', '.join(sorted(excluded)) or 'none'}.", flush=True)
    print(mode, flush=True)
    if repeated.any():
        print(f"Repeated numerical score rows beyond first occurrence: {repeated.sum()}. No flights dropped.", flush=True)
    folder = output / datetime.now(timezone.utc).strftime("Run_%Y%m%d_%H%M%S_%f_UTC")
    folder.mkdir(parents=True)
    print(f"Output: {folder}", flush=True)
    matrix.to_csv(folder / "KMeans_Feature_Matrix.csv", index=False)
    row_map.to_csv(folder / "KMeans_Flight_Row_Map.csv", index=False)
    factors.to_csv(folder / "KMeans_Scaling_Factors.csv", index=False)
    row_map.loc[scores.duplicated(keep=False)].to_csv(folder / "KMeans_Duplicate_Score_Rows.csv", index=False)

    print("[2/5] K-means clustering: K = 2 through 8 ...", flush=True)
    with threadpool_limits(limits=2):
        models, evaluation, assignments, sizes, centroids, features = fit_models(matrix, row_map, factors)
    chosen, best, elbow = recommend(evaluation)
    candidates = sorted({*TRAJECTORY_KS, chosen})
    for name, table in (("Evaluation", evaluation), ("Cluster_Assignments", assignments),
                        ("Cluster_Summary", sizes), ("Cluster_Centroids", centroids),
                        ("Feature_Separation", features)):
        table.to_csv(folder / f"KMeans_{name}.csv", index=False)
    print(f"Provisional K: {chosen}. Comparison plots: {candidates}.", flush=True)

    print("[4/5] Creating evaluation plots, PCA scatterplots and heatmaps ...", flush=True)
    plot_diagnostics(evaluation, chosen, best, elbow, folder)
    pc = plot_clusters(matrix, models, sizes, centroids, groups, candidates, folder)
    print("[5/5] Processing original QAR trajectories and saving plots ...", flush=True)
    grid = np.linspace(0, 1, 201)
    arrays, issues = load_trajectories(args.qar_dir, row_map, grid, args.max_gap_seconds, parameters=groups)
    issues.to_csv(folder / "QAR_Trajectory_Issues.csv", index=False)
    curves = plot_trajectories(arrays, models, TRAJECTORY_KS, grid, folder)
    curves.to_csv(folder / "QAR_Trajectory_Summary.csv", index=False)
    elapsed = perf_counter() - start
    write_report(folder, args, matrix, groups, int(repeated.sum()), mode, evaluation, sizes,
                 features, issues, candidates, chosen, best, elbow, pc, elapsed)
    print(f"Completed in {elapsed:.1f} seconds.\nResults: {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--qar-dir", type=Path, default=QAR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--max-gap-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if not np.isfinite(args.max_gap_seconds) or args.max_gap_seconds <= 0:
        parser.error("--max-gap-seconds must be finite and positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"K-means error: {exc}") from exc


if __name__ == "__main__":
    main()
