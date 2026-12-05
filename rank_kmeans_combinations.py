"""Exhaustive K-means ranking of fixed-size QAR parameter subsets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from itertools import combinations
import json
from math import comb
from pathlib import Path
import platform
from time import perf_counter
from types import SimpleNamespace

import run_kmeans as km
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from threadpoolctl import threadpool_limits


#param
N_PARAMETERS = 4
SCORES = km.CLEANING / "FPCA update" / "run 5" / "FPCA_Combined_Scores.csv"
OUTPUT = km.CLEANING / "Kmeans rank"
KS = tuple(range(2, 9))


@dataclass
class Result:
    """The exact fitted labels, centroids and silhouettes used for reporting."""

    evaluation: pd.DataFrame
    labels: np.ndarray
    silhouettes: np.ndarray
    centroids: np.ndarray
    feature_between_ss: np.ndarray


def digest(path):
    """Fingerprint the input or source file without opening it for writing."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_group_variances(matrix, groups, mode):
    table = pd.DataFrame([
        dict(parameter=p, fpc_count=len(cols),
             total_population_variance=matrix[cols].var(ddof=0).sum(),
             total_sample_variance=matrix[cols].var(ddof=1).sum())
        for p, cols in groups.items()
    ])
    pop = table.total_population_variance
    if mode.startswith("Applied Method A"):
        valid = np.allclose(pop, 1.0, rtol=0, atol=1e-10)
    else:
        # A previously balanced input may have used sample rather than population SD.
        valid = (np.allclose(pop, 1.0, rtol=.003)
                 or np.allclose(table.total_sample_variance, 1.0, rtol=.003))
    if not valid:
        raise ValueError("Balanced group variances did not pass verification")
    return table


def open_run(args, config):
    """Start a new run or resume an unfinished run with identical settings."""
    base = args.output_dir.resolve()
    protected = (args.scores.parent, args.qar_dir, km.CLEANING / "FPCA update",
                 km.CLEANING / "FPCA New", km.OUTPUT, km.PROJECT / "Data" / "FPCA",
                 km.PROJECT / "Data" / "KMeans")
    if any(base.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("The output directory must be outside source data and previous FPCA/K-means results")
    parent = base / f"{args.n_parameters}_parameters"
    if args.resume:
        folder = args.resume.resolve(strict=True)
        if folder.parent != parent.resolve():
            raise ValueError(f"Resume folder must be an existing run directly under {parent}")
        if (folder / "KMeans_Report.md").exists():
            raise ValueError(f"This run already completed: {folder}. Start a new run without --resume.")
        stored = json.loads((folder / "KMeans_Run_Config.json").read_text(encoding="utf-8"))
        if stored != config:
            changed = sorted(k for k in config.keys() | stored.keys() if config.get(k) != stored.get(k))
            raise ValueError(f"Cannot resume: configuration or inputs changed ({', '.join(changed)})")
    else:
        folder = parent / datetime.now(timezone.utc).strftime("Run_%Y%m%d_%H%M%S_%f_UTC")
        folder.mkdir(parents=True)
        (folder / "KMeans_Run_Config.json").write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (folder / "_checkpoints").mkdir(exist_ok=True)
    return folder


def fit_combination(matrix, row_map, factors):
    if len(matrix.drop_duplicates()) < max(KS):
        raise ValueError(f"Fewer than {max(KS)} distinct vectors in this parameter subset")
    # Reuse the existing K=2-8 fit and exact full-data silhouette calculation.
    models, evaluation, assignments, _, centers, features = km.fit_models(matrix, row_map, factors)
    return Result(
        evaluation, np.stack([models[k].labels_ for k in KS]).astype(np.uint8),
        assignments.silhouette.to_numpy().reshape(len(KS), len(matrix)),
        centers[matrix.columns].to_numpy(),
        features.between_ss.to_numpy().reshape(len(KS), matrix.shape[1]),
    )


def check_result(result, n_flights, n_features):
    e = result.evaluation
    if (e.K.tolist() != list(KS) or result.labels.shape != (len(KS), n_flights)
            or result.silhouettes.shape != result.labels.shape
            or result.centroids.shape != (sum(KS), n_features)
            or result.feature_between_ss.shape != (len(KS), n_features)):
        raise ValueError("Incomplete or incorrectly shaped combination result")
    if not all(np.isfinite(a).all() for a in (
            e[["WCSS", "mean_silhouette", "smallest_cluster_pct", "iterations"]].to_numpy(),
            result.silhouettes, result.centroids, result.feature_between_ss)):
        raise ValueError("Combination result contains non-finite metrics")
    for i, k in enumerate(KS):
        if not np.array_equal(np.unique(result.labels[i]), np.arange(k)):
            raise ValueError(f"K={k} is missing a cluster or contains invalid labels")
    if not np.allclose(e.mean_silhouette, result.silhouettes.mean(axis=1), rtol=0, atol=1e-12):
        raise ValueError("Reported silhouettes do not match the per-flight silhouettes")


def checkpoint(path, subset, result=None):
    """Read a finished checkpoint, or atomically publish one entire subset."""
    if result is None:
        with np.load(path, allow_pickle=False) as saved:
            if tuple(saved["parameters"]) != subset:
                raise ValueError(f"Parameter groups do not match checkpoint {path.name}")
            e = pd.DataFrame(saved["evaluation"], columns=saved["evaluation_columns"])
            e = e.astype({"K": int, "iterations": int})
            return Result(e, saved["labels"], saved["silhouettes"], saved["centroids"], saved["feature_between_ss"])
    part = path.with_suffix(".part")
    with part.open("wb") as stream:
        np.savez_compressed(stream, parameters=np.array(subset), evaluation=result.evaluation.to_numpy(dtype=float),
                            evaluation_columns=np.array(result.evaluation.columns, dtype=str),
                            labels=result.labels, silhouettes=result.silhouettes, centroids=result.centroids,
                            feature_between_ss=result.feature_between_ss)
    part.replace(path)


def summarize_combination(combination_id, subset, n_features, result):
    evaluation = result.evaluation
    provisional, best, elbow = km.recommend(evaluation)
    score = evaluation.set_index("K").mean_silhouette
    identity = dict(combination_id=combination_id, parameters=" + ".join(subset), fpcs=n_features)
    rank_row = dict(**identity, best_silhouette_K=best, best_silhouette=float(score[best]),
                    elbow_K=elbow, silhouette_at_elbow=None if elbow is None else float(score[elbow]),
                    methods_agree=None if elbow is None else best == elbow,
                    provisional_K=provisional, silhouette_at_provisional=float(score[provisional]))
    cluster_rows, metrics = [], []
    for i, k in enumerate(KS):
        groups = []
        for label in range(k):
            s = result.silhouettes[i, result.labels[i] == label]
            groups.append(dict(**identity, K=k, cluster=label + 1, flights=len(s),
                               percentage=100 * len(s) / result.labels.shape[1],
                               mean_silhouette=s.mean(), median_silhouette=np.median(s),
                               min_silhouette=s.min(), max_silhouette=s.max(),
                               negative_silhouettes=int((s < 0).sum())))
        record = evaluation.iloc[i].to_dict()
        record.update(K=k, iterations=int(record["iterations"]))
        metrics.append(dict(**identity, **record,
                            cluster_sizes=";".join(str(g["flights"]) for g in groups),
                            cluster_percentages=";".join(f"{g['percentage']:.8f}" for g in groups),
                            is_best_silhouette_K=k == best, is_elbow_K=k == elbow,
                            is_provisional_K=k == provisional))
        cluster_rows.extend(groups)
    return rank_row, metrics, cluster_rows


def rank_rows(rows):
    primary = pd.DataFrame(rows)
    primary["elbow_K"] = primary.elbow_K.astype("Int64")
    primary["methods_agree"] = primary.methods_agree.astype("boolean")
    primary = primary.sort_values(["best_silhouette", "combination_id"], ascending=[False, True])
    primary.insert(0, "rank", np.arange(1, len(primary) + 1))
    alternative = primary.sort_values(["silhouette_at_elbow", "combination_id"], ascending=[False, True]).copy()
    alternative["rank"] = alternative["rank"].astype("Int64")
    eligible = alternative.silhouette_at_elbow.notna()
    alternative.loc[eligible, "rank"] = np.arange(1, int(eligible.sum()) + 1)
    alternative.loc[~eligible, "rank"] = pd.NA
    return primary, alternative


def plot_rankings(ranked, folder):
    top = ranked.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, max(3.2, .35 * len(top) + 1.6)), layout="constrained")
    bars = ax.barh(np.arange(len(top)), top.best_silhouette, color=km.COLORS[0])
    ax.set(yticks=np.arange(len(top)), yticklabels=top.parameters, xlabel="Best mean silhouette",
           title=f"Top {len(top)} parameter combinations")
    ax.margins(x=.18)
    ax.bar_label(bars, labels=[f"{s:.4f}  (K={k})" for s, k in zip(top.best_silhouette, top.best_silhouette_K)],
                 padding=4, fontsize=8)
    km.save(fig, folder, "KMeans_Ranking_Barplot.png")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.hist(ranked.best_silhouette, bins=min(20, max(1, len(ranked))), color=km.COLORS[0])
    ax.set(title="Best mean silhouette across parameter combinations", xlabel="Best mean silhouette",
           ylabel="Combinations")
    km.save(fig, folder, "KMeans_Silhouette_Distribution.png")

    labels = [str(k) for k in KS]
    best = ranked.best_silhouette_K.astype(str)
    elbow = ranked.elbow_K.astype("string").fillna("None")
    for values, categories, title, filename in (
        (best, labels, "Silhouette-optimal K", "KMeans_Best_K_Distribution.png"),
        (elbow, [*labels, "None"], "Elbow-suggested K", "KMeans_Elbow_K_Distribution.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.bar(categories, values.value_counts().reindex(categories, fill_value=0), color=km.COLORS[0])
        ax.set(title=title, xlabel="K", ylabel="Combinations")
        km.save(fig, folder, filename)

    joint = pd.crosstab(best, elbow).reindex(index=labels, columns=[*labels, "None"], fill_value=0)
    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
    km.sns.heatmap(joint, annot=True, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "Combinations"})
    ax.set(title="Elbow and silhouette recommendations", xlabel="Elbow-suggested K", ylabel="Silhouette-optimal K")
    km.save(fig, folder, "KMeans_Elbow_vs_Silhouette.png")


def plot_top_combination(folder, rank, subset, groups, balanced, row_map, result, clusters, arrays, issues, grid):
    selected = {p: groups[p] for p in subset}
    columns = [c for p in subset for c in selected[p]]
    matrix = balanced[columns]
    elbow = None if pd.isna(rank.elbow_K) else int(rank.elbow_K)
    candidates = sorted({2, 3, 4, rank.best_silhouette_K, rank.provisional_K}
                        | ({elbow} if elbow is not None else set()))
    models = {k: SimpleNamespace(labels_=result.labels[i]) for i, k in enumerate(KS)}
    folder.mkdir(exist_ok=True)

    centers = pd.DataFrame(result.centroids, columns=columns)
    centers.insert(0, "cluster", [j for k in KS for j in range(1, k + 1)])
    centers.insert(0, "K", np.repeat(KS, KS))
    assignments = pd.concat([
        row_map.assign(K=k, cluster=result.labels[i] + 1, silhouette=result.silhouettes[i])
        for i, k in enumerate(KS)
    ], ignore_index=True)
    scores = result.feature_between_ss
    features = pd.DataFrame(
        dict(K=np.repeat(KS, len(columns)), feature=columns * len(KS),
             parameter_group=[p for p in subset for _ in selected[p]] * len(KS),
             between_ss=scores.ravel(), separation_share_pct=(100 * scores / scores.sum(axis=1, keepdims=True)).ravel())
    )
    contributions = features.groupby(["K", "parameter_group"], as_index=False)[
        ["between_ss", "separation_share_pct"]].sum()
    for name, table in (("Evaluation", result.evaluation), ("Cluster_Assignments", assignments),
                        ("Cluster_Summary", clusters), ("Cluster_Centroids", centers),
                        ("Feature_Separation", features), ("Parameter_Contribution", contributions)):
        table.to_csv(folder / f"KMeans_{name}.csv", index=False)
    km.plot_diagnostics(result.evaluation, rank.provisional_K, rank.best_silhouette_K, elbow, folder)
    pc = km.plot_clusters(matrix, models, clusters, centers, selected, candidates, folder)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    contribution_plot = contributions.pivot(index="K", columns="parameter_group", values="separation_share_pct")
    contribution_plot[list(subset)].plot.bar(stacked=True, color=km.COLORS[:len(subset)], ax=ax, rot=0)
    ax.set(title="Parameter shares of between-cluster variation", xlabel="K", ylabel="Share of between-cluster SS (%)")
    ax.legend(fontsize=8, ncols=2)
    km.save(fig, folder, "KMeans_Parameter_Contribution.png")
    issues[issues.parameter.isin(("all", *subset))].to_csv(folder / "QAR_Trajectory_Issues.csv", index=False)
    curves = km.plot_trajectories({p: arrays[p] for p in subset}, models, candidates, grid, folder)
    curves.to_csv(folder / "QAR_Trajectory_Summary.csv", index=False)
    (folder / "KMeans_Combination.md").write_text(
        f"# Rank {rank.rank}: {rank.parameters}\n\n"
        f"Best silhouette: {rank.best_silhouette:.6f} at K={rank.best_silhouette_K}. "
        f"Elbow K: {elbow if elbow is not None else 'none'}. Provisional K: {rank.provisional_K}.\n\n"
        f"Comparison panels: K={', '.join(map(str, candidates))}. PCA plot only: "
        f"PC1 explains {pc[0]:.2f}%, PC2 explains {pc[1]:.2f}%.\n\n"
        "Parameter contribution is the share of between-cluster sum of squares in the balanced matrix. "
        "It is descriptive, not causal. Trajectory bands show recorded QAR values, not FPCA reconstructions.\n",
        encoding="utf-8")


def print_top(rows):
    for row in rows.itertuples(index=False):
        elbow = "none" if pd.isna(row.elbow_K) else int(row.elbow_K)
        print(f"{row.rank:>2}. {row.parameters} | {row.fpcs} FPCs | "
              f"best K={row.best_silhouette_K}, silhouette={row.best_silhouette:.6f} | elbow K={elbow}", flush=True)


def write_report(folder, ranked, n_flights, scaling_mode, max_gap, elapsed):
    agreed = int(ranked.methods_agree.sum())
    elbows = int(ranked.elbow_K.notna().sum())
    lines = [
        "# Exhaustive QAR parameter combination ranking", "",
        f"Evaluated **{len(ranked):,} combinations** and **{len(ranked) * len(KS):,} K-means fits by K** "
        f"on the same **{n_flights:,} flights**. Each combination used K = 2 through 8.",
        f"Scaling: {scaling_mode} Group variances and column divisors were checked and saved.", "",
        "## How to read the rankings", "",
        "- Primary: each combination's largest full-data Euclidean mean silhouette across K=2-8. "
        "Scores are shown with their K; ties within a combination favor the smaller K, "
        "and ties between combinations follow enumeration order.",
        "- Elbow: the existing WCSS chord-depth rule (minimum normalized depth 0.03). "
        "An unranked row in the alternate ranking means no clear elbow was found.",
        f"- Elbow and silhouette agreed for {agreed} of {elbows} combinations with an elbow; "
        f"{len(ranked) - elbows} combinations had no elbow.",
        "- Provisional K: prefer solutions without a cluster below 5% where possible. "
        "Among those within 0.02 of the best eligible silhouette, prefer the elbow if present, otherwise the "
        "smaller K. This is reported separately and does not determine either ranking.", "",
        "## Top combinations", "",
        "| Rank | Parameters | FPCs | Best K | Best silhouette | Elbow K | Silhouette at elbow | Provisional K |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ranked.head(10).itertuples(index=False):
        elbow = f"{row.elbow_K}" if pd.notna(row.elbow_K) else "None"
        el_score = f"{row.silhouette_at_elbow:.6f}" if pd.notna(row.silhouette_at_elbow) else ""
        lines.append(f"| {row.rank} | {row.parameters} | {row.fpcs} | {row.best_silhouette_K} | "
                     f"{row.best_silhouette:.6f} | {elbow} | {el_score} | {row.provisional_K} |")
    lines += ["", "## Interpretation", "",
              "Silhouette compares separation in each subset's own feature space. Differences in FPC count "
              "and geometry matter. Assess cluster stability and compare recorded flight trajectories before "
              "drawing conclusions. Rankings do not establish causality or classify landing safety.",
              f"The top-{min(5, len(ranked))} trajectory figures use touchdown-verified recorded QAR data and a "
              f"{max_gap:g} s interpolation gap limit for visualization only. No extrapolation is used.",
              f"Elapsed for this invocation: {elapsed:.1f} s. Original inputs and prior results were not modified."]
    # A completed report also marks the run as finished; publish it last.
    part = folder / "KMeans_Report.part"
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    part.replace(folder / "KMeans_Report.md")


def run(args):
    start = perf_counter()
    args.scores = args.scores.resolve(strict=True)
    args.qar_dir = args.qar_dir.resolve(strict=True)
    if not args.qar_dir.is_dir():
        raise ValueError("QAR input path is not a directory")
    if km.EXCLUDE_PARAMETERS or km.KS != KS or len(km.PARAMETERS) != 8:
        raise ValueError("The shared K-means code must expose all eight groups, with no exclusions and K=2-8")
    raw, row_map, groups = km.load_scores(args.scores)
    matrix, factors, mode = km.balance_scores(raw, groups)
    variances = verify_group_variances(matrix, groups, mode)
    subsets = list(combinations(groups, args.n_parameters))
    expected = comb(len(groups), args.n_parameters)
    if len(subsets) != expected or len(set(subsets)) != expected:
        raise ValueError("Parameter combinations are incomplete or non-unique")
    config = dict(scores=str(args.scores), scores_sha256=digest(args.scores), qar_dir=str(args.qar_dir),
                  n_parameters=args.n_parameters, group_fpc_counts={p: len(cols) for p, cols in groups.items()},
                  group_order=list(groups), flights=len(matrix), combinations=expected, evaluations=expected * len(KS),
                  k_values=list(KS), random_state=42, n_init=50, max_iter=300, algorithm="lloyd",
                  distance="euclidean", silhouette="full cohort", threads=2,
                  scaling_method=mode, max_gap_seconds=args.max_gap_seconds,
                  plotting_grid_points=201, score_missing_policy="fail without dropping flights",
                  code_sha256={Path(__file__).name: digest(Path(__file__)),
                               Path(km.__file__).name: digest(Path(km.__file__))},
                  software=dict(python=platform.python_version(), **{
                      p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib",
                                              "seaborn", "tqdm", "threadpoolctl")}))
    folder = open_run(args, config)
    print(f"Flights: {len(matrix):,}; FPC groups: {config['group_fpc_counts']}\n{mode}", flush=True)
    print(f"Run folder: {folder}\nPlanned: {expected} combinations, {expected * len(KS)} K evaluations.", flush=True)

    rank_rows_list, all_metrics, all_clusters = [], [], []
    limit = 1 if args.trial else expected
    ids = {}
    try:
        factors.to_csv(folder / "KMeans_Scaling_Factors.csv", index=False)
        variances.to_csv(folder / "KMeans_Group_Variances.csv", index=False)
        row_map.to_csv(folder / "KMeans_Flight_Row_Map.csv", index=False)
        with threadpool_limits(limits=2):
            for i, subset in enumerate(subsets[:limit], 1):
                ident = f"C{i:03d}"
                ids[ident] = subset
                print(f"\n[{i}/{limit}] Testing: {' + '.join(subset)}", flush=True)
                cols = [c for p in subset for c in groups[p]]
                path = folder / "_checkpoints" / f"{ident}.npz"
                if path.exists():
                    result = checkpoint(path, subset)
                    check_result(result, len(matrix), len(cols))
                    print("  Loaded completed checkpoint.", flush=True)
                else:
                    result = fit_combination(matrix[cols], row_map, factors[factors.feature.isin(cols)])
                    check_result(result, len(matrix), len(cols))
                    checkpoint(path, subset, result)
                row, metrics, sizes = summarize_combination(ident, subset, len(cols), result)
                rank_rows_list.append(row)
                all_metrics.extend(metrics)
                all_clusters.extend(sizes)
                for info in metrics:
                    print(f"  K={info['K']}: silhouette={info['mean_silhouette']:.6f}, WCSS={info['WCSS']:.3f}",
                          flush=True)
                print(f"  Best silhouette K: {row['best_silhouette_K']}; "
                      f"elbow K: {row['elbow_K'] if row['elbow_K'] is not None else 'none'}; "
                      f"provisional K: {row['provisional_K']}", flush=True)

        metrics = pd.DataFrame(all_metrics)
        clusters = pd.DataFrame(all_clusters)
        if args.trial:
            metrics.to_csv(folder / "KMeans_Trial_Results.csv", index=False)
            clusters.to_csv(folder / "KMeans_Trial_Cluster_Statistics.csv", index=False)
            print(f"Trial complete. Use --resume \"{folder}\" without --trial to continue.", flush=True)
            return
        if (len(rank_rows_list) != expected or len(metrics) != expected * len(KS)
                or metrics.duplicated(["combination_id", "K"]).any()
                or set(zip(metrics.combination_id, metrics.K)) != {(i, k) for i in ids for k in KS}):
            raise ValueError("Not every requested combination and K was evaluated")
        ranked, alternative = rank_rows(rank_rows_list)
        top10 = ranked.head(10)
        metrics.to_csv(folder / "KMeans_All_Combination_Results.csv", index=False)
        clusters.to_csv(folder / "KMeans_All_Cluster_Statistics.csv", index=False)
        ranked.to_csv(folder / "KMeans_Ranked_Combinations.csv", index=False)
        alternative.to_csv(folder / "KMeans_Ranked_By_Elbow.csv", index=False)
        top10.to_csv(folder / "KMeans_Top_10.csv", index=False)
        ranked[["rank", "combination_id", "parameters", "provisional_K", "silhouette_at_provisional",
                "best_silhouette_K", "elbow_K", "methods_agree"]].to_csv(
                    folder / "KMeans_Provisional_K.csv", index=False)
        frequency = pd.DataFrame([
            dict(parameter=p, top_combinations=len(top10),
                 appearances=sum(p in ids[i] for i in top10.combination_id)) for p in groups
        ])
        frequency["percentage_of_top_combinations"] = 100 * frequency.appearances / len(top10)
        frequency.sort_values(["appearances", "parameter"], ascending=[False, True]).to_csv(
            folder / "KMeans_Parameter_Frequency.csv", index=False)
        print(f"\nVerified {len(ranked)} combinations and {len(metrics)} K evaluations. Top results:", flush=True)
        print_top(top10)
        plot_rankings(ranked, folder)

        print("\nLoading original QAR curves once for all top-combination plots ...", flush=True)
        grid = np.linspace(0, 1, 201)
        arrays, issues = km.load_trajectories(args.qar_dir, row_map, grid, args.max_gap_seconds)
        details = folder / "Top_Combinations"
        details.mkdir(exist_ok=True)
        for row in ranked.head(5).itertuples(index=False):
            print(f"  Plotting rank {row.rank}: {row.parameters}", flush=True)
            subset = ids[row.combination_id]
            result = checkpoint(folder / "_checkpoints" / f"{row.combination_id}.npz", subset)
            plot_top_combination(details / f"Rank_{row.rank:02d}_{row.combination_id}",
                                 row, subset, groups, matrix, row_map, result,
                                 clusters.loc[clusters.combination_id.eq(row.combination_id)],
                                 arrays, issues, grid)
        write_report(folder, ranked, len(matrix), mode, args.max_gap_seconds, perf_counter() - start)
        print(f"\nComplete in {perf_counter() - start:.1f} s.\nResults: {folder}", flush=True)
    except (Exception, KeyboardInterrupt):
        print(f"\nFinished checkpoints are saved in {folder}.\n"
              f"To continue, pass --resume \"{folder}\" with the same settings.", flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-parameters", type=int, choices=range(1, 9), default=N_PARAMETERS)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--qar-dir", type=Path, default=km.QAR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--max-gap-seconds", type=float, default=2.0)
    parser.add_argument("--trial", action="store_true", help="Evaluate the first combination only, at every K")
    parser.add_argument("--resume", type=Path, metavar="RUN_FOLDER", help="Resume a trial or unfinished run")
    args = parser.parse_args()
    if args.n_parameters not in range(1, 9):
        parser.error("N_PARAMETERS must be an integer from 1 to 8")
    if not np.isfinite(args.max_gap_seconds) or args.max_gap_seconds <= 0:
        parser.error("--max-gap-seconds must be finite and positive")
    try:
        run(args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"K-means ranking error: {exc}") from exc


if __name__ == "__main__":
    main()
