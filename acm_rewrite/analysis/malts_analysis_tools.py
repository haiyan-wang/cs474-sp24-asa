"""Shared functions for the Phase B MALTS analysis of each structure type.

The four structure notebooks (``analysis/<type>/<type>_analysis.ipynb``) call these in
order: cross-fitted MALTS -> match groups -> CATEs and match-group radii -> pruning ->
variances -> diagnostics -> ring analysis -> figures. Keeping the functions here makes the
four analyses identical in method; each notebook sets the parameters, shows every
intermediate result, and saves its tables and figures.

Method: Parikh, Rudin and Volfovsky (2022), "MALTS: Matching After Learning to Stretch",
Journal of Machine Learning Research 23(240). Settings and the variance estimator follow
the plan in NOTES.md ("Estimation"); fixes relative to the submitted draft are listed in
analysis/README.md.

Conventions
-----------
* Arrays are aligned with the analysis sample's row order (one row per tract, GEOID index).
* ``in_group`` is the n x n boolean match-group matrix: ``in_group[i, j]`` is True when tract
  j belongs to tract i's match group (matched in at least ``match_threshold`` folds). Every
  tract belongs to its own group, as in the draft.
* Distances and areas are in meters (EPSG:26916).
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RepeatedStratifiedKFold

import malts_src as pymalts

# ----------------------------------------------------------------------------------------
# Figure style (reference palette of the dataviz guidelines; light surface, static PNG)
# ----------------------------------------------------------------------------------------
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
TREATED_COLOR = "#f47230"      # categorical slot 2 (orange): treated tracts, always
CONTROL_COLOR = "#257de0"      # categorical slot 1 (blue): control tracts, always
THIRD_COLOR = "#00b894"        # categorical slot 3 (aqua)
NEUTRAL_FILL = "#d9d9d9"       # tracts outside the analysis
DROPPED_FILL = "#9e9e9e"       # control tracts dropped for partial exposure
# Diverging blue <-> red with a gray midpoint (CATE maps); sequential blue (outcome maps)
DIVERGING_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"]
)
SEQUENTIAL_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "blue_sequential", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
FIGURE_DPI = 200


def apply_figure_style():
    """Recessive axes and grid, readable text; call once per notebook."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": FIGURE_DPI, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlecolor": TEXT_PRIMARY, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID_COLOR, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "legend.frameon": False,
    })


# ----------------------------------------------------------------------------------------
# 1. Cross-fitted MALTS
# ----------------------------------------------------------------------------------------
def fit_cross_fitted_malts(matching_data, covariates, outcome, treatment, n_splits, n_repeats,
                           C, k_train, k_estimation, random_state, max_iterations=100000):
    """Learn MALTS metrics with repeated stratified K-fold cross-fitting and count matches.

    As in the draft and in pymalts' ``malts_mf``, each fold learns the metric on the small
    part (1/n_splits of the tracts) and matches every tract of the large part to its
    ``k_estimation`` nearest treated and ``k_estimation`` nearest control tracts in that part.
    COBYLA runs for up to ``max_iterations`` function evaluations (scipy's default of 1,000
    stops before convergence with 30 covariates).

    Returns
    -------
    match_counts : DataFrame (n x n, GEOID index and columns)
        Number of folds in which tract j was among tract i's matches.
    estimation_appearances : Series
        Number of folds in which each tract was in the large (matching) part.
    weights_by_fold : DataFrame (folds x covariates)
        Learned stretch of each covariate (the diagonal metric is weights**2).
    fold_summary : DataFrame
        Per fold: sizes, optimizer success, objective value, function evaluations.
    """
    data = matching_data[covariates + [outcome, treatment]]
    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    n_tracts = len(data)
    position_of = {geoid: position for position, geoid in enumerate(data.index)}
    match_counts = np.zeros((n_tracts, n_tracts), dtype=int)
    estimation_appearances = np.zeros(n_tracts, dtype=int)
    weight_rows, fold_rows = [], []

    for fold_number, (estimation_rows, training_rows) in enumerate(folds.split(data, data[treatment])):
        training_data = data.iloc[training_rows]
        model = pymalts.malts(outcome, treatment, data=training_data, discrete=[], C=C, k=k_train, reweight=False)
        optimizer_result = model.fit(options={"maxiter": max_iterations})
        weight_rows.append(model.M_opt.iloc[0][covariates].rename(fold_number))

        groups = model.get_matched_groups(data.iloc[estimation_rows], k_estimation)
        unit_ids = groups.index.get_level_values(0)
        member_ids = groups.index.get_level_values(1)
        is_member_row = np.array([member != -1 for member in member_ids])  # row -1 is the unit itself
        unit_positions = [position_of[unit] for unit in unit_ids[is_member_row]]
        member_positions = [position_of[member] for member in member_ids[is_member_row]]
        np.add.at(match_counts, (unit_positions, member_positions), 1)
        estimation_appearances[estimation_rows] += 1

        fold_rows.append({
            "fold": fold_number, "repeat": fold_number // n_splits,
            "training_tracts": len(training_rows), "training_treated": int(training_data[treatment].sum()),
            "estimation_tracts": len(estimation_rows),
            "estimation_treated": int(data.iloc[estimation_rows][treatment].sum()),
            "optimizer_success": bool(optimizer_result.success), "optimizer_message": str(optimizer_result.message),
            "objective_value": float(optimizer_result.fun), "function_evaluations": int(optimizer_result.nfev),
        })

    match_counts = pd.DataFrame(match_counts, index=data.index, columns=data.index)
    estimation_appearances = pd.Series(estimation_appearances, index=data.index, name="estimation_appearances")
    weights_by_fold = pd.DataFrame(weight_rows)
    weights_by_fold.index.name = "fold"
    return match_counts, estimation_appearances, weights_by_fold, pd.DataFrame(fold_rows)


def summarize_weights(weights_by_fold):
    """Mean, spread and rank of each covariate's learned stretch across folds."""
    summary = pd.DataFrame({
        "mean_weight": weights_by_fold.mean(),
        "sd_weight": weights_by_fold.std(ddof=1),
        "min_weight": weights_by_fold.min(),
        "max_weight": weights_by_fold.max(),
    })
    # Share of the metric: the distance uses weight**2, so this is each covariate's share of the diagonal
    squared = summary["mean_weight"] ** 2
    summary["share_of_metric"] = squared / squared.sum()
    summary["rank"] = summary["mean_weight"].rank(ascending=False, method="min").astype(int)
    summary.index.name = "covariate"
    return summary.sort_values("rank")


def match_groups_from_counts(match_counts, match_threshold):
    """Boolean match-group matrix: tract j is in tract i's group if matched in >= match_threshold folds."""
    return match_counts.to_numpy() >= match_threshold


def match_pairs_long(match_counts, treated, match_threshold):
    """Long table of every (tract, matched tract) pair matched at least once."""
    counts = match_counts.to_numpy()
    unit_positions, member_positions = np.nonzero(counts)
    geoids = match_counts.index.to_numpy()
    return pd.DataFrame({
        "GEOID": geoids[unit_positions],
        "matched_GEOID": geoids[member_positions],
        "matched_is_treated": treated[member_positions],
        "times_matched": counts[unit_positions, member_positions],
        "in_match_group": counts[unit_positions, member_positions] >= match_threshold,
    })


# ----------------------------------------------------------------------------------------
# 2. CATEs, match-group radii, pruning
# ----------------------------------------------------------------------------------------
def cate_by_tract(in_group, outcome, treated):
    """CATE_i = mean outcome of the treated members of i's match group - mean of its control members.

    ``outcome`` may contain NaN (e.g. a ring outcome a control tract lacks): those members are
    left out of both means. CATE is NaN when either side of the group is empty.
    """
    has_outcome = ~np.isnan(outcome)
    filled_outcome = np.where(has_outcome, outcome, 0.0)
    treated_members = in_group & treated[None, :] & has_outcome[None, :]
    control_members = in_group & ~treated[None, :] & has_outcome[None, :]
    n_treated = treated_members.sum(axis=1)
    n_control = control_members.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_treated = (treated_members * filled_outcome[None, :]).sum(axis=1) / np.where(n_treated > 0, n_treated, np.nan)
        mean_control = (control_members * filled_outcome[None, :]).sum(axis=1) / np.where(n_control > 0, n_control, np.nan)
    return pd.DataFrame({
        "n_treated_in_group": n_treated,
        "n_control_in_group": n_control,
        "mean_outcome_treated_members": mean_treated,
        "mean_outcome_control_members": mean_control,
        "cate": mean_treated - mean_control,
    })


def match_group_radius(scaled_covariates, weights, in_group):
    """Largest stretched distance from each tract to a member of its match group.

    Distance = sqrt(sum_p (w_p * (x_jp - x_ip))**2) with the fold-averaged weights w, the
    metric MALTS matched on. The draft called this the match group's "diameter"; it is
    measured from the tract, so it is a radius.
    """
    stretched = np.asarray(scaled_covariates, dtype=float) * np.asarray(weights, dtype=float)[None, :]
    radius = np.full(len(stretched), np.nan)
    for unit in range(len(stretched)):
        members = in_group[unit]
        if members.any():
            radius[unit] = np.sqrt(((stretched[members] - stretched[unit]) ** 2).sum(axis=1)).max()
    return radius


def pruning_threshold(radius, n_sd=2.0):
    """Pruning rule from the draft: drop match groups whose radius exceeds mean + n_sd * SD."""
    return float(np.nanmean(radius) + n_sd * np.nanstd(radius, ddof=1))


def cate_variance_heuristic(covariate_frame, cate, random_state=42):
    """Var(CATE_i) heuristic from the draft: ((q_0.975 - q_0.025) / 4)**2.

    The quantiles come from gradient-boosting quantile regressions of the CATEs on the
    covariates; (q_0.975 - q_0.025) / 4 approximates one standard deviation. NaN where the
    CATE is NaN.
    """
    has_cate = ~np.isnan(cate)
    X = np.asarray(covariate_frame, dtype=float)
    variance = np.full(len(cate), np.nan)
    lower_model = GradientBoostingRegressor(loss="quantile", alpha=0.025, random_state=random_state)
    upper_model = GradientBoostingRegressor(loss="quantile", alpha=0.975, random_state=random_state)
    lower_model.fit(X[has_cate], cate[has_cate])
    upper_model.fit(X[has_cate], cate[has_cate])
    spread = np.abs(upper_model.predict(X[has_cate]) - lower_model.predict(X[has_cate])) / 4
    variance[has_cate] = spread ** 2
    return variance


def ate_and_variance(cate, cate_variance, in_group, treated, outcome_variance, retained):
    """ATE over the retained tracts and its variance (Parikh et al. 2022 estimator, draft bugs fixed).

    Var(ATE) = (1/n^2) [ sum_i Var(CATE_i)
                         + sum_{i != k} s^2 (|T_i & T_k| / (|T_i| |T_k|) + |C_i & C_k| / (|C_i| |C_k|)) ]

    T_i and C_i are the treated and control members of i's match group, taken from the full
    match-group matrix (built before pruning); the sums run over the n retained tracts.
    s^2 = variance of the outcome across tracts. The overlap weights are elementwise
    products: the draft multiplied the matrices (np.matmul), which is not this formula.
    Returns a dict with the ATE, its variance and SE, and the two variance terms.
    """
    group = in_group[retained].astype(float)
    treated_members = group * treated[None, :]
    control_members = group * (~treated)[None, :]
    n_treated = treated_members.sum(axis=1)
    n_control = control_members.sum(axis=1)
    shared_treated = treated_members @ treated_members.T
    shared_control = control_members @ control_members.T
    overlap_weight = shared_treated / np.outer(n_treated, n_treated) + shared_control / np.outer(n_control, n_control)
    np.fill_diagonal(overlap_weight, 0.0)
    n_retained = int(retained.sum())
    diagonal_term = float(np.sum(cate_variance[retained]))
    covariance_term = float(outcome_variance * overlap_weight.sum())
    variance = (diagonal_term + covariance_term) / n_retained ** 2
    return {
        "ate": float(np.mean(cate[retained])),
        "variance": variance,
        "se": float(np.sqrt(variance)),
        "n_tracts": n_retained,
        "sum_cate_variances": diagonal_term,
        "sum_covariances": covariance_term,
        "outcome_variance": float(outcome_variance),
    }


# ----------------------------------------------------------------------------------------
# 3. Diagnostics
# ----------------------------------------------------------------------------------------
def covariate_balance(covariate_frame, treated, in_group, retained):
    """Standardized mean differences (SMD) before and after matching, per covariate.

    Before: (mean of treated tracts - mean of control tracts) / pooled SD.
    After:  mean over retained tracts i of (mean of i's treated members - mean of i's control
            members) / the same pooled SD. This is the comparison the ATE averages over.
    Pooled SD = sqrt((Var_treated + Var_control) / 2), from the full sample before matching.
    """
    X = covariate_frame.to_numpy(dtype=float)
    treated_rows, control_rows = X[treated], X[~treated]
    pooled_sd = np.sqrt((treated_rows.var(axis=0, ddof=1) + control_rows.var(axis=0, ddof=1)) / 2)
    group = in_group[retained].astype(float)
    treated_members = group * treated[None, :]
    control_members = group * (~treated)[None, :]
    mean_treated_members = (treated_members @ X) / treated_members.sum(axis=1, keepdims=True)
    mean_control_members = (control_members @ X) / control_members.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        smd_before = (treated_rows.mean(axis=0) - control_rows.mean(axis=0)) / pooled_sd
        smd_after = (mean_treated_members - mean_control_members).mean(axis=0) / pooled_sd
    return pd.DataFrame({
        "mean_treated_before": treated_rows.mean(axis=0),
        "mean_control_before": control_rows.mean(axis=0),
        "smd_before": smd_before,
        "mean_treated_members_after": mean_treated_members.mean(axis=0),
        "mean_control_members_after": mean_control_members.mean(axis=0),
        "smd_after": smd_after,
        "pooled_sd": pooled_sd,
    }, index=pd.Index(covariate_frame.columns, name="covariate"))


def control_reuse(in_group, treated, retained, geoids):
    """How often each control tract serves in the match groups of retained tracts."""
    retained_treated = retained & treated
    return pd.DataFrame({
        "GEOID": geoids[~treated],
        "groups_of_retained_treated_tracts": in_group[retained_treated][:, ~treated].sum(axis=0),
        "groups_of_all_retained_tracts": in_group[retained][:, ~treated].sum(axis=0),
    })


# ----------------------------------------------------------------------------------------
# 4. Ring analysis
# ----------------------------------------------------------------------------------------
def sample_points_on_lines(lines, n_points, random_generator):
    """Draw points uniformly by length along a set of line geometries; empty array if no length."""
    parts = shapely.get_parts(np.asarray(lines))
    parts = parts[shapely.get_type_id(parts) == 1]  # LineStrings only
    lengths = shapely.length(parts)
    if len(parts) == 0 or lengths.sum() <= 0:
        return np.empty((0, 2))
    chosen = random_generator.choice(len(parts), size=n_points, replace=True, p=lengths / lengths.sum())
    distances = random_generator.uniform(0, 1, size=n_points) * lengths[chosen]
    points = shapely.line_interpolate_point(parts[chosen], distances)
    return shapely.get_coordinates(points)


def ring_areas_m2(center_xy, ring_edges_m, city_polygon):
    """Area (m^2) of each ring inside `city_polygon`, for each center.

    The notebooks pass the city limits intersected with the 792 city tracts: the area the
    incident data cover. Rings that reach past the city limits, into Lake Michigan (the city
    polygon follows the shoreline) or into tracts outside the study area are clipped, because
    no incident there is in the data.
    """
    full_area = np.pi * (ring_edges_m[1:] ** 2 - ring_edges_m[:-1] ** 2)
    areas = np.tile(full_area, (len(center_xy), 1))
    points = shapely.points(center_xy)
    shapely.prepare(city_polygon)
    near_edge = shapely.distance(points, city_polygon.boundary) < ring_edges_m[-1]
    if near_edge.any():
        near_points = points[near_edge]
        disks = [shapely.intersection(shapely.buffer(near_points, radius, quad_segs=32), city_polygon)
                 if radius > 0 else None for radius in ring_edges_m]
        disk_areas = [np.zeros(near_edge.sum()) if disk is None else shapely.area(disk) for disk in disks]
        areas[near_edge] = np.column_stack([disk_areas[r + 1] - disk_areas[r] for r in range(len(ring_edges_m) - 1)])
    return areas


def ring_crime_density(center_xy, crime_xy, ring_edges_m, city_polygon, years):
    """Violent incidents per km^2 per year in each ring around each center (n_centers x n_rings).

    A ring with no area inside `city_polygon` gets NaN, not 0/0.
    """
    tree = cKDTree(crime_xy)
    neighbor_lists = tree.query_ball_point(center_xy, r=ring_edges_m[-1])
    counts = np.zeros((len(center_xy), len(ring_edges_m) - 1))
    for row, neighbors in enumerate(neighbor_lists):
        if neighbors:
            distances = np.hypot(*(crime_xy[neighbors] - center_xy[row]).T)
            counts[row] = np.histogram(distances, bins=ring_edges_m)[0]
    areas_km2 = ring_areas_m2(center_xy, ring_edges_m, city_polygon) / 1e6
    density = np.full(counts.shape, np.nan)
    np.divide(counts, areas_km2 * years, out=density, where=areas_km2 > 0)
    return density


def ring_cate_and_ate(ring_outcomes, in_group, treated, retained, covariate_frame, ring_labels, random_state=42):
    """Per ring: tract CATEs and the ATE with its variance, reusing the tract-level match groups.

    ``ring_outcomes`` is n x n_rings (NaN where a tract has no ring outcome). Members without
    a ring outcome are left out of the group means and of the overlap counts.
    Returns (tract-level long table, one row per ring with the ATE).
    """
    tract_rows, ate_rows = [], []
    for ring_index, ring_label in enumerate(ring_labels):
        outcome = ring_outcomes[:, ring_index]
        has_outcome = ~np.isnan(outcome)
        ring_group = in_group & has_outcome[None, :]
        cates = cate_by_tract(ring_group, outcome, treated)
        cate = cates["cate"].to_numpy()
        cate_variance = cate_variance_heuristic(covariate_frame, cate, random_state=random_state)
        ring_retained = retained & ~np.isnan(cate)
        estimate = ate_and_variance(cate, cate_variance, ring_group, treated, np.nanvar(outcome, ddof=1), ring_retained)
        estimate.update({
            "ring": ring_label, "ring_index": ring_index,
            "mean_density_treated_members": float(cates.loc[ring_retained, "mean_outcome_treated_members"].mean()),
            "mean_density_control_members": float(cates.loc[ring_retained, "mean_outcome_control_members"].mean()),
        })
        ate_rows.append(estimate)
        cates.insert(0, "ring", ring_label)
        cates["cate_variance"] = cate_variance
        cates["retained"] = ring_retained
        tract_rows.append(cates)
    return tract_rows, pd.DataFrame(ate_rows)


# ----------------------------------------------------------------------------------------
# 5. Figures (each saves a PNG and returns the figure)
# ----------------------------------------------------------------------------------------
def _save(fig, path):
    fig.savefig(path, facecolor="white")
    return fig


def plot_cate_violin(cate_table, ate_row, structure_label, unit_label, path):
    """Violins of tract CATEs (retained tracts) for treated, control and all tracts, with the ATE and 95% CI."""
    retained = cate_table.loc[cate_table["retained"]]
    groups = [("Treated tracts", retained.loc[retained["treated"], "cate"], TREATED_COLOR),
              ("Control tracts", retained.loc[~retained["treated"], "cate"], CONTROL_COLOR),
              ("All retained tracts", retained["cate"], TEXT_SECONDARY)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    parts = ax.violinplot([values.to_numpy() for _, values, _ in groups], positions=[0, 1, 2],
                          showmedians=True, showextrema=False, widths=0.8)
    for body, (_, _, color) in zip(parts["bodies"], groups):
        body.set_facecolor(color); body.set_edgecolor(color); body.set_alpha(0.35)
    parts["cmedians"].set_color(TEXT_PRIMARY)
    ate, low, high = ate_row["ate"], ate_row["ci95_low"], ate_row["ci95_high"]
    ax.errorbar([2], [ate], yerr=[[ate - low], [high - ate]], fmt="o", color=TEXT_PRIMARY, markersize=7,
                capsize=5, linewidth=2, zorder=5)
    ax.annotate(f"ATE {ate:.2f}\n95% CI [{low:.2f}, {high:.2f}]", xy=(2, ate), xytext=(2.45, ate),
                va="center", fontsize=9, color=TEXT_PRIMARY, annotation_clip=False)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.set_xticks([0, 1, 2], [f"{name}\n(n = {len(values)})" for name, values, _ in groups])
    ax.set_xlim(-0.6, 3.1)
    ax.set_ylabel(f"CATE ({unit_label})")
    ax.set_title(f"{structure_label}: distribution of tract CATEs after pruning\n"
                 "line = median; black point and bar = ATE and its 95% CI")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


def plot_cate_vs_radius(cate_table, threshold, structure_label, unit_label, path):
    """Match-group radius (x) vs CATE (y), treated and control, pruned tracts hollow, threshold line."""
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for is_treated, color, name in [(False, CONTROL_COLOR, "Control"), (True, TREATED_COLOR, "Treated")]:
        rows = cate_table.loc[cate_table["treated"] == is_treated]
        kept, cut = rows.loc[rows["retained"]], rows.loc[~rows["retained"]]
        ax.scatter(kept["match_group_radius"], kept["cate"], s=22, color=color, alpha=0.75,
                   edgecolor="white", linewidth=0.5, label=f"{name} tracts (retained, n = {len(kept)})")
        ax.scatter(cut["match_group_radius"], cut["cate"], s=26, facecolor="none", edgecolor=color,
                   linewidth=1.2, label=f"{name} tracts (pruned, n = {len(cut)})")
    ax.axvline(threshold, color=TEXT_PRIMARY, linestyle="--", linewidth=1.5)
    ax.annotate(f"pruning threshold\nmean + 2 SD = {threshold:.3f}", xy=(threshold, 1), xycoords=("data", "axes fraction"),
                xytext=(6, -4), textcoords="offset points", va="top", fontsize=9, color=TEXT_PRIMARY)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_xlabel("Match-group radius (largest stretched distance to a group member)")
    ax.set_ylabel(f"CATE ({unit_label})")
    ax.set_title(f"{structure_label}: CATE vs match-group radius")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def plot_treatment_map(tracts, city_boundary, structure_points, excluded_points, structure_label, path):
    """Map of treated, control, pruned and dropped tracts with structure locations.

    ``tracts`` needs a ``map_group`` column with values: treated, control, dropped, outside.
    and a boolean ``pruned`` column.
    """
    fills = {"treated": TREATED_COLOR, "control": CONTROL_COLOR, "dropped": DROPPED_FILL, "outside": NEUTRAL_FILL}
    fig, ax = plt.subplots(figsize=(7.5, 9))
    for group, color in fills.items():
        rows = tracts.loc[tracts["map_group"] == group]
        if len(rows):
            rows.plot(ax=ax, color=color, edgecolor="white", linewidth=0.3, alpha=0.85 if group in ("treated", "control") else 1)
    pruned = tracts.loc[tracts["pruned"]]
    if len(pruned):
        pruned.plot(ax=ax, facecolor="none", edgecolor=TEXT_PRIMARY, linewidth=0.8, hatch="////")
    city_boundary.boundary.plot(ax=ax, color=TEXT_SECONDARY, linewidth=0.8)
    if len(structure_points):
        structure_points.plot(ax=ax, color=TEXT_PRIMARY, markersize=7, zorder=5)
    if len(excluded_points):
        excluded_points.plot(ax=ax, color=TEXT_PRIMARY, marker="x", markersize=18, linewidth=1, zorder=5)
    counts = tracts["map_group"].value_counts()
    handles = [Patch(facecolor=TREATED_COLOR, label=f"Treated tract (n = {counts.get('treated', 0)})"),
               Patch(facecolor=CONTROL_COLOR, label=f"Control tract (n = {counts.get('control', 0)})"),
               Patch(facecolor="white", edgecolor=TEXT_PRIMARY, hatch="////", label=f"Pruned (n = {int(tracts['pruned'].sum())})"),
               Patch(facecolor=DROPPED_FILL, label=f"Control dropped: partial exposure (n = {counts.get('dropped', 0)})"),
               Patch(facecolor=NEUTRAL_FILL, label=f"Not in sample (n = {counts.get('outside', 0)})"),
               Line2D([], [], marker="o", color=TEXT_PRIMARY, linestyle="none", markersize=4, label="Included structure"),
               Line2D([], [], marker="x", color=TEXT_PRIMARY, linestyle="none", markersize=6, label="Excluded structure")]
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    ax.set_axis_off()
    ax.set_title(f"{structure_label}: treated and control tracts")
    return _save(fig, path)


def plot_cate_map(tracts, city_boundary, structure_label, unit_label, path):
    """Choropleth of tract CATEs (retained tracts), diverging around zero."""
    fig, ax = plt.subplots(figsize=(7.5, 9))
    tracts.plot(ax=ax, color=NEUTRAL_FILL, edgecolor="white", linewidth=0.3)
    shown = tracts.loc[tracts["cate"].notna()]
    limit = float(np.nanpercentile(np.abs(shown["cate"]), 98)) or 1.0
    shown.plot(ax=ax, column="cate", cmap=DIVERGING_CMAP, norm=mcolors.TwoSlopeNorm(0, -limit, limit),
               edgecolor="white", linewidth=0.3, legend=True,
               legend_kwds={"label": f"CATE ({unit_label}); color scale capped at ±{limit:.1f}", "shrink": 0.6})
    city_boundary.boundary.plot(ax=ax, color=TEXT_SECONDARY, linewidth=0.8)
    ax.legend(handles=[Patch(facecolor=NEUTRAL_FILL, label="Pruned or not analyzed")], loc="lower left", fontsize=8)
    ax.set_axis_off()
    ax.set_title(f"{structure_label}: tract CATEs after pruning")
    return _save(fig, path)


def plot_malts_weights(weight_summary, structure_label, path):
    """Learned MALTS stretch per covariate: fold mean (bar) and fold min-max (whisker)."""
    ordered = weight_summary.sort_values("mean_weight")
    fig, ax = plt.subplots(figsize=(7, 0.26 * len(ordered) + 1.5))
    positions = np.arange(len(ordered))
    ax.barh(positions, ordered["mean_weight"], color=CONTROL_COLOR, height=0.65)
    ax.errorbar(ordered["mean_weight"], positions,
                xerr=[ordered["mean_weight"] - ordered["min_weight"], ordered["max_weight"] - ordered["mean_weight"]],
                fmt="none", ecolor=TEXT_PRIMARY, elinewidth=1, capsize=2)
    ax.axvline(1.0, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.annotate("starting value (1)", xy=(1.0, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", va="top", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(positions, ordered.index)
    ax.set_xlabel("Learned stretch (metric weight); bar = mean over folds, whisker = fold min to max")
    ax.set_title(f"{structure_label}: MALTS covariate weights")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def plot_covariate_balance(balance, structure_label, path):
    """Love plot: |SMD| before and after matching, per covariate."""
    ordered = balance.assign(abs_before=balance["smd_before"].abs(), abs_after=balance["smd_after"].abs()).sort_values("abs_before")
    fig, ax = plt.subplots(figsize=(7, 0.26 * len(ordered) + 1.5))
    positions = np.arange(len(ordered))
    ax.hlines(positions, ordered["abs_after"], ordered["abs_before"], color=GRID_COLOR, linewidth=2)
    ax.scatter(ordered["abs_before"], positions, s=40, facecolor="white", edgecolor=TEXT_SECONDARY, linewidth=1.5,
               label="Before matching (treated vs all controls)", zorder=3)
    ax.scatter(ordered["abs_after"], positions, s=40, color=TEXT_PRIMARY, label="After matching (within match groups)", zorder=4)
    ax.axvline(0.1, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.annotate("0.1", xy=(0.1, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2), textcoords="offset points",
                va="top", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(positions, ordered.index)
    ax.set_xlabel("Absolute standardized mean difference")
    ax.set_title(f"{structure_label}: covariate balance")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def plot_ring_effects(ring_ate, structure_label, path):
    """Top: mean crime density around treated vs matched control locations by ring.
    Bottom: per-ring ATE (treated - control) with its 95% CI band. Two panels, one y-scale each."""
    midpoints = ring_ate["ring_midpoint_m"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    top.plot(midpoints, ring_ate["mean_density_treated_members"], color=TREATED_COLOR, marker="o", markersize=5,
             label="Around structures (treated members)")
    top.plot(midpoints, ring_ate["mean_density_control_members"], color=CONTROL_COLOR, marker="o", markersize=5,
             label="Around control street points (control members)")
    top.legend(loc="upper right", fontsize=8)
    top.set_ylabel("Violent incidents\nper km² per year")
    top.set_title(f"{structure_label}: violent crime density by distance (match-group means)")
    top.set_ylim(bottom=0)
    bottom.fill_between(midpoints, ring_ate["ci95_low"], ring_ate["ci95_high"], color=TEXT_SECONDARY, alpha=0.2, linewidth=0,
                        label="95% CI")
    bottom.plot(midpoints, ring_ate["ate"], color=TEXT_PRIMARY, marker="o", markersize=5, label="ATE (treated − control)")
    bottom.axhline(0, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    bottom.set_ylabel("Difference, incidents\nper km² per year")
    bottom.set_xlabel("Ring (m from the structure or control point); points at ring midpoints")
    bottom.set_xticks(midpoints, ring_ate["ring"], fontsize=8)
    bottom.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def plot_matching_diagnostics(cate_table, reuse, structure_label, path):
    """Left: match-group sizes (treated and control members). Right: how often controls are reused."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    retained = cate_table.loc[cate_table["retained"]]
    bins = np.arange(0, max(retained["n_treated_in_group"].max(), retained["n_control_in_group"].max()) + 3) - 0.5
    left.hist(retained["n_control_in_group"], bins=bins, color=CONTROL_COLOR, alpha=0.7, label="Control members")
    left.hist(retained["n_treated_in_group"], bins=bins, color=TREATED_COLOR, alpha=0.7, label="Treated members")
    left.set_xlabel("Members in a retained tract's match group")
    left.set_ylabel("Tracts")
    left.set_title("Match-group sizes")
    left.legend(fontsize=8)
    used = reuse["groups_of_retained_treated_tracts"]
    right.hist(used, bins=np.arange(0, used.max() + 2) - 0.5, color=CONTROL_COLOR)
    right.set_xlabel("Retained treated tracts whose group includes the control")
    right.set_ylabel("Control tracts")
    right.set_title(f"Control reuse (unused: {(used == 0).sum()}, max: {used.max()})")
    fig.suptitle(f"{structure_label}: matching diagnostics", color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)
