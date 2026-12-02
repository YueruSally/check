#!/usr/bin/env python3
"""Assemble the frozen gateway comparisons using the completed E1 baselines."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from render_trip_revision_e4 import CASES, FAMILIES
from run_final_results_addenda import read_csv, write_csv
from run_trip_revision import (
    ACCESS, COST, COST_TOL_USD, SUPPLEMENT, TIME, TIME_TOL_H, archive, baseline_settings,
)


ANALYSIS = Path("analysis/v33_service_choice_supplementary")
ENDPOINT_FILES = {
    **{family: path for family, (path, _, _) in FAMILIES.items()},
    "Cost sensitivity": SUPPLEMENT / "cost_sensitivity/exact_endpoint_summary.csv",
    "Demand scale": SUPPLEMENT / "demand_scale/exact_endpoint_summary.csv",
    "Release patterns": SUPPLEMENT / "release_robustness/exact_endpoint_summary.csv",
    "Undisrupted calibration": SUPPLEMENT / "baseline_sensitivity/exact_endpoint_summary.csv",
    "Zero penalty baseline": ANALYSIS / "final_results_addenda/matched_zero_penalty_baselines.csv",
}
EPSILON_FILE = ANALYSIS / "epsilon_tradeoffs/epsilon_tradeoff_comparison.csv"
COST_FIRST = "min_cost_then_time"
TIME_FIRST = "min_time_then_cost"


def endpoint_pairs(path):
    pairs = {}
    for row in archive(path):
        key = row["case_id"], row["condition_id"], row["endpoint"]
        access = row["gateway_access"]
        pair = pairs.setdefault(key, {})
        if access in pair:
            raise ValueError(f"Duplicate result in {path}: {key}, {access}")
        pair[access] = row
    if any(set(pair) != set(ACCESS) for pair in pairs.values()):
        raise ValueError(f"Unmatched results in {path}")
    return pairs


def e1_baselines(path, number_of_pairs):
    pairs = endpoint_pairs(path)
    index = {}
    for (case, _, endpoint), pair in pairs.items():
        a = pair["allowed"]
        settings = a["sensitivity_dimension"], float(a["sensitivity_multiplier"])
        r = pair["restricted"]
        if settings != (r["sensitivity_dimension"], float(r["sensitivity_multiplier"])):
            raise ValueError(f"Mismatched cost or demand setting in {path}: {case}, {endpoint}")
        if any(float(row["uswc_delay_h"]) != 0 or float(row["uswc_capacity_multiplier"]) != 1
               for row in pair.values()):
            raise ValueError(f"Nonzero disruption in matched E1 baseline: {path}, {case}, {endpoint}")
        key = case, *settings, endpoint
        if key in index:
            raise ValueError(f"Duplicate E1 baseline in {path}: {key}")
        index[key] = pair
    if len(index) != number_of_pairs:
        raise ValueError(f"Expected {number_of_pairs} E1 baseline pairs in {path}, found {len(index)}")
    return index


def paired_row(family, source, pair, baseline):
    allowed, restricted = (pair[side] for side in ACCESS)
    base_allowed, base_restricted = (baseline[side] for side in ACCESS)
    row = {
        "family": family,
        **{field: allowed[field] for field in ("case_id", "condition_id", "endpoint")},
        "delay_h": float(allowed["uswc_delay_h"]),
        "ny_nj_share": float(allowed["ny_nj_share"]),
        "release_instance_id": allowed.get("release_instance_id", ""),
        "setting": allowed.get("sensitivity_dimension", allowed.get("calibration_dimension", "")),
        "setting_value": allowed.get("sensitivity_multiplier", allowed.get("calibration_value", "")),
        "demand_multiplier": allowed.get("demand_multiplier", ""),
        "source": str(source),
        "allowed_id": allowed["validation_id"],
        "restricted_id": restricted["validation_id"],
        "baseline_allowed_id": base_allowed["validation_id"],
        "baseline_restricted_id": base_restricted["validation_id"],
    }
    for name, field, tolerance in (("cost_usd", COST, COST_TOL_USD),
                                   ("mean_time_h", TIME, TIME_TOL_H)):
        raw_value = float(restricted[field]) - float(allowed[field])
        normal_value = float(base_restricted[field]) - float(base_allowed[field])
        delta = raw_value - normal_value
        row.update({
            f"scenario_access_{name}": raw_value,
            f"baseline_access_{name}": normal_value,
            f"incremental_access_{name}": delta,
            f"incremental_sign_{name}": (
                "within_reporting_tolerance" if abs(delta) <= tolerance else
                "negative_baseline_benefit_larger" if delta < 0 else "positive"
            ),
        })
    return row


def build_pairs(e1_root):
    costs = e1_baselines(e1_root / "e1_costs/baseline_endpoints.csv", 45)
    demand = e1_baselines(e1_root / "e1_demand/baseline_endpoints.csv", 12)
    archive_pairs = {family: endpoint_pairs(path) for family, path in ENDPOINT_FILES.items()}
    reference = archive_pairs["Core"]
    zero_penalty = archive_pairs["Zero penalty baseline"]
    releases = {
        (case, pair["allowed"]["release_instance_id"], endpoint): pair
        for (case, _, endpoint), pair in archive_pairs["Release patterns"].items()
        if float(pair["allowed"]["uswc_delay_h"]) == 0
    }
    rows = []
    for family, pairs in archive_pairs.items():
        for (case, _, endpoint), pair in sorted(pairs.items()):
            allowed = pair["allowed"]
            baseline = reference[case, "delay_0h", endpoint]
            if family == "Cost sensitivity":
                if float(allowed["sensitivity_multiplier"]) == 1:
                    continue
                key = baseline_settings(allowed, "costs")
                baseline = costs[key] if key else zero_penalty[case, "delay_0h_penalty_000pct", endpoint]
            elif family == "Demand scale":
                baseline = demand[baseline_settings(allowed, "demand")]
            elif family == "Release patterns":
                baseline = releases[case, allowed["release_instance_id"], endpoint]
            elif family in ("Undisrupted calibration", "Zero penalty baseline"):
                if (allowed.get("calibration_dimension") == "usec_ocean_cost_multiplier"
                        and float(allowed["calibration_value"]) == 1):
                    continue
                baseline = pair
            rows.append(paired_row(family, ENDPOINT_FILES[family], pair, baseline))
    if len(rows) != 799:
        raise ValueError(f"Expected 799 distinct archived endpoint pairs, found {len(rows)}")
    return rows


def render(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(9.3, 5.7), sharex=True, layout="constrained")
    families = ("Cost sensitivity", "Demand scale", "Release patterns")
    styles = {"D1": ("o", "#2166ac"), "D2": ("s", "#b35806"), "D3": ("^", "#1b7837")}
    for line, (endpoint, metric, divisor) in enumerate(
        ((COST_FIRST, "cost_usd", 1e6), (TIME_FIRST, "mean_time_h", 1))
    ):
        for col, family in enumerate(families):
            ax = axes[line, col]
            ax.axhline(0, color="0.56", linewidth=0.7)
            ax.axvline(10, color="0.56", linewidth=0.7, linestyle="--")
            for case, name in CASES.items():
                selected = [r for r in rows if (r["family"], r["endpoint"], r["case_id"])
                            == (family, endpoint, case)]
                values = [
                    0.0 if r[f"incremental_sign_{metric}"] == "within_reporting_tolerance"
                    else r[f"incremental_access_{metric}"] / divisor
                    for r in selected
                ]
                marker, colour = styles[case]
                ax.scatter([100 * r["ny_nj_share"] for r in selected], values, label=name,
                           s=22, marker=marker, edgecolors=colour, facecolors="none",
                           linewidths=0.8, alpha=0.8, zorder=3)
            if line == 0:
                ax.set_title(family, loc="left")
            ax.grid(axis="y", color="0.91", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-4, 104)
            ax.set_xticks((0, 25, 50, 75, 100))
    axes[0, 0].set_ylabel("Incremental cost value (USD million)")
    axes[1, 0].set_ylabel("Incremental time value (h)")
    fig.supxlabel("Share of freight routed through NYNJ (%)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    for suffix in ("pdf", "svg"):
        fig.savefig(output / f"supplementary_share_and_incremental_value.{suffix}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-root", type=Path, default=Path("results/trip_revision"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = build_pairs(args.e1_root)
    epsilon = read_csv(EPSILON_FILE)
    write_csv(args.output / "archived_endpoint_pairs.csv", rows)
    write_csv(args.output / "common_cap_comparisons.csv", epsilon)
    render(rows, args.output)
    print(f"E4 appendix: {len(rows)} endpoint pairs {dict(Counter(row['family'] for row in rows))}")
    print(f"Common time caps: {len(epsilon)} comparisons, "
          f"{sum(int(row['restricted_proven_infeasible']) for row in epsilon)} proven infeasible without NYNJ")
    for endpoint, metric in ((COST_FIRST, "cost_usd"), (TIME_FIRST, "mean_time_h")):
        negative = Counter(r["family"] for r in rows if r["endpoint"] == endpoint
                           and r[f"incremental_sign_{metric}"] == "negative_baseline_benefit_larger")
        print(f"Negative incremental {metric} beyond reporting tolerance: {dict(negative)}")
    print("Penalty sensitivity, minimum-cost endpoint (cost in USD)")
    for row in rows:
        if (row["family"], row["endpoint"], row["setting"]) == (
            "Cost sensitivity", COST_FIRST, "tardiness_penalty"
        ) and float(row["setting_value"]) in (0.0, 2.0):
            print(row["case_id"], row["setting_value"],
                  f"share={100 * row['ny_nj_share']:.2f}%",
                  f"undisrupted={row['baseline_access_cost_usd']:.2f}",
                  f"disrupted={row['scenario_access_cost_usd']:.2f}",
                  f"incremental={row['incremental_access_cost_usd']:.2f}")


if __name__ == "__main__":
    main()
