#!/usr/bin/env python3
"""Plot the share and incremental cost value of NYNJ in the TRIP main analysis."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from run_trip_revision import ACCESS, CORE, COST, COST_TOL_USD, SUPPLEMENT, archive
from run_final_results_addenda import write_csv


CASES = {"D1": "Chicago", "D2": "Memphis", "D3": "Columbus"}
FAMILIES = {
    "Core": (CORE / "full_exact_endpoint_summary.csv", "o", "#2166ac"),
    "Local inland": (
        SUPPLEMENT / "local_inland_bottleneck/exact_endpoint_summary.csv", "s", "#b35806"
    ),
    "Regional inland": (
        SUPPLEMENT / "regional_inland_capacity/exact_endpoint_summary.csv", "^", "#1b7837"
    ),
}


def cost_pairs(path):
    pairs = {}
    for row in archive(path):
        if row["endpoint"] != "min_cost_then_time":
            continue
        key = row["case_id"], row["condition_id"]
        sides = pairs.setdefault(key, {})
        access = row["gateway_access"]
        if access in sides:
            raise RuntimeError(f"Duplicate gateway result for {key}, {access} in {path}")
        sides[access] = row
    if any(set(sides) != set(ACCESS) for sides in pairs.values()):
        raise RuntimeError(f"Unmatched gateway results in {path}")
    return pairs


def incremental_rows():
    core_path = FAMILIES["Core"][0]
    core_pairs = cost_pairs(core_path)
    rows = []
    for family, (path, _, _) in FAMILIES.items():
        pairs = core_pairs if path == core_path else cost_pairs(path)
        for (case, condition), pair in sorted(pairs.items()):
            baseline = core_pairs[case, "delay_0h"]
            allowed, restricted = (pair[access] for access in ACCESS)
            baseline_allowed, baseline_restricted = (baseline[access] for access in ACCESS)
            value = float(restricted[COST]) - float(allowed[COST])
            baseline_value = float(baseline_restricted[COST]) - float(baseline_allowed[COST])
            incremental_value = value - baseline_value
            rows.append({
                "family": family,
                "case_id": case,
                "condition_id": condition,
                "endpoint": "min_cost_then_time",
                "delay_h": float(allowed["uswc_delay_h"]),
                "ny_nj_share": float(allowed["ny_nj_share"]),
                "baseline_access_cost_usd": baseline_value,
                "scenario_access_cost_usd": value,
                "incremental_access_cost_usd": incremental_value,
                "within_reporting_tolerance": int(abs(incremental_value) <= COST_TOL_USD),
                "allowed_id": allowed["validation_id"],
                "restricted_id": restricted["validation_id"],
                "baseline_allowed_id": baseline_allowed["validation_id"],
                "baseline_restricted_id": baseline_restricted["validation_id"],
                "source": str(path),
            })
    return rows


def render(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.25), sharey=True, layout="constrained")
    for axis, (case, name) in zip(axes, CASES.items()):
        axis.set_title(name, loc="left")
        axis.axhline(0, color="0.55", linewidth=0.7)
        axis.axvline(10, color="0.55", linewidth=0.7, linestyle="--")
        for family, (_, marker, colour) in FAMILIES.items():
            selected = [row for row in rows if row["case_id"] == case and row["family"] == family]
            shares = [100 * row["ny_nj_share"] for row in selected]
            values = [
                0.0 if row["within_reporting_tolerance"]
                else row["incremental_access_cost_usd"] / 1e6
                for row in selected
            ]
            axis.scatter(
                shares, values, s=31, marker=marker, edgecolors=colour, facecolors="none",
                linewidths=0.9, alpha=0.85, label=family, zorder=3,
            )
        axis.set_xlim(-4, 104)
        axis.set_xticks((0, 25, 50, 75, 100))
        axis.grid(axis="y", color="0.91", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Incremental access value (USD million)")
    fig.supxlabel("Share of freight routed through NYNJ (%)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    for suffix in ("pdf", "svg"):
        fig.savefig(output / f"share_and_incremental_access_value.{suffix}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = incremental_rows()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "paired_cost_values.csv", rows)
    render(rows, args.output)
    print(f"E4 main figure: {len(rows)} cost-first pairs {dict(Counter(row['family'] for row in rows))}")
    print(f"Negative beyond USD {COST_TOL_USD:g}: "
          f"{sum(row['incremental_access_cost_usd'] < -COST_TOL_USD for row in rows)}")


if __name__ == "__main__":
    main()
