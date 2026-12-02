#!/usr/bin/env python3
"""Run the TRIP revision baselines, gateway comparison, cost audit or arrival check."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
from itertools import combinations
import math
from pathlib import Path
import platform

from china_us_multimodal.config import load_config
from china_us_multimodal.diagnostics import route_component_rows
from china_us_multimodal.domain import RouteAllocation
from china_us_multimodal.exact_endpoint import solve_lexicographic_endpoint
from china_us_multimodal.io import load_model_data, select_case
from china_us_multimodal.supplementary_design import ExactCondition, condition_config
from run_final_path_coverage import GATEWAYS, build_full_model, enumerate_case_paths
from run_final_results_addenda import require_fields, write_csv
from run_full_structural_cost_sensitivity import (
    SensitivitySpec,
    scaled_case_data,
    sensitivity_config,
)
from run_full_structural_epsilon_tradeoffs import solve_tradeoff
from run_full_structural_inland_bottleneck import InlandSpec, adjusted_case_data
from run_supplementary_core_exact import (
    ENDPOINTS,
    endpoint_payload,
    load_json,
    read_csv,
    write_json_atomic,
)


CORE = Path("results/v32_full_service_choice_core_exact")
SUPPLEMENT = Path("results/v33_service_choice_supplementary")
CASES = ("D1", "D2", "D3")
ACCESS = ("allowed", "restricted")
EXTRA_DEPARTURES = 2
COST_TOL_USD = 1.0
TIME_TOL_H = 1 / 3600
REF_LOW = 2 * 27_500 * 0.08 / (365 * 24)
REF_HIGH = 2 * 110_000 * 0.16 / (365 * 24)
REFERENCE = (
    "World Bank, Croatian Logistics, Table 3.23; "
    "in-transit inventory rates, harmonised to the project 2 TEU per FEU"
)
COST = "total_cost_usd"
TIME = "quantity_weighted_mean_delivery_time_h"
RETRY_FEASIBILITY_TOLERANCE = 1e-8


def solve_options(args):
    return {
        "time_limit_seconds": args.time_limit_seconds,
        "mip_relative_gap": 1e-8,
    }


def proven(row):
    return all(int(row.get(key) or 0) == 1 for key in (
        "lexicographic_proven", "evaluator_consistent", "feasible"
    ))


def archive(path):
    rows = read_csv(path)
    require_fields(rows, {"validation_id", "evaluator_consistent", COST, TIME}, path)
    if not all(proven(row) for row in rows):
        raise RuntimeError(f"Unproven or evaluator-inconsistent endpoint in {path}")
    if any(int(row["max_extra_service_departures"]) != EXTRA_DEPARTURES for row in rows):
        raise RuntimeError(f"Selectable-service settings differ in {path}")
    return rows


def model_for(data, config, enumerations):
    return build_full_model(
        data, config, enumerations, max_extra_service_departures=EXTRA_DEPARTURES
    )


def record_run(args):
    inputs = (args.config, *sorted(args.data.glob("*.csv")))
    if len(inputs) == 1:
        raise RuntimeError(f"No input tables found in {args.data}.")
    identity = {
        "experiment": args.experiment, "group": args.group,
        "case": args.case if args.experiment == "e2" else None,
        "delay_h": args.delay_h if args.experiment == "e2" else None,
        "time_cap_h": args.time_cap_h if args.experiment == "e2" else None,
        "max_extra_service_departures": EXTRA_DEPARTURES,
        "input_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in inputs},
    }
    path = args.output / "run_manifest.json"
    if path.exists() and load_json(path)["identity"] != identity:
        raise RuntimeError(f"Output belongs to a different run: {args.output}")
    write_json_atomic(path, {
        "identity": identity,
        "archive_revision": "721c529",
        "python": platform.python_version(),
        "scipy": version("scipy"),
        "solver_options": solve_options(args) if args.experiment != "e3" else None,
        "cost_reporting_tolerance_usd": COST_TOL_USD,
        "time_reporting_tolerance_h": TIME_TOL_H,
    })


def baseline_settings(row, suite):
    if suite == "costs":
        dimension = row["sensitivity_dimension"]
        multiplier = float(row["sensitivity_multiplier"])
        if multiplier == 1 or (
            dimension == "tardiness_penalty"
            and multiplier == 0
            and row["endpoint"] == "min_cost_then_time"
        ):
            return None
    else:
        dimension = "demand"
        multiplier = float(row["demand_multiplier"])
        if multiplier == 1:
            return None
    return row["case_id"], dimension, multiplier, row["endpoint"]


def evaluator_failed_after_optimal_solves(row):
    return (
        not row.get("evaluator_consistent")
        and tuple(call["status_code"] for call in row.get("solver_calls", ())) == (0, 0)
    )


def solve_baseline_endpoint(args, condition, side, endpoint, model, path_count, checkpoint, row):
    def solve(extra_options):
        result = solve_lexicographic_endpoint(
            model, primary_objective=dict(ENDPOINTS)[endpoint],
            **solve_options(args), **extra_options,
        )
        return endpoint_payload(
            condition=condition, gateway_access=side, endpoint=endpoint,
            model=model, result=result, max_paths_per_gateway=path_count,
        )

    if not evaluator_failed_after_optimal_solves(row):
        row = solve({})
    if evaluator_failed_after_optimal_solves(row):
        fields = (
            "solver_calls", "lexicographic_proven", "feasible", "violations",
            "evaluator_consistent", "evaluator_cost_abs_error", "evaluator_time_abs_error",
            "resource_max_abs_error_feu",
        )
        attempts = list(row.get("numerical_retry_attempts") or [
            {"options": {"presolve": True}, **{key: row[key] for key in fields}}
        ])
        for presolve in (True, False):
            options = {
                "presolve": presolve,
                "mip_feasibility_tolerance": RETRY_FEASIBILITY_TOLERANCE,
            }
            print(f"[{args.experiment.upper()} numerical retry] {checkpoint.stem} {options}", flush=True)
            row = solve(options)
            attempts.append({"options": options, **{key: row[key] for key in fields}})
            row["numerical_retry_attempts"] = attempts
            print(f"[{args.experiment.upper()} numerical retry] proven={int(proven(row))} "
                  f"cost_abs_error_usd={row['evaluator_cost_abs_error']}", flush=True)
            if proven(row):
                break
    return row


def run_e1(args, data, base, enumerations):
    folder = "cost_sensitivity" if args.group == "costs" else "demand_scale"
    source = SUPPLEMENT / folder / "exact_endpoint_summary.csv"
    disturbed = {}
    for row in archive(source):
        key = baseline_settings(row, args.group)
        if key is None:
            continue
        case_id, _, _, endpoint = key
        pair_id = (case_id, row["condition_id"], endpoint)
        sides = disturbed.setdefault(pair_id, {})
        side = row["gateway_access"]
        if side in sides:
            raise RuntimeError(f"Duplicate {(pair_id, side)}")
        sides[side] = (key, row)
    keys = sorted({key for sides in disturbed.values() for key, _ in sides.values()})
    expected = (45, 45) if args.group == "costs" else (12, 36)
    if (len(keys), len(disturbed)) != expected:
        raise RuntimeError(f"Unexpected baseline/pair counts: {len(keys)}, {len(disturbed)}")
    if any(
        set(sides) != set(ACCESS) or sides["allowed"][0] != sides["restricted"][0]
        for sides in disturbed.values()
    ):
        raise RuntimeError("Disrupted endpoints do not form matched pairs.")
    baselines = {}
    for index, key in enumerate(keys, start=1):
        case_id, dimension, multiplier, endpoint = key
        condition = ExactCondition(
            case_id, f"delay_0h_{dimension}_{round(multiplier * 100):03d}pct", "trip_e1"
        )
        spec = SensitivitySpec(condition, dimension, multiplier, 0.0)
        scaled = scaled_case_data(data[case_id], spec)
        for side in ACCESS:
            task = f"{case_id}_{condition.condition_id}_{side}_{endpoint}"
            checkpoint = args.output / "checkpoints" / f"{task}.json"
            row = load_json(checkpoint) if checkpoint.exists() else {}
            if not proven(row):
                if dimension == "demand":
                    config = condition_config(
                        base, condition, gateway_access=side,
                        demand_multiplier=multiplier,
                    )
                else:
                    config = sensitivity_config(base, spec, side)
                model, number_of_paths = model_for(scaled, config, enumerations[case_id])
                row = solve_baseline_endpoint(
                    args, condition, side, endpoint, model, number_of_paths, checkpoint, row,
                )
                row.update(
                    validation_id=task, sensitivity_dimension=dimension,
                    sensitivity_multiplier=multiplier,
                )
                write_json_atomic(checkpoint, row)
            print(f"[{index}/{len(keys)}] {task} proven={int(proven(row))}", flush=True)
            if not proven(row):
                raise RuntimeError(f"Unresolved endpoint; inspect {checkpoint}.")
            baselines[key, side] = row

    pairs = []
    for (case_id, condition_id, endpoint), sides in sorted(disturbed.items()):
        key, plus = sides["allowed"]
        _, minus = sides["restricted"]
        base_plus, base_minus = (baselines[key, side] for side in ACCESS)
        output = {
            "case_id": case_id, "condition_id": condition_id, "endpoint": endpoint,
            "dimension": key[1], "multiplier": key[2],
            "ny_nj_share": float(plus["ny_nj_share"]),
            "baseline_allowed_id": base_plus["validation_id"],
            "baseline_restricted_id": base_minus["validation_id"],
            "disrupted_allowed_id": plus["validation_id"],
            "disrupted_restricted_id": minus["validation_id"],
        }
        for metric, field, tolerance in (
            ("cost_usd", COST, COST_TOL_USD), ("mean_time_h", TIME, TIME_TOL_H)
        ):
            v0 = float(base_minus[field]) - float(base_plus[field])
            vd = float(minus[field]) - float(plus[field])
            delta = vd - v0
            output.update({
                f"baseline_access_{metric}": v0,
                f"disrupted_access_{metric}": vd,
                f"incremental_access_{metric}": delta,
                f"incremental_sign_{metric}": (
                    "within_reporting_tolerance" if abs(delta) <= tolerance
                    else "negative_baseline_benefit_larger" if delta < 0
                    else "positive"
                ),
            })
        pairs.append(output)
    write_csv(args.output / "baseline_endpoints.csv", [
        {key: value for key, value in row.items()
         if key not in ("allocations", "solver_calls", "numerical_retry_attempts")}
        for row in baselines.values()
    ])
    write_csv(args.output / "paired_incremental_values.csv", pairs)
    print(f"Completed E1 {args.group}: {len(keys)} baselines, {len(pairs)} comparisons.")


def nominal_routes(data, enumerations, delay):
    routes = []
    for (origin, destination, gateway), enumeration in enumerations.items():
        for label in enumeration.labels:
            arcs = [data.arcs[arc_id] for arc_id in label.arc_ids]
            transfers = [
                data.transfer_rules.get((current.origin, previous.mode, current.mode))
                for previous, current in zip(arcs, arcs[1:])
            ]
            duration = sum(arc.transit_time_h for arc in arcs) + sum(
                rule.duration_h for rule in transfers if rule is not None
            )
            known = delay if gateway != "ny_nj" else 0.0
            routes.append({
                "origin": origin, "destination": destination, "gateway": gateway,
                "route": "|".join(label.arc_ids), "nominal_h": duration,
                "known_delay_h": known, "adjusted_h": duration + known,
                "quote_usd_per_feu": sum(arc.cost_usd_per_feu for arc in arcs)
                + sum(rule.cost_usd_per_feu for rule in transfers if rule is not None),
            })
    return routes


def winners(routes, value):
    resolved = [
        (row["quote_usd_per_feu"] + value * row["adjusted_h"], row["gateway"])
        for row in routes
    ]
    best = min(score for score, _ in resolved)
    return tuple(sorted(gateway for gateway in {
        gateway for score, gateway in resolved if abs(score - best) <= 1e-7
    }))


def breakpoints(routes):
    points = set()
    for a, b in combinations(routes, 2):
        if a["gateway"] == b["gateway"] or a["adjusted_h"] == b["adjusted_h"]:
            continue
        v = (b["quote_usd_per_feu"] - a["quote_usd_per_feu"]) / (a["adjusted_h"] - b["adjusted_h"])
        if v >= 0.0 and {a["gateway"], b["gateway"]}.issubset(winners(routes, v)):
            points.add(v)
    return sorted(points)


def fix_gateway(config, gateway):
    return replace(config, scenario=replace(
        config.scenario, disabled_gateways=tuple(g for g in GATEWAYS if g != gateway)
    ))


def same_gateway(row, gateway):
    share_field = {"la_lb": "la_lb_share", "seattle_tacoma": "seattle_tacoma_share",
                   "ny_nj": "ny_nj_share"}[gateway]
    return abs(float(row.get(share_field) or 0.0) - 1.0) <= 1e-8


def assert_same_objectives(a, b):
    cost_difference = abs(float(a[COST]) - float(b[COST]))
    time_difference = abs(float(a[TIME]) - float(b[TIME]))
    if cost_difference > COST_TOL_USD or time_difference > TIME_TOL_H:
        raise RuntimeError(
            "Same-gateway check failed: "
            f"cost difference {cost_difference:.8g} USD, time difference {time_difference:.8g} h"
        )
    return {"cost_abs_difference_usd": cost_difference, "time_abs_difference_h": time_difference}


def run_e2(args, data, base, enumerations):
    case_id = args.case
    delay = args.delay_h
    case_data = data[case_id]
    case_enum = enumerations[case_id]
    zero = ExactCondition(case_id, "delay_0h", "trip_e2")
    zero_routes = nominal_routes(case_data, case_enum, 0.0)
    values_at_zero = [REF_LOW, REF_HIGH, *[
        x for x in breakpoints(zero_routes) if REF_LOW <= x <= REF_HIGH
    ]]
    nominal_zero = set().union(*(winners(zero_routes, v) for v in values_at_zero))
    baseline = next(row for row in archive(CORE / "full_exact_endpoint_summary.csv")
                    if row["case_id"] == case_id and row["condition_id"] == "delay_0h"
                    and row["gateway_access"] == "allowed" and row["endpoint"] == "min_cost_then_time")
    gateway = next((g for g in GATEWAYS if same_gateway(baseline, g)), None)
    zero_check = {
        "case_id": case_id, "gateway": gateway, "reference_id": baseline["validation_id"],
        "nominal_recommended_gateways": sorted(nominal_zero),
    }
    if gateway in nominal_zero:
        config = condition_config(base, zero, gateway_access="allowed")
        model, count = model_for(case_data, fix_gateway(config, gateway), case_enum)
        result = solve_lexicographic_endpoint(model, primary_objective="cost", **solve_options(args))
        fixed = endpoint_payload(
            condition=zero, gateway_access=gateway, endpoint="min_cost_then_time",
            model=model, result=result, max_paths_per_gateway=count,
        )
        if not proven(fixed) or not same_gateway(fixed, gateway):
            raise RuntimeError("Fixed-gateway control was not proven.")
        check = assert_same_objectives(baseline, fixed)
        zero_check.update(status="passed", fixed_gateway_result=fixed, **check)
        print(f"PASS E2 0 h same-gateway check ({case_id}, {gateway}): {check}", flush=True)
    else:
        zero_check["status"] = "not_applicable"
        print(f"E2 0 h same-gateway check not applicable ({case_id}): "
              f"archive={gateway}, nominal={sorted(nominal_zero)}", flush=True)
    write_json_atomic(args.output / "zero_delay_check.json", zero_check)

    routes = nominal_routes(case_data, case_enum, delay)
    points = breakpoints(routes)
    inside = sorted({REF_LOW, REF_HIGH, *(x for x in points if REF_LOW <= x <= REF_HIGH)})
    samples = sorted(set(inside + [(a + b) / 2 for a, b in zip(inside, inside[1:])]))
    recommended = set().union(*(winners(routes, v) for v in samples))
    write_csv(args.output / "nominal_routes.csv", routes)
    write_json_atomic(args.output / "nominal_gateway_rule.json", {
        "case_id": case_id, "delay_h": delay, "known_delay_included": True,
        "reference_usd_per_feu_hour": [REF_LOW, REF_HIGH], "reference": REFERENCE,
        "switching_values": [
            {"usd_per_feu_hour": x, "within_reference_range": REF_LOW <= x <= REF_HIGH,
             "tied_gateways": winners(routes, x)}
            for x in points
        ],
        "recommendations": [
            {"usd_per_feu_hour": v, "gateways": winners(routes, v)} for v in samples
        ],
    })
    multipliers = (0.5, 1.0, 1.5) if case_id == "D2" else (1.0,)
    rows = []
    for multiplier in multipliers:
        condition = ExactCondition(case_id, f"e2_delay_{delay:g}h_road_{multiplier:g}",
                                   "trip_e2", uswc_delay_h=delay)
        config = condition_config(base, condition, gateway_access="allowed")
        changed = case_data
        if case_id == "D2" and multiplier != 1:
            arc = case_data.arcs["us-d-02"]
            changed = adjusted_case_data(case_data, InlandSpec(
                condition, arc.id, multiplier, float(arc.capacity_feu_per_day)
            ))
        alternatives = [("full", config)]
        alternatives.extend((f"fixed_{g}", fix_gateway(config, g)) for g in sorted(recommended))
        if multiplier == 1:
            alternatives.append(("scheduled_no_capacity", replace(
                config, constraints=replace(config.constraints, enforce_capacity=False)
            )))
        paired = {}
        for name, alternative in alternatives:
            checkpoint = args.output / "checkpoints" / f"{condition.condition_id}_{name}.json"
            payload = load_json(checkpoint) if checkpoint.exists() else {}
            if payload.get("time_cap_h") != args.time_cap_h or not (
                payload.get("tradeoff_proven") or payload.get("stage_one_proven_infeasible")
            ):
                model, _ = model_for(changed, alternative, case_enum)
                payload = solve_tradeoff(
                    model=model, condition=condition, access=name, level=1,
                    time_cap_h=args.time_cap_h, relative_tolerance=1e-9,
                    absolute_tolerance=1e-6, **solve_options(args),
                )
                write_json_atomic(checkpoint, payload)
            print(f"E2 {case_id}: {condition.condition_id} {name} "
                  f"proven={payload['tradeoff_proven']} "
                  f"infeasible={payload['stage_one_proven_infeasible']}", flush=True)
            if not (payload["tradeoff_proven"] or payload["stage_one_proven_infeasible"]):
                raise RuntimeError(f"Unresolved E2 solve; inspect {checkpoint}.")
            paired[name] = payload
        full = paired["full"]
        for name, row in paired.items():
            if name.startswith("fixed_"):
                if full["stage_one_proven_infeasible"] and row["tradeoff_proven"]:
                    raise RuntimeError("A fixed-gateway solution must also be feasible in the full network.")
                if full["tradeoff_proven"] and same_gateway(full, name.removeprefix("fixed_")):
                    if not row["tradeoff_proven"]:
                        raise RuntimeError("The full solution uses the recommended gateway exclusively.")
                    assert_same_objectives(full, row)
            rows.append({
                "variant": name, "road_capacity_multiplier": multiplier,
                **{k: v for k, v in row.items() if k not in (
                    "allocations", "stage_one_call", "stage_two_call", "stage_two_attempts"
                )},
            })
    write_csv(args.output / "gateway_comparison.csv", rows)


def run_e3(args, data, base):
    source = CORE / "full_exact_endpoint_summary.csv"
    focal = {"D1": {"delay_288h"}, "D2": {"delay_288h"},
             "D3": {"delay_240h", "delay_264h"}}
    rows = [
        r for r in archive(source)
        if r["condition_id"] in focal[r["case_id"]] | {"delay_0h"}
    ]
    if len(rows) != 28:
        raise RuntimeError(f"Expected 28 archived endpoints, got {len(rows)}.")
    by_id = {r["validation_id"]: [] for r in rows}
    for r in read_csv(CORE / "full_exact_endpoint_allocations.csv"):
        if r["validation_id"] in by_id:
            by_id[r["validation_id"]].append(RouteAllocation(
                r["shipment_id"], float(r["quantity_feu"]), tuple(r["arc_ids"].split("|")),
                tuple(int(i) for i in r["service_departure_ranks"].split("|")),
            ))
    summaries = []
    for r in rows:
        condition = ExactCondition(
            r["case_id"], r["condition_id"], "trip_e3", uswc_delay_h=float(r["uswc_delay_h"])
        )
        config = condition_config(base, condition, gateway_access=r["gateway_access"])
        items = route_component_rows(data[r["case_id"]], by_id[r["validation_id"]], config)
        totals = {
            "transport_cost_usd": sum(float(item[field]) for item in items for field in (
                "china_inland_transport_cost_usd", "ocean_transport_cost_usd", "us_inland_transport_cost_usd"
            )),
            **{field: sum(float(item[field]) for item in items) for field in (
                "transfer_cost_usd", "holding_cost_usd", "processing_cost_usd", "tardiness_cost_usd"
            )},
        }
        quantity = sum(float(item["quantity_feu"]) for item in items)
        total = sum(totals.values())
        time = sum(float(i["lead_time_h"]) * float(i["quantity_feu"]) for i in items) / quantity
        if abs(total - float(r[COST])) > COST_TOL_USD or abs(time - float(r[TIME])) > TIME_TOL_H:
            raise RuntimeError(f"Archived allocation failed cost/time reconciliation: {r['validation_id']}")
        summaries.append({
            **{k: r[k] for k in ("validation_id", "case_id", "condition_id", "gateway_access", "endpoint")},
            **totals, COST: total, TIME: time,
            "tardiness_feu_h": sum(float(i["tardiness_h"]) * float(i["quantity_feu"]) for i in items),
        })
    write_csv(args.output / "cost_and_tardiness.csv", summaries)
    print(f"Completed E3: {len(summaries)} reconciled archived endpoints.")


def run_e5_zero(args, data, base, enumerations):
    reference = {
        (row["case_id"], row["gateway_access"], row["endpoint"]): row
        for row in archive(CORE / "full_exact_endpoint_summary.csv")
        if row["condition_id"] == "delay_0h"
    }
    results = []
    for case in CASES:
        condition = ExactCondition(case, "arrival_wait_0h", "trip_e5_zero")
        for side in ACCESS:
            config = condition_config(base, condition, gateway_access=side)
            model, path_count = model_for(data[case], config, enumerations[case])
            for endpoint, _ in ENDPOINTS:
                task = f"{case}_{side}_{endpoint}"
                checkpoint = args.output / "checkpoints" / f"{task}.json"
                row = load_json(checkpoint) if checkpoint.exists() else {}
                if not proven(row):
                    row = solve_baseline_endpoint(
                        args, condition, side, endpoint, model, path_count, checkpoint, row,
                    )
                    write_json_atomic(checkpoint, row)
                if not proven(row):
                    raise RuntimeError(f"Unresolved E5 baseline; inspect {checkpoint}.")
                archived = reference[case, side, endpoint]
                difference = assert_same_objectives(archived, row)
                results.append({
                    "case_id": case,
                    "gateway_access": side,
                    "endpoint": endpoint,
                    "arrival_wait_h": config.scenario.uswc_ocean_arrival_wait_h,
                    "archive_id": archived["validation_id"],
                    COST: row[COST],
                    TIME: row[TIME],
                    **difference,
                })
                print(f"PASS E5 0 h {task}: {difference}", flush=True)
    write_csv(args.output / "zero_wait_reproduction.csv", results)
    print(f"Completed E5 0 h: {len(results)} endpoints matched.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e1", "e2", "e3", "e5-zero"))
    parser.add_argument("--data", type=Path, default=Path("data/pilot_v2"))
    parser.add_argument("--config", type=Path, default=Path("configs/nsga2_pilot.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("costs", "demand"))
    parser.add_argument("--case", choices=CASES, default="D2")
    parser.add_argument("--delay-h", type=float, default=288.0)
    parser.add_argument("--time-cap-h", type=float, default=900.0)
    parser.add_argument("--time-limit-seconds", type=float, default=900.0)
    args = parser.parse_args()
    if args.experiment == "e1" and args.group is None:
        parser.error("E1 requires --group costs or --group demand.")
    if any(not math.isfinite(v) or v <= 0 for v in (args.time_cap_h, args.time_limit_seconds)):
        parser.error("Time cap and solve time limit must be finite and positive.")
    if not math.isfinite(args.delay_h) or args.delay_h < 0:
        parser.error("Delay must be finite and non-negative.")
    if not load_json(CORE / "manifest.json")["structural_enumeration_complete"]:
        raise RuntimeError("The archived structural path source is incomplete.")
    record_run(args)
    base = load_config(args.config, "pilot_baseline")
    data = load_model_data(args.data)
    cases = (args.case,) if args.experiment == "e2" else CASES
    selected = {case: select_case(data, case) for case in cases}
    if args.experiment == "e3":
        run_e3(args, selected, base)
        return
    enumerations = {case: enumerate_case_paths(value, base, 100_000)
                    for case, value in selected.items()}
    if any(not item.complete for es in enumerations.values() for item in es.values()):
        raise RuntimeError("Structural enumeration cap reached.")
    if args.experiment == "e1":
        run_e1(args, selected, base, enumerations)
    elif args.experiment == "e2":
        run_e2(args, selected, base, enumerations)
    else:
        run_e5_zero(args, selected, base, enumerations)


if __name__ == "__main__":
    main()
