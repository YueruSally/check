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
from china_us_multimodal.supplementary_design import DELAY_GRID_H, ExactCondition, condition_config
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
E5_GRID_H = tuple(sorted((*DELAY_GRID_H, 216, 276, 384, 432, 480)))
E5_MECHANISMS = ("departure_delay", "arrival_wait")
E6_WEST_WAITS_H = (0, 288)
E6_EAST_WAITS_H = (0, 48, 96)
E5_CITY = {"D1": "chicago", "D2": "memphis", "D3": "columbus"}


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
        "case": args.case if args.experiment in {"e2", "e5"} else None,
        "delay_h": args.delay_h if args.experiment == "e2" else None,
        "time_cap_h": args.time_cap_h if args.experiment == "e2" else None,
        "max_extra_service_departures": EXTRA_DEPARTURES,
        "input_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in inputs},
    }
    if args.experiment == "e5":
        identity["delay_grid_h"] = list(E5_GRID_H)
    if args.experiment == "e6":
        identity["west_wait_h"] = list(E6_WEST_WAITS_H)
        identity["east_wait_h"] = list(E6_EAST_WAITS_H)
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


def solve_baseline_endpoint(
    args, condition, side, endpoint, model, path_count, checkpoint, row, *, solver_options=None,
):
    base_options = solve_options(args) if solver_options is None else solver_options
    experiment = getattr(args, "experiment", "regional").upper()

    def solve(extra_options):
        result = solve_lexicographic_endpoint(
            model, primary_objective=dict(ENDPOINTS)[endpoint],
            **base_options, **extra_options,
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
            print(f"[{experiment} numerical retry] {checkpoint.stem} {options}", flush=True)
            row = solve(options)
            attempts.append({"options": options, **{key: row[key] for key in fields}})
            row["numerical_retry_attempts"] = attempts
            print(f"[{experiment} numerical retry] proven={int(proven(row))} "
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


def e5_departure_references(case):
    references = {}
    core = CORE / "full_exact_endpoint_summary.csv"
    for row in archive(core):
        delay = float(row["uswc_delay_h"])
        if row["case_id"] == case and row["condition_id"] == f"delay_{delay:g}h":
            references[delay, row["gateway_access"], row["endpoint"]] = (row, str(core))
    inland = SUPPLEMENT / "local_inland_bottleneck/exact_endpoint_summary.csv"
    for row in archive(inland):
        delay = float(row["uswc_delay_h"])
        if (row["case_id"] == case and delay in (216, 276)
                and float(row["binding_arc_capacity_multiplier"]) == 1.0
                and float(row["uswc_capacity_multiplier"]) == 1.0):
            key = delay, row["gateway_access"], row["endpoint"]
            references.setdefault(key, (row, str(inland)))
    return references


def e5_zero_references(args, departure):
    zero = args.zero_check
    identity = load_json(zero / "run_manifest.json")["identity"]
    current = load_json(args.output / "run_manifest.json")["identity"]
    if (identity["experiment"] != "e5-zero"
            or identity["input_sha256"] != current["input_sha256"]
            or identity["max_extra_service_departures"] != EXTRA_DEPARTURES):
        raise RuntimeError(f"E5 requires a matching 0 h reproduction: {zero}")
    report = read_csv(zero / "zero_wait_reproduction.csv")
    completed = {(r["gateway_access"], r["endpoint"]) for r in report
                 if r["case_id"] == args.case and float(r["arrival_wait_h"]) == 0}
    references = {}
    for side in ACCESS:
        for endpoint, _ in ENDPOINTS:
            checkpoint = zero / "checkpoints" / f"{args.case}_{side}_{endpoint}.json"
            if (side, endpoint) not in completed:
                raise RuntimeError(f"Missing E5 0 h reproduction for {args.case}, {side}, {endpoint}")
            row = load_json(checkpoint)
            if not proven(row):
                raise RuntimeError(f"Unproven 0 h checkpoint: {checkpoint}")
            archived, _ = departure[0, side, endpoint]
            assert_same_objectives(archived, row)
            references[0, side, endpoint] = (row, str(checkpoint))
    return references


def e5_comparisons(case, completed):
    for delay in E5_GRID_H:
        for endpoint, _ in ENDPOINTS:
            row = {"case_id": case, "delay_h": delay, "endpoint": endpoint}
            for mechanism in E5_MECHANISMS:
                allowed, restricted = (completed[mechanism, delay, side, endpoint] for side in ACCESS)
                ref_allowed, ref_restricted = (completed[mechanism, 0, side, endpoint] for side in ACCESS)
                row[f"{mechanism}_ny_nj_share"] = float(allowed["ny_nj_share"])
                for metric, field in (("cost_usd", COST), ("mean_time_h", TIME)):
                    benefit = float(restricted[field]) - float(allowed[field])
                    baseline = float(ref_restricted[field]) - float(ref_allowed[field])
                    row[f"{mechanism}_allowed_{metric}"] = float(allowed[field])
                    row[f"{mechanism}_restricted_{metric}"] = float(restricted[field])
                    row[f"{mechanism}_access_{metric}"] = benefit
                    row[f"{mechanism}_incremental_access_{metric}"] = benefit - baseline
            for metric in ("ny_nj_share", "incremental_access_cost_usd", "incremental_access_mean_time_h"):
                row[f"arrival_minus_departure_{metric}"] = (
                    row[f"arrival_wait_{metric}"] - row[f"departure_delay_{metric}"]
                )
            yield row


def run_e5_grid(args, data, base, enumerations):
    case = args.case
    departure = e5_departure_references(case)
    references = {"departure_delay": departure, "arrival_wait": e5_zero_references(args, departure)}
    completed = {}
    unresolved = []
    new = 0
    for index, delay in enumerate(E5_GRID_H, start=1):
        for mechanism in E5_MECHANISMS:
            condition = ExactCondition(
                case, f"{mechanism}_{delay}h", "trip_e5",
                uswc_delay_h=float(delay) if mechanism == "departure_delay" else 0.0,
            )
            for side in ACCESS:
                model = None
                for endpoint, _ in ENDPOINTS:
                    key = delay, side, endpoint
                    prior = references[mechanism].get(key)
                    task = f"{case}_{condition.condition_id}_{side}_{endpoint}"
                    if prior is None:
                        checkpoint = args.output / "checkpoints" / f"{task}.json"
                        row = load_json(checkpoint) if checkpoint.exists() else {}
                        if not proven(row):
                            if model is None:
                                config = condition_config(base, condition, gateway_access=side)
                                if mechanism == "arrival_wait":
                                    config = replace(config, scenario=replace(
                                        config.scenario, uswc_ocean_arrival_wait_h=float(delay),
                                    ))
                                model, path_count = model_for(data[case], config, enumerations[case])
                            row = solve_baseline_endpoint(
                                args, condition, side, endpoint, model, path_count, checkpoint, row,
                            )
                            row["uswc_arrival_wait_h"] = model.config.scenario.uswc_ocean_arrival_wait_h
                            write_json_atomic(checkpoint, row)
                            new += 1
                        source = str(checkpoint)
                    else:
                        row, source = prior
                    passed = proven(row)
                    print(f"E5 [{index}/{len(E5_GRID_H)}] {task} proven={int(passed)}"
                          f"{' reused' if prior is not None else ''}", flush=True)
                    if not passed:
                        unresolved.append(task)
                        continue
                    completed[mechanism, delay, side, endpoint] = {
                        "delay_mechanism": mechanism, "delay_h": delay, "source": source,
                        "uswc_arrival_wait_h": delay if mechanism == "arrival_wait" else 0,
                        **{k: v for k, v in row.items()
                           if k not in ("allocations", "solver_calls", "numerical_retry_attempts")},
                    }
    if unresolved:
        raise RuntimeError(f"{case}: {len(unresolved)} unresolved E5 endpoints: {', '.join(unresolved)}")
    comparisons = list(e5_comparisons(case, completed))
    write_csv(args.output / "endpoint_summary.csv", list(completed.values()))
    write_csv(args.output / "mechanism_comparison.csv", comparisons)
    for endpoint, _ in ENDPOINTS:
        rows = [row for row in comparisons if row["endpoint"] == endpoint]
        first = {mechanism: next(
            (row["delay_h"] for row in rows if row[f"{mechanism}_ny_nj_share"] >= 0.10),
            None,
        ) for mechanism in E5_MECHANISMS}
        print(f"{case} {endpoint}: first tested delay with reported NYNJ share >=10% {first}")
        metric, tolerance = (
            ("cost_usd", COST_TOL_USD) if endpoint == "min_cost_then_time"
            else ("mean_time_h", TIME_TOL_H)
        )
        difference = f"arrival_minus_departure_incremental_access_{metric}"
        print(f"{case} {endpoint}: {sum(abs(row[difference]) > tolerance for row in rows)} "
              f"delays with an incremental access difference in {metric} beyond reporting tolerance")
    print(f"Completed E5 {case}: {len(completed)} endpoints, {len(comparisons)} comparisons, "
          f"{new} newly solved this invocation.")


def e6_reference(args, case):
    folder = args.e5_root / f"e5_{E5_CITY[case]}"
    reference = load_json(folder / "run_manifest.json")["identity"]
    current = load_json(args.output / "run_manifest.json")["identity"]
    if (reference["experiment"] != "e5" or reference["case"] != case
            or reference["input_sha256"] != current["input_sha256"]):
        raise RuntimeError(f"E6 requires an E5 reference with matching inputs: {folder}")
    path = folder / "endpoint_summary.csv"
    rows = {}
    for row in archive(path):
        west = float(row["delay_h"])
        if row["delay_mechanism"] == "arrival_wait" and west in E6_WEST_WAITS_H:
            key = west, row["gateway_access"], row["endpoint"]
            if row["case_id"] != case or key in rows:
                raise RuntimeError(f"Ambiguous E5 reference in {path}: {key}")
            rows[key] = row
    if len(rows) != len(E6_WEST_WAITS_H) * len(ACCESS) * len(ENDPOINTS):
        raise RuntimeError(f"Incomplete E5 reference in {path}")
    return rows, str(path)


def run_e6(args, data, base, enumerations):
    results = {}
    unresolved = []
    for case in CASES:
        archived, reference_path = e6_reference(args, case)
        for east_wait in E6_EAST_WAITS_H:
            for west_wait in E6_WEST_WAITS_H:
                condition = ExactCondition(
                    case, f"west_wait_{west_wait}h_nynj_wait_{east_wait}h", "trip_e6",
                )
                model = None
                for access in ACCESS:
                    for endpoint, _ in ENDPOINTS:
                        task = f"{case}_{condition.condition_id}_{access}_{endpoint}"
                        if not east_wait or access == "restricted":
                            # Restricted routes never visit NYNJ, so the eastern wait is irrelevant.
                            row = archived[west_wait, access, endpoint]
                            source = reference_path
                        else:
                            checkpoint = args.output / "checkpoints" / f"{task}.json"
                            row = load_json(checkpoint) if checkpoint.exists() else {}
                            if not proven(row):
                                if model is None:
                                    config = condition_config(base, condition, gateway_access=access)
                                    config = replace(config, scenario=replace(
                                        config.scenario, uswc_ocean_arrival_wait_h=west_wait,
                                        usec_ocean_arrival_wait_h=east_wait,
                                    ))
                                    model, path_count = model_for(data[case], config, enumerations[case])
                                row = solve_baseline_endpoint(
                                    args, condition, access, endpoint, model, path_count, checkpoint, row,
                                )
                                write_json_atomic(checkpoint, row)
                            source = str(checkpoint)
                            print(f"E6 {task} proven={int(proven(row))}", flush=True)
                        if not proven(row):
                            unresolved.append(task)
                            continue
                        results[case, east_wait, west_wait, access, endpoint] = {
                            "case_id": case, "west_wait_h": west_wait, "ny_nj_wait_h": east_wait,
                            "gateway_access": access, "endpoint": endpoint, "source": source,
                            "source_validation_id": row["validation_id"],
                            COST: float(row[COST]), TIME: float(row[TIME]),
                            "lexicographic_proven": int(row["lexicographic_proven"]),
                            "evaluator_consistent": int(row["evaluator_consistent"]),
                            "feasible": int(row["feasible"]),
                            "ny_nj_share": float(row["ny_nj_share"]),
                        }
    if unresolved:
        raise RuntimeError("Unresolved E6 endpoints: " + ", ".join(unresolved))

    comparisons = []
    for case in CASES:
        for endpoint, _ in ENDPOINTS:
            for east_wait in E6_EAST_WAITS_H:
                base_open, base_closed = (results[case, east_wait, 0, side, endpoint] for side in ACCESS)
                shock_open, shock_closed = (results[case, east_wait, 288, side, endpoint] for side in ACCESS)
                row = {
                    "case_id": case, "ny_nj_wait_h": east_wait, "endpoint": endpoint,
                    "ny_nj_share_at_0h_west": base_open["ny_nj_share"],
                    "ny_nj_share_at_288h_west": shock_open["ny_nj_share"],
                }
                for metric, field in (("cost_usd", COST), ("mean_time_h", TIME)):
                    base_value = base_closed[field] - base_open[field]
                    shock_value = shock_closed[field] - shock_open[field]
                    row[f"access_{metric}_at_0h_west"] = base_value
                    row[f"access_{metric}_at_288h_west"] = shock_value
                    row[f"incremental_access_{metric}"] = shock_value - base_value
                comparisons.append(row)
                primary = "cost_usd" if endpoint == "min_cost_then_time" else "mean_time_h"
                print(f"E6 {case} {endpoint} NYNJ wait={east_wait} h: "
                      f"share={100 * shock_open['ny_nj_share']:.2f}% "
                      f"incremental_{primary}={row[f'incremental_access_{primary}']:.6f}", flush=True)
    write_csv(args.output / "endpoint_summary.csv", list(results.values()))
    write_csv(args.output / "east_wait_comparison.csv", comparisons)
    print(f"Completed E6: {len(results)} endpoint records, {len(comparisons)} comparisons.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e1", "e2", "e3", "e5-zero", "e5", "e6"))
    parser.add_argument("--data", type=Path, default=Path("data/pilot_v2"))
    parser.add_argument("--config", type=Path, default=Path("configs/nsga2_pilot.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("costs", "demand"))
    parser.add_argument("--case", choices=CASES, default="D2")
    parser.add_argument("--delay-h", type=float, default=288.0)
    parser.add_argument("--time-cap-h", type=float, default=900.0)
    parser.add_argument("--time-limit-seconds", type=float, default=900.0)
    parser.add_argument("--zero-check", type=Path, default=Path("results/trip_revision/e5_zero"))
    parser.add_argument("--e5-root", type=Path, default=Path("results/trip_revision"))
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
    cases = (args.case,) if args.experiment in {"e2", "e5"} else CASES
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
    elif args.experiment == "e5-zero":
        run_e5_zero(args, selected, base, enumerations)
    elif args.experiment == "e5":
        run_e5_grid(args, selected, base, enumerations)
    else:
        run_e6(args, selected, base, enumerations)


if __name__ == "__main__":
    main()
