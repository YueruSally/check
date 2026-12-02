from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

from .config import ModelConfig
from .domain import Arc, ModelData, RouteAllocation
from .schedule import ranked_departure


@dataclass(frozen=True)
class RouteOutcome:
    shipment_id: str
    quantity_feu: float
    arrival_h: float
    cost_usd: float
    tardiness_h: float


@dataclass(frozen=True)
class EvaluationResult:
    total_cost_usd: float
    quantity_weighted_mean_delivery_time_h: float
    makespan_h: float
    max_lead_time_h: float
    total_tardiness_feu_h: float
    feasible: bool
    constraint_violation: float
    violations: tuple[str, ...]
    routes: tuple[RouteOutcome, ...]

    @property
    def objectives(self) -> tuple[float, float]:
        return self.total_cost_usd, self.quantity_weighted_mean_delivery_time_h


def _scenario_arc_cost(arc: Arc, config: ModelConfig) -> float:
    if arc.mode.value != "ocean":
        return arc.cost_usd_per_feu
    multiplier = (
        config.scenario.usec_ocean_cost_multiplier
        if arc.via_panama
        else config.scenario.uswc_ocean_cost_multiplier
    )
    return arc.cost_usd_per_feu * multiplier


def _scenario_ocean_departure_delay_h(arc: Arc, config: ModelConfig) -> float:
    if arc.mode.value != "ocean":
        return 0.0
    if arc.via_panama:
        return config.scenario.usec_ocean_departure_delay_h

    delay_h = config.scenario.uswc_ocean_departure_delay_h
    if arc.destination == "la_lb":
        delay_h += config.scenario.la_lb_ocean_departure_delay_h
    elif arc.destination == "seattle_tacoma":
        delay_h += config.scenario.seattle_tacoma_ocean_departure_delay_h
    return delay_h


def _scenario_ocean_arrival_wait_h(arc: Arc, config: ModelConfig) -> float:
    if arc.mode.value != "ocean":
        return 0.0
    if arc.destination in {"la_lb", "seattle_tacoma"}:
        return config.scenario.uswc_ocean_arrival_wait_h
    if arc.destination == "ny_nj":
        return config.scenario.usec_ocean_arrival_wait_h
    return 0.0


def _scenario_port_capacity_multiplier(node_id: str, config: ModelConfig) -> float:
    multiplier = config.scenario.port_capacity_multiplier
    if node_id in {"la_lb", "seattle_tacoma"}:
        multiplier *= config.scenario.uswc_port_capacity_multiplier
        if node_id == "la_lb":
            multiplier *= config.scenario.la_lb_port_capacity_multiplier
        else:
            multiplier *= config.scenario.seattle_tacoma_port_capacity_multiplier
    elif node_id == "ny_nj":
        multiplier *= config.scenario.usec_port_capacity_multiplier
    return multiplier


def _path_arcs(data: ModelData, allocation: RouteAllocation) -> list[Arc]:
    shipment = data.shipments[allocation.shipment_id]
    arcs = [data.arcs[arc_id] for arc_id in allocation.arc_ids]
    if not arcs:
        raise ValueError(f"Shipment {shipment.id} has an empty path.")
    if arcs[0].origin != shipment.origin or arcs[-1].destination != shipment.destination:
        raise ValueError(f"Path endpoints do not match shipment {shipment.id}.")
    for previous, current in zip(arcs, arcs[1:]):
        if previous.destination != current.origin:
            raise ValueError(f"Non-contiguous path: {previous.id} -> {current.id}.")
    if allocation.service_departure_ranks and len(
        allocation.service_departure_ranks
    ) != len(arcs):
        raise ValueError(
            f"Shipment {shipment.id} has {len(arcs)} arcs but "
            f"{len(allocation.service_departure_ranks)} departure ranks."
        )
    return arcs


def _departure_rank(allocation: RouteAllocation, arc_index: int) -> int:
    if not allocation.service_departure_ranks:
        return 0
    rank = int(allocation.service_departure_ranks[arc_index])
    if rank < 0:
        raise ValueError("Service-departure ranks must be non-negative.")
    return rank


def evaluate_solution(
    data: ModelData,
    allocations: list[RouteAllocation],
    config: ModelConfig,
) -> EvaluationResult:
    violations: list[str] = []
    violation_amount = 0.0

    def add_violation(message: str, amount: float = 1.0) -> None:
        nonlocal violation_amount
        violations.append(message)
        violation_amount += max(float(amount), 1e-9)

    by_shipment: dict[str, list[RouteAllocation]] = defaultdict(list)
    for allocation in allocations:
        if allocation.shipment_id not in data.shipments:
            add_violation(f"Unknown shipment {allocation.shipment_id!r}.")
        elif allocation.quantity_feu <= 0:
            add_violation(f"Allocation for {allocation.shipment_id} is not positive.")
        else:
            by_shipment[allocation.shipment_id].append(allocation)

    tolerance = config.constraints.allocation_tolerance_feu
    for shipment in data.shipments.values():
        plans = by_shipment.get(shipment.id, [])
        allocated = sum(plan.quantity_feu for plan in plans)
        demand = shipment.quantity_feu * config.scenario.demand_multiplier
        if abs(allocated - demand) > tolerance:
            add_violation(
                f"Shipment {shipment.id}: allocated {allocated:g} FEU, demand {demand:g} FEU.",
                abs(allocated - demand),
            )
        if not config.constraints.allow_split and len(plans) > 1:
            add_violation(f"Shipment {shipment.id} is split while splitting is disabled.")
        if len(plans) > config.constraints.max_paths_per_shipment:
            add_violation(
                f"Shipment {shipment.id} uses too many paths.",
                len(plans) - config.constraints.max_paths_per_shipment,
            )
        minimum_quantity = demand * config.constraints.min_path_share
        for plan in plans:
            if plan.quantity_feu < minimum_quantity - tolerance:
                add_violation(
                    f"Shipment {shipment.id}: path allocation {plan.quantity_feu:g} FEU "
                    f"is below the {config.constraints.min_path_share:.0%} minimum "
                    f"({minimum_quantity:g} FEU).",
                    minimum_quantity - plan.quantity_feu,
                )

    service_usage: Counter[tuple[str, float]] = Counter()
    daily_arc_usage: Counter[tuple[str, int]] = Counter()
    daily_node_usage: Counter[tuple[str, int]] = Counter()
    outcomes: list[RouteOutcome] = []

    for shipment_id, plans in by_shipment.items():
        shipment = data.shipments[shipment_id]
        for plan in plans:
            try:
                arcs = _path_arcs(data, plan)
            except (KeyError, ValueError) as exc:
                add_violation(str(exc))
                continue
            disabled_gateways = set(config.scenario.disabled_gateways)
            used_disabled_gateways = sorted(
                disabled_gateways
                & {node_id for arc in arcs for node_id in (arc.origin, arc.destination)}
            )
            if used_disabled_gateways:
                add_violation(
                    f"Shipment {shipment_id} uses disabled gateway(s): "
                    + ", ".join(used_disabled_gateways)
                )
            if len(arcs) > config.constraints.max_legs_per_path:
                add_violation(
                    f"Shipment {shipment_id} exceeds the path leg limit.",
                    len(arcs) - config.constraints.max_legs_per_path,
                )
            changes = sum(a.mode != b.mode for a, b in zip(arcs, arcs[1:]))
            if changes > config.constraints.max_mode_changes:
                add_violation(
                    f"Shipment {shipment_id} exceeds the mode-change limit.",
                    changes - config.constraints.max_mode_changes,
                )

            current_h = shipment.release_h
            route_cost = 0.0
            previous: Arc | None = None
            for arc_index, arc in enumerate(arcs):
                if previous is not None:
                    rule = data.transfer_rules.get((arc.origin, previous.mode, arc.mode))
                    if previous.mode != arc.mode and rule is None:
                        add_violation(
                            f"Missing transfer rule at {arc.origin}: "
                            f"{previous.mode.value}->{arc.mode.value}."
                        )
                    if rule is not None:
                        current_h += rule.duration_h
                        route_cost += rule.cost_usd_per_feu * plan.quantity_feu
                        route_cost += (
                            config.operational_costs.processing_usd_per_feu_h
                            * rule.duration_h
                            * plan.quantity_feu
                        )

                departure_h = current_h
                if config.constraints.enforce_timetable and arc.service_ids:
                    services = [data.services[item] for item in arc.service_ids]
                    scheduled = ranked_departure(
                        services,
                        current_h,
                        rank=_departure_rank(plan, arc_index),
                    )
                    scheduled_departure_h = scheduled.departure_h
                    departure_h = (
                        scheduled_departure_h
                        + _scenario_ocean_departure_delay_h(arc, config)
                    )
                    waiting_h = max(0.0, departure_h - current_h)
                    route_cost += (
                        config.operational_costs.holding_usd_per_feu_h
                        * waiting_h
                        * plan.quantity_feu
                    )
                    service_usage[
                        (scheduled.service_id, scheduled_departure_h)
                    ] += plan.quantity_feu
                elif config.constraints.enforce_timetable and arc.mode.value in {"rail", "ocean"}:
                    add_violation(f"Scheduled arc {arc.id} has no service.")

                day = math.floor(departure_h / 24)
                daily_arc_usage[(arc.id, day)] += plan.quantity_feu
                daily_node_usage[(arc.origin, day)] += plan.quantity_feu
                arrival_wait_h = _scenario_ocean_arrival_wait_h(arc, config)
                current_h = departure_h + arc.transit_time_h + arrival_wait_h
                route_cost += (
                    config.operational_costs.holding_usd_per_feu_h
                    * arrival_wait_h
                    * plan.quantity_feu
                )
                route_cost += _scenario_arc_cost(arc, config) * plan.quantity_feu
                previous = arc

            tardiness_h = max(0.0, current_h - shipment.due_h) if shipment.due_h else 0.0
            if tardiness_h and config.constraints.hard_due_time:
                add_violation(
                    f"Shipment {shipment_id} is {tardiness_h:.2f} h late.",
                    tardiness_h * plan.quantity_feu,
                )
            tardiness_rate = (
                shipment.tardiness_usd_per_feu_h
                if shipment.tardiness_usd_per_feu_h is not None
                else config.penalties.tardiness_usd_per_feu_h
            )
            route_cost += tardiness_h * plan.quantity_feu * tardiness_rate
            outcomes.append(
                RouteOutcome(
                    shipment_id,
                    plan.quantity_feu,
                    current_h,
                    route_cost,
                    tardiness_h,
                )
            )

    if config.constraints.enforce_capacity:
        for (service_id, departure_h), used in service_usage.items():
            service = data.services[service_id]
            arc = data.arcs[service.arc_id]
            multiplier = (
                config.scenario.panama_availability_multiplier if arc.via_panama else 1.0
            )
            limit = service.capacity_feu * multiplier
            if used > limit + tolerance:
                add_violation(
                    f"Service {service_id} at {departure_h:g} h: {used:g}>{limit:g} FEU.",
                    used - limit,
                )
        for (arc_id, day), used in daily_arc_usage.items():
            limit = data.arcs[arc_id].capacity_feu_per_day
            if limit is not None and used > limit + tolerance:
                add_violation(
                    f"Arc {arc_id} day {day}: {used:g}>{limit:g} FEU.",
                    used - limit,
                )
        for (node_id, day), used in daily_node_usage.items():
            node = data.nodes[node_id]
            if node.capacity_feu_per_day is None:
                continue
            limit = node.capacity_feu_per_day
            if node.kind.value in {"cn_port", "us_port"}:
                limit *= _scenario_port_capacity_multiplier(node_id, config)
            if used > limit + tolerance:
                add_violation(
                    f"Node {node_id} day {day}: {used:g}>{limit:g} FEU.",
                    used - limit,
                )

    total_cost = sum(item.cost_usd for item in outcomes)
    total_tardiness = sum(item.tardiness_h * item.quantity_feu for item in outcomes)
    if outcomes:
        earliest_release = min(data.shipments[item.shipment_id].release_h for item in outcomes)
        makespan = max(item.arrival_h for item in outcomes) - earliest_release
        lead_time_quantity = sum(
            (item.arrival_h - data.shipments[item.shipment_id].release_h)
            * item.quantity_feu
            for item in outcomes
        )
        total_quantity = sum(item.quantity_feu for item in outcomes)
        weighted_mean_delivery_time = lead_time_quantity / total_quantity
        max_lead = max(
            item.arrival_h - data.shipments[item.shipment_id].release_h for item in outcomes
        )
    else:
        makespan = weighted_mean_delivery_time = max_lead = 0.0

    feasible = not violations
    if not feasible:
        floor = config.penalties.infeasible_objective
        total_cost = max(total_cost, floor)
        weighted_mean_delivery_time = max(weighted_mean_delivery_time, floor)
    return EvaluationResult(
        total_cost_usd=total_cost,
        quantity_weighted_mean_delivery_time_h=weighted_mean_delivery_time,
        makespan_h=makespan,
        max_lead_time_h=max_lead,
        total_tardiness_feu_h=total_tardiness,
        feasible=feasible,
        constraint_violation=violation_amount,
        violations=tuple(violations),
        routes=tuple(outcomes),
    )
