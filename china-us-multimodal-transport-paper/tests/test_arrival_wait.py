from dataclasses import replace

import pytest

from china_us_multimodal.config import (
    ConstraintConfig, ModelConfig, OperationalCostConfig, PenaltyConfig, ScenarioConfig,
)
from china_us_multimodal.diagnostics import capacity_usage_rows, route_component_rows
from china_us_multimodal.domain import (
    Arc, Mode, ModelData, Node, NodeKind, RouteAllocation, Service, Shipment, TransferRule,
)
from china_us_multimodal.evaluator import evaluate_solution


@pytest.mark.parametrize(
    ("gateway", "west_wait", "east_wait", "train_departure", "holding_cost", "route_cost"),
    (
        ("la_lb", 24, 0, 48, 144, 240),
        ("seattle_tacoma", 24, 0, 48, 144, 240),
        ("ny_nj", 24, 0, 24, 48, 66),
        ("ny_nj", 0, 24, 48, 144, 240),
        ("la_lb", 0, 24, 24, 48, 66),
    ),
)
def test_arrival_wait_shifts_onward_connection_and_preserves_sailing(
    gateway, west_wait, east_wait, train_departure, holding_cost, route_cost,
):
    data = ModelData(
        nodes={
            "cn": Node("cn", "China port", NodeKind.CN_PORT, "CN"),
            gateway: Node(gateway, "US port", NodeKind.US_PORT, "US"),
            "dest": Node("dest", "Destination", NodeKind.DESTINATION, "US"),
        },
        arcs={
            "sea": Arc("sea", "cn", gateway, Mode.OCEAN, 10, 5, capacity_feu_per_day=20,
                       service_ids=("ship",), via_panama=gateway == "ny_nj"),
            "rail": Arc("rail", gateway, "dest", Mode.RAIL, 5, 3, service_ids=("train",)),
        },
        services={
            "ship": Service("ship", "sea", (8,), 168, 20),
            "train": Service("train", "rail", (24, 48), 168, 20),
        },
        shipments={"s": Shipment("s", "cn", "dest", 2, due_h=40)},
        transfer_rules={(gateway, Mode.OCEAN, Mode.RAIL):
                        TransferRule(gateway, Mode.OCEAN, Mode.RAIL, 2, 1)},
    )
    config = ModelConfig(
        "FEU",
        ("total_cost_usd", "quantity_weighted_mean_delivery_time_h"),
        ConstraintConfig(),
        PenaltyConfig(tardiness_usd_per_feu_h=3),
        ScenarioConfig(
            "arrivals",
            uswc_ocean_arrival_wait_h=west_wait,
            usec_ocean_arrival_wait_h=east_wait,
        ),
        OperationalCostConfig(holding_usd_per_feu_h=2),
    )
    allocations = [RouteAllocation("s", 2, ("sea", "rail"))]
    result = evaluate_solution(data, allocations, config)
    components = route_component_rows(data, allocations, config)[0]
    resources = {(row["resource_type"], row["resource_id"], row["period"])
                 for row in capacity_usage_rows(data, allocations, config)}

    assert result.feasible
    assert result.quantity_weighted_mean_delivery_time_h == components["lead_time_h"] == train_departure + 5
    assert result.total_cost_usd == components["total_cost_usd"] == route_cost
    assert components["holding_cost_usd"] == holding_cost
    assert ("service_departure", "ship", "8") in resources
    assert ("arc_day", "sea", "0") in resources
    assert ("service_departure", "train", str(train_departure)) in resources

    if west_wait and gateway != "ny_nj":
        departure_case = replace(config, scenario=ScenarioConfig(
            "departures", uswc_ocean_departure_delay_h=24,
        ))
        departed = evaluate_solution(data, allocations, departure_case)
        departure_resources = {(row["resource_type"], row["resource_id"], row["period"])
                               for row in capacity_usage_rows(data, allocations, departure_case)}
        assert departed.objectives == result.objectives
        assert ("arc_day", "sea", "1") in departure_resources
