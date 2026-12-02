from dataclasses import replace

from china_us_multimodal.config import (
    ConstraintConfig,
    ModelConfig,
    PenaltyConfig,
    ScenarioConfig,
)
from china_us_multimodal.domain import Arc, Mode, ModelData, Node, NodeKind, Service, Shipment
from china_us_multimodal.exact_endpoint import (
    ExactEndpointModel,
    PathProfile,
    _evaluate_vector_solution,
)


def test_relaxed_capacity_keeps_timetable_and_objective_validation():
    data = ModelData(
        nodes={
            "cn": Node("cn", "China port", NodeKind.CN_PORT, "CN"),
            "us": Node("us", "US port", NodeKind.US_PORT, "US"),
        },
        arcs={
            "sea": Arc("sea", "cn", "us", Mode.OCEAN, 10, 5, service_ids=("ship",)),
        },
        services={"ship": Service("ship", "sea", (24,), 168, 1)},
        shipments={"s": Shipment("s", "cn", "us", 2)},
    )
    config = ModelConfig(
        "FEU",
        ("total_cost_usd", "quantity_weighted_mean_delivery_time_h"),
        ConstraintConfig(enforce_capacity=False),
        PenaltyConfig(),
        ScenarioConfig("test"),
    )
    profile = PathProfile("s", 0, ("sea",), (0,), 5.0, 34.0, ())
    model = ExactEndpointModel(data, config, (profile,), (("s", 2.0),), ())

    _, evaluation, cost_error, time_error, resource_error, consistent = (
        _evaluate_vector_solution(model, (2.0, 1.0))
    )
    assert evaluation.feasible
    assert evaluation.total_cost_usd == 10.0
    assert evaluation.quantity_weighted_mean_delivery_time_h == 34.0
    assert cost_error == time_error == resource_error == 0.0
    assert consistent

    key = ("service_departure", "ship", "24")
    enforced = replace(
        model,
        config=replace(config, constraints=replace(config.constraints, enforce_capacity=True)),
        profiles=(replace(profile, resource_coefficients=((key, 1.0),)),),
        resource_capacities=((key, 1.0),),
    )
    _, evaluation, _, _, resource_error, consistent = _evaluate_vector_solution(
        enforced, (2.0, 1.0)
    )
    assert resource_error == 0.0
    assert not evaluation.feasible
    assert not consistent
