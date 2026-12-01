# -*- coding: utf-8 -*-
"""Командные тесты"""

from __future__ import annotations

from company.agent import run_day_agent, run_episode
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import ActiveContract, CompanySim, Shipment
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


def test_agent_recovers_after_invalid_order_args():
    """После ValidationError агент исправляет аргументы и успешно размещает заказ."""
    profile = generate_company_profile(2, "team_example")
    sc = generate_scenarios(2, "team_example", split="dev", count=1, days=5)[0]
    sim = CompanySim(profile, sc)
    sim.batches[0].qty = 0
    sim.contracts["C1"] = ActiveContract(
        contract_id="C1",
        qty=20,
        price=profile.base_price,
        due_day=5,
        penalty_per_unit=1.0,
        accepted_day=1,
    )
    reg = build_registry(2)
    ctx = ToolContext(sim=sim, trace_id="t_recover", approve=default_order_policy)

    llm = FakeLLM(
        [
            {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
            {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 10}},
            {"tool": "commit_day", "args": {"note": "исправили объём заказа"}},
        ]
    )
    out = run_day_agent(llm, reg, ctx, "system", max_steps=5)
    assert out.status == "committed"
    assert out.steps[0].observation["retry"] is True
    assert out.steps[1].observation["result"]["qty"] == 10


def test_delayed_shipment_is_blocked():
    """Заказ от задерживающейся компании не пройдет."""
    profile = generate_company_profile(2, "team_example")
    sc = generate_scenarios(2, "team_example", split="dev", count=1, days=10)[0]
    sim = CompanySim(profile, sc)
    sim.day = 6
    sim._supplier_delays["S1"] = 6, 3
    reg = build_registry(2)
    ctx = ToolContext(sim=sim, trace_id="t_supply_check", approve=default_order_policy)

    obs = reg.call(
        "place_order",
        {"supplier_id": "S1", "qty": 10},
        ctx,
    )

    assert (
        obs["result"]["error"]
        == "невозможно разместить заказ у S1 на день 6: превышен срок поставки (ожидается 11, всего дней 10)"
    )
    assert obs["result"]["retry"] is True


def test_demand_is_covered():
    """Не размещать заказ, если ожидаемая поставка уже покрывает обязательства."""
    profile = generate_company_profile(2, "team_example")
    sc = generate_scenarios(2, "team_example", split="dev", count=1, days=10)[0]
    sim = CompanySim(profile, sc)
    sim.batches[0].qty = 0
    sim.in_transit.append(
        Shipment(
            order_id="existing",
            supplier_id="S1",
            qty=10,
            unit_cost=sim.suppliers["S1"].unit_cost,
            ordered_day=1,
            eta_day=2,
        )
    )
    sim.contracts["C1"] = ActiveContract(
        contract_id="C1",
        qty=10,
        price=profile.base_price,
        due_day=4,
        penalty_per_unit=1.0,
        accepted_day=1,
    )
    reg = build_registry(2)
    ctx = ToolContext(sim=sim, trace_id="t_supply_check", approve=default_order_policy)
    cash_before = sim.cash

    obs = reg.call(
        "place_order",
        {"supplier_id": "S2", "qty": 10},
        ctx,
    )

    assert (
        obs["result"]["error"] == "заказ бессмыслен, текущие поставки покрывают спрос"
    )
    assert obs["result"]["retry"] is False
    assert len(sim.in_transit) == 1
    assert sim.cash == cash_before


def test_order_idempotency_within_day():
    """Повтор одного вызова place_order в течение дня не создаёт вторую поставку."""
    profile = generate_company_profile(2, "team_example")
    sc = generate_scenarios(2, "team_example", split="dev", count=1, days=10)[0]
    sim = CompanySim(profile, sc)
    sim.batches[0].qty = 0
    sim.contracts["C1"] = ActiveContract(
        contract_id="C1",
        qty=20,
        price=profile.base_price,
        due_day=5,
        penalty_per_unit=1.0,
        accepted_day=1,
    )
    reg = build_registry(2)
    ctx = ToolContext(sim=sim, trace_id="t_idempotency", approve=default_order_policy)
    llm = FakeLLM(
        [
            {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 1}},
            {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 1}},
            {"tool": "commit_day", "args": {"note": "проверка идемпотентности"}},
        ]
    )

    out = run_day_agent(llm, reg, ctx, "system", max_steps=4)

    first = out.steps[0].observation["result"]
    repeated = out.steps[1].observation["result"]
    assert out.status == "committed"
    assert first["repeated"] is False
    assert repeated["repeated"] is True
    assert first["order_id"] == repeated["order_id"]
    assert len(sim.in_transit) == 1


def test_run_episode_auto_commits_day_without_commit_tool():
    """run_episode сохраняет no_commit в трассе и автоматически закрывает день."""
    profile = generate_company_profile(2, "team_alpha")
    max_steps_per_day = 6
    days = 2
    sc = generate_scenarios(2, "team_alpha", "dev", count=1, days=days)[0]
    out = run_episode(
        FakeLLM(["" for _ in range(0, max_steps_per_day * days)]),
        profile,
        sc,
        max_steps_per_day=max_steps_per_day,
    )

    assert out.day_statuses == ["no_commit", "no_commit"]
    assert out.trace[0]["status"] == "no_commit"
    assert out.result.days_completed == 2


def test_shipment_arrives_on_scheduled_eta_day():
    """Поставка переходит со склада в пути на склад ровно в день ожидаемой поставки."""
    profile = generate_company_profile(2, "team_calendar")
    sc = generate_scenarios(2, "team_calendar", "dev", count=1, days=4)[0]
    sim = CompanySim(profile, sc)
    shipment = sim.place_order("S2", 5)

    assert shipment["eta_day"] == sim.day + sim.suppliers["S2"].lead_time
    summary = sim.commit_day(note="проверка календаря поставки")

    assert sim.day == shipment["eta_day"]
    assert sim.in_transit == []
    assert sim.stock == summary.ending_stock + shipment["qty"]
