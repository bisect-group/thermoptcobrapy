"""Test the cycle enumerator."""

import numpy as np
import pytest
from cobra import Metabolite, Model, Reaction
from cobra.util.array import create_stoichiometric_matrix

from thermoptcobrapy import (
    ThermOptTimeLimitError,
    reaction_order,
    thermopt_enum_milp,
)
from thermoptcobrapy.enumeration import _close_exchanges

from .conftest import milp


def _as_sets(cycles, directions):
    """Return the cycles as (frozenset, sign-tuple) pairs for comparison."""
    out = set()
    for cycle, direction in zip(cycles, directions):
        smallest = min(abs(v) for v in direction)
        out.add(
            tuple(
                sorted(
                    (rxn, round(value / smallest, 6))
                    for rxn, value in zip(cycle, direction)
                )
            )
        )
    return out


@milp
def test_a_single_cycle_is_found_both_ways(cycle_model):
    """Test that the loop is found running forwards and backwards."""
    cycles, directions, cycle_rxns, _ = thermopt_enum_milp(cycle_model)

    assert cycle_rxns == ["R1", "R2", "R3"]
    assert _as_sets(cycles, directions) == {
        (("R1", 1.0), ("R2", 1.0), ("R3", 1.0)),
        (("R1", -1.0), ("R2", -1.0), ("R3", -1.0)),
    }


@milp
def test_overlapping_cycles_are_all_found(double_cycle_model):
    """Test that every cycle of the network is reported, not just a basis."""
    cycles, directions, _, _ = thermopt_enum_milp(double_cycle_model)

    assert _as_sets(cycles, directions) == {
        (("R1", 1.0), ("R5", 1.0)),
        (("R1", -1.0), ("R5", -1.0)),
        (("R1", 1.0), ("R2", 1.0), ("R3", 1.0)),
        (("R1", -1.0), ("R2", -1.0), ("R3", -1.0)),
        (("R2", 1.0), ("R3", 1.0), ("R5", -1.0)),
        (("R2", -1.0), ("R3", -1.0), ("R5", 1.0)),
    }


@milp
def test_custom_tol_is_threaded_through_enumeration():
    """Regression test: cycles capped below 1.0 are found when tol < 1.0."""
    model = Model("small_cap_cycle")
    model.solver = "gurobi"
    a, b, c = Metabolite("A"), Metabolite("B"), Metabolite("C")
    # R1: A -> B (v <= 1000), R2: 2000 B -> C (v <= 0.5), R3: C -> 2000 A (v <= 0.5)
    r1 = Reaction("R1", lower_bound=0.0, upper_bound=1000.0)
    r1.add_metabolites({a: -1.0, b: 1.0})
    r2 = Reaction("R2", lower_bound=0.0, upper_bound=1000.0)
    r2.add_metabolites({b: -2000.0, c: 1.0})
    r3 = Reaction("R3", lower_bound=0.0, upper_bound=1000.0)
    r3.add_metabolites({c: -1.0, a: 2000.0})
    model.add_reactions([r1, r2, r3])

    cycles, directions, cycle_rxns, _ = thermopt_enum_milp(model, tol=0.01)

    assert cycle_rxns == ["R1", "R2", "R3"]
    assert len(cycles) == 1
    assert dict(zip(cycles[0], directions[0])) == pytest.approx(
        {
            "R1": 2000.0,
            "R2": 1.0,
            "R3": 1.0,
        }
    )


@milp
def test_empty_stoichiometry_reaction_does_not_infinite_loop(acyclic_model):
    """Regression test: a 0-metabolite dummy reaction terminates cleanly."""
    dummy = Reaction("R_empty", lower_bound=0.0, upper_bound=1000.0)
    acyclic_model.add_reactions([dummy])

    cycles, directions, cycle_rxns, _ = thermopt_enum_milp(acyclic_model)
    assert cycle_rxns == ["R_empty"]
    assert cycles == [["R_empty"]]
    assert directions == [[1.0]]


@milp
def test_an_acyclic_model_yields_nothing(acyclic_model):
    """Test that a network without cycles reports none."""
    cycles, directions, cycle_rxns, _ = thermopt_enum_milp(acyclic_model)

    assert cycles == [] and directions == [] and cycle_rxns == []


@milp
def test_reported_cycles_are_steady_state_modes(double_cycle_model):
    """Test that each cycle balances every metabolite it touches."""
    cycles, directions, _, working = thermopt_enum_milp(double_cycle_model)
    closed = _close_exchanges(working)
    stoichiometry = np.asarray(
        create_stoichiometric_matrix(closed, array_type="dense")
    )
    position = {rxn.id: i for i, rxn in enumerate(closed.reactions)}

    assert cycles
    for cycle, direction in zip(cycles, directions):
        vector = np.zeros(len(closed.reactions))
        for rxn_id, value in zip(cycle, direction):
            vector[position[rxn_id]] = value
        assert np.abs(stoichiometry @ vector).max() < 1e-6


@milp
def test_the_returned_model_keeps_its_exchanges_open(cycle_model):
    """Test that the reported model is the oriented one, not the closed one."""
    _, _, _, working = thermopt_enum_milp(cycle_model)

    assert working.reactions.EX_A.bounds != (0.0, 0.0)


def test_reaction_order_puts_small_components_first():
    """Test the ordering used to pick which reaction to search from."""
    model = Model("two components")
    reactions = []
    for rxn_id, stoichiometry in (
        ("big1", {"A": -1, "B": 1}),
        ("big2", {"B": -1, "C": 1}),
        ("big3", {"C": -1, "A": 1}),
        ("small1", {"X": -1, "Y": 1}),
    ):
        reaction = Reaction(rxn_id, lower_bound=-1.0, upper_bound=1.0)
        reaction.add_metabolites({Metabolite(k): v for k, v in stoichiometry.items()})
        reactions.append(reaction)
    model.add_reactions(reactions)

    assert reaction_order(model)[0] == "small1"


@milp
def test_expired_time_limit_raises_instead_of_returning_partial_tics(
    monkeypatch, cycle_model
):
    """Regression test: hitting time_limit raises ThermOptTimeLimitError."""
    import thermoptcobrapy.enumeration as enum_mod

    clock = iter([0.0, 0.0, 100.0])
    monkeypatch.setattr(enum_mod.time, "monotonic", lambda: next(clock, 100.0))

    with pytest.raises(ThermOptTimeLimitError):
        thermopt_enum_milp(cycle_model, time_limit=1.0)
