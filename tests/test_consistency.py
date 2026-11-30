"""Test the thermodynamically constrained consistency check."""

import pytest
from cobra import Metabolite, Reaction
from cobra.flux_analysis import flux_variability_analysis

import thermoptcobrapy.consistency as consistency_module
from thermoptcobrapy import (
    BLOCKED,
    FORWARD,
    REVERSIBLE,
    UNBLOCKED,
    ThermOptTimeLimitError,
    ThermOptValueError,
    thermodynamically_blocked_ids,
    thermopt_cc,
)

from .conftest import milp


@milp
def test_a_cycle_is_blocked_though_fva_permits_it(cycle_model):
    """R1, R2 and R3 can only carry flux as a closed loop and must be blocked."""
    ranges = flux_variability_analysis(
        cycle_model, fraction_of_optimum=0.0, processes=1
    )
    assert ranges.loc["R1", "maximum"] > 1.0

    verdicts, working = thermopt_cc(cycle_model, tol=1e-4, seed=0)

    assert verdicts["R1"] == BLOCKED
    assert verdicts["R2"] == BLOCKED
    assert verdicts["R3"] == BLOCKED
    assert verdicts["R4"] == UNBLOCKED
    assert verdicts["EX_A"] == UNBLOCKED


@milp
def test_directions_agree_with_the_plain_verdict_including_dead_end_exchange(
    cycle_model,
):
    """Dead-end reversible exchanges stay Blocked in get_direction=True."""
    z_met = Metabolite("Z")
    ex_z = Reaction("EX_Z", lower_bound=-1000.0, upper_bound=1000.0)
    ex_z.add_metabolites({z_met: -1.0})
    cycle_model.add_reactions([ex_z])

    plain, _ = thermopt_cc(cycle_model, tol=1e-4, seed=0)
    detailed, _ = thermopt_cc(cycle_model, tol=1e-4, get_direction=True, seed=0)

    assert plain["EX_Z"] == BLOCKED
    assert detailed["EX_Z"] == BLOCKED
    for rxn_id, verdict in plain.items():
        if verdict == BLOCKED:
            assert detailed[rxn_id] == BLOCKED
        else:
            assert detailed[rxn_id] != BLOCKED


@milp
def test_coarse_tol_still_blocks_cycles(cycle_model):
    """Regression test: tol >= 0.1 must not wipe out Fast-SNP basis vectors."""
    verdicts, _ = thermopt_cc(cycle_model, tol=1.0, seed=0)

    assert verdicts["R1"] == BLOCKED
    assert verdicts["R2"] == BLOCKED
    assert verdicts["R3"] == BLOCKED
    assert verdicts["R4"] == UNBLOCKED


@milp
def test_extreme_stoichiometry_cycle_preserves_nullspace_and_throughput(cycle_model):
    """Regression test: 500:1 stoichiometric TIC does not corrupt S @ basis = 0."""
    # R1: A <-> B (v=500), R2_hi: 500 B <-> C_hi (v=1), R3_hi: C_hi <-> 500 A (v=1)
    # At tol=1e-2, old code passed v_tol=1e-2 to fast_snp, wiping out R2_hi and
    # R3_hi from the basis (since EPSILON=0.1 => v_R2 ~ 1.3e-4 < 1e-2) and
    # corrupting S @ basis != 0.
    b_met = cycle_model.metabolites.get_by_id("B")
    a_met = cycle_model.metabolites.get_by_id("A")
    cycle_model.remove_reactions(["R2", "R3"])
    c_met = Metabolite("C_hi")
    r2 = Reaction("R2_hi", lower_bound=-1000.0, upper_bound=1000.0)
    r2.add_metabolites({b_met: -500.0, c_met: 1.0})
    r3 = Reaction("R3_hi", lower_bound=-1000.0, upper_bound=1000.0)
    r3.add_metabolites({c_met: -1.0, a_met: 500.0})
    cycle_model.add_reactions([r2, r3])

    verdicts, _ = thermopt_cc(cycle_model, tol=1e-2, seed=0)
    assert verdicts["R1"] == BLOCKED
    assert verdicts["R2_hi"] == BLOCKED
    assert verdicts["R3_hi"] == BLOCKED
    assert verdicts["R4"] == UNBLOCKED


@milp
def test_a_reversible_usable_reaction_is_reported_reversible(cycle_model):
    """Test that both directions are found when both are feasible."""
    verdicts, _ = thermopt_cc(cycle_model, tol=1e-4, get_direction=True, seed=0)

    assert verdicts["R4"] == REVERSIBLE


@milp
def test_an_irreversible_reaction_is_reported_forward(cycle_model):
    """Test that a one-way reaction is not called reversible."""
    cycle_model.reactions.R4.bounds = (0.0, 1000.0)
    verdicts, _ = thermopt_cc(cycle_model, tol=1e-4, get_direction=True, seed=0)

    assert verdicts["R4"] == FORWARD


@milp
def test_an_acyclic_model_blocks_nothing(acyclic_model):
    """Test that a network without cycles comes back intact."""
    verdicts, _ = thermopt_cc(acyclic_model, tol=1e-4, seed=0)

    assert set(verdicts.values()) == {UNBLOCKED}


@milp
def test_results_refer_to_the_oriented_model(reverse_only_model):
    """Test that the returned model is the one the verdicts are keyed to."""
    verdicts, working = thermopt_cc(reverse_only_model, tol=1e-4, seed=0)

    assert set(verdicts) == {rxn.id for rxn in working.reactions}
    assert working.reactions.R1.bounds == (0.0, 1000.0)
    assert reverse_only_model.reactions.R1.bounds == (-1000.0, 0.0)


@milp
def test_the_input_model_is_not_modified(cycle_model):
    """Test that nothing is left behind on the model handed in."""
    before = (
        len(cycle_model.variables),
        len(cycle_model.constraints),
        {rxn.id: rxn.bounds for rxn in cycle_model.reactions},
    )
    thermopt_cc(cycle_model, tol=1e-4, seed=0)

    assert before == (
        len(cycle_model.variables),
        len(cycle_model.constraints),
        {rxn.id: rxn.bounds for rxn in cycle_model.reactions},
    )


@milp
def test_hitting_the_time_limit_ceiling_is_an_error(monkeypatch, cycle_model):
    """Test that an unproven verdict at the ceiling raises rather than warns."""

    class _TimedOut:
        status = "time_limit"
        usable = False

        def active_ids(self):
            return []

    monkeypatch.setattr(
        consistency_module, "solve_indicator_problem", lambda *a, **k: _TimedOut()
    )

    with pytest.raises(ThermOptTimeLimitError):
        thermopt_cc(cycle_model, tol=1e-4, seed=0, time_limit=1.0, max_time_limit=1.0)


@milp
def test_blocked_ids_and_only_thermodynamic_filter(cycle_model):
    """Test all-blocked vs strictly TIC-blocked reaction filtering."""
    dead_met = Metabolite("DEAD")
    r_dead = Reaction("R_dead", lower_bound=0.0, upper_bound=1000.0)
    r_dead.add_metabolites({dead_met: 1.0})
    cycle_model.add_reactions([r_dead])

    assert thermodynamically_blocked_ids(cycle_model, tol=1e-4, seed=0) == [
        "R1",
        "R2",
        "R3",
        "R_dead",
    ]
    assert thermodynamically_blocked_ids(
        cycle_model, tol=1e-4, seed=0, only_thermodynamic=True
    ) == ["R1", "R2", "R3"]


@milp
@pytest.mark.parametrize("get_direction", [False, True])
def test_thermopt_cc_runs_milp_on_spectra_consistent_subnetwork(
    monkeypatch, cycle_model, get_direction
):
    """Both modes strip stoichiometrically blocked rxns via SPECTRA first."""
    dead1 = Metabolite("DEAD1")
    dead2 = Metabolite("DEAD2")
    r_dead1 = Reaction("R_dead1", lower_bound=0.0, upper_bound=1000.0)
    r_dead1.add_metabolites({dead1: 1.0})
    r_dead2 = Reaction("R_dead2", lower_bound=-1000.0, upper_bound=1000.0)
    r_dead2.add_metabolites({dead1: -1.0, dead2: 1.0})
    cycle_model.add_reactions([r_dead1, r_dead2])

    seen_models = []
    real_solve = consistency_module.solve_indicator_problem

    def _spy_solve(sub_model, *args, **kwargs):
        seen_models.append([r.id for r in sub_model.reactions])
        return real_solve(sub_model, *args, **kwargs)

    monkeypatch.setattr(consistency_module, "solve_indicator_problem", _spy_solve)

    verdicts, oriented = thermopt_cc(
        cycle_model, tol=1e-4, get_direction=get_direction, seed=0
    )

    assert seen_models
    for rxn_list in seen_models:
        assert "R_dead1" not in rxn_list
        assert "R_dead2" not in rxn_list
        assert set(rxn_list) == {"R1", "R2", "R3", "R4", "EX_A", "EX_D"}

    assert len(oriented.reactions) == 8
    assert verdicts["R_dead1"] == BLOCKED
    assert verdicts["R_dead2"] == BLOCKED
    assert verdicts["R1"] == BLOCKED
    assert verdicts["R4"] == (REVERSIBLE if get_direction else UNBLOCKED)

    # Also verify identical verdicts on the default persistent session path.
    monkeypatch.undo()
    verdicts_fast, oriented_fast = thermopt_cc(
        cycle_model, tol=1e-4, get_direction=get_direction, seed=0
    )
    assert verdicts_fast == verdicts
    assert len(oriented_fast.reactions) == 8


def test_invalid_tolerances_and_limits_raise(cycle_model):
    """Negative or inverted limits fail fast with ThermOptValueError."""
    with pytest.raises(ThermOptValueError):
        thermopt_cc(cycle_model, tol=0.0)
    with pytest.raises(ThermOptValueError):
        thermopt_cc(cycle_model, tol=1e-4, time_limit=20.0, max_time_limit=10.0)


@milp
@pytest.mark.parametrize("get_direction", [False, True])
def test_scaled_thermopt_cc_matches_session_in_both_modes(
    monkeypatch, double_cycle_model, get_direction
):
    """Scaled sparse-S_tic ThermOptCC matches indicator session verdicts."""
    # Add a stoichiometrically dead reaction and a reversible-bounds reaction
    # coupled to an irreversible step so only one direction is stoichiometrically
    # feasible.
    m_dead = Metabolite("M_dead")
    r_dead = Reaction("R_dead", lower_bound=-1000.0, upper_bound=1000.0)
    r_dead.add_metabolites({m_dead: 1.0})

    m_mid = Metabolite("M_mid")
    ex_in = Reaction("EX_in", lower_bound=-1000.0, upper_bound=0.0)
    ex_in.add_metabolites({m_mid: -1.0})
    r_oneway = Reaction("R_oneway_rev_bounds", lower_bound=-1000.0, upper_bound=1000.0)
    a_met = double_cycle_model.metabolites.get_by_id("A")
    r_oneway.add_metabolites({m_mid: -1.0, a_met: 1.0})
    double_cycle_model.add_reactions([r_dead, ex_in, r_oneway])

    ref_verdicts, _ = thermopt_cc(
        double_cycle_model, tol=1e-4, get_direction=get_direction, seed=0
    )

    monkeypatch.setattr(consistency_module, "SCALED_SUBNET_THRESHOLD", 1)
    scaled_verdicts, _ = thermopt_cc(
        double_cycle_model,
        tol=1e-4,
        get_direction=get_direction,
        seed=0,
        threads=2,
    )
    assert scaled_verdicts == ref_verdicts
