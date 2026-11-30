"""Test loopless flux sampling (ADSB-ThermOptFlux, ll-ACHRB, HR) and loopless FVA."""

import numpy as np
import pytest
from cobra import Metabolite, Model, Reaction
from cobra.util.array import create_stoichiometric_matrix

from thermoptcobrapy import (
    loopless_check_lp,
    loopless_check_nint,
    loopless_check_tof,
    loopless_flux_sampler,
    loopless_fva,
    psrf,
    thermopt_enum_milp,
    tic_matrix,
)

from .conftest import milp


@pytest.fixture
def diamond_loop_model() -> Model:
    """A network with an active internal cycle embedded in throughput pathways.

    Metabolites A, B, C with exchanges EX_A and EX_C:
    - R1: A <-> B
    - R2: B <-> C
    - R3: C <-> A   (R1 + R2 + R3 is a TIC, yet each reaction can also carry
                     legitimate loopless throughput between EX_A and EX_C!)
    """
    model = Model("diamond_loop")
    model.solver = "gurobi"
    a, b, c = Metabolite("A"), Metabolite("B"), Metabolite("C")
    rxns = []
    for rid, stoich in (
        ("R1", {a: -1.0, b: 1.0}),
        ("R2", {b: -1.0, c: 1.0}),
        ("R3", {c: -1.0, a: 1.0}),
        ("EX_A", {a: -1.0}),
        ("EX_C", {c: -1.0}),
    ):
        r = Reaction(rid, lower_bound=-100.0, upper_bound=100.0)
        r.add_metabolites(stoich)
        rxns.append(r)
    model.add_reactions(rxns)
    return model


@milp
def test_loopless_checks_agree_on_loopy_and_loopless_points(diamond_loop_model):
    """TOF, NINT, and LP loop checks all reject pure loops and accept throughput."""
    cycles, directions, _, oriented = thermopt_enum_milp(diamond_loop_model)
    rxn_ids = [r.id for r in oriented.reactions]
    tmat = tic_matrix(rxn_ids, cycles, directions)
    n_int = np.array([[1.0], [1.0], [1.0]])

    # Point 1: pure loop (R1=10, R2=10, R3=10) -> infeasible
    # Point 2: throughput A -> B -> C (EX_A=-10, R1=10, R2=10, EX_C=10) -> feasible
    # Point 3: split throughput (EX_A=-10, R1=5, R2=5, R3=-5, EX_C=10) -> feasible
    pts = np.array(
        [
            [10.0, 10.0, 5.0],    # R1
            [10.0, 10.0, 5.0],    # R2
            [10.0, 0.0, -5.0],    # R3
            [0.0, -10.0, -10.0],  # EX_A
            [0.0, 10.0, 10.0],    # EX_C
        ]
    )
    int_idx = [0, 1, 2]

    tof_ok = loopless_check_tof(pts, tmat, int_indices=int_idx)
    nint_ok = loopless_check_nint(pts, n_int, int_indices=int_idx)
    lp_ok = loopless_check_lp(
        pts, n_int, int_indices=int_idx, solver_interface=oriented.problem
    )

    assert list(tof_ok) == [False, True, True]
    assert list(nint_ok) == [False, True, True]
    assert list(lp_ok) == [False, True, True]


@milp
def test_loopless_fva_eliminates_isolated_tic(cycle_model):
    """Loopless FVA collapses isolated TIC bounds to [0, 0]."""
    ranges = loopless_fva(cycle_model, loopless=True, seed=0)
    assert ranges.loc["R1", "minimum"] == 0.0
    assert ranges.loc["R1", "maximum"] == 0.0
    assert ranges.loc["R4", "maximum"] == 1000.0


@milp
def test_loopless_fva_subset_and_parallel_agree_with_thermopt_cc(double_cycle_model):
    """Parallel and subset loopless FVA match thermopt_cc blocked verdicts."""
    from thermoptcobrapy import BLOCKED, UNBLOCKED, thermopt_cc

    verdicts, oriented = thermopt_cc(double_cycle_model, tol=1e-4, seed=0)
    full_ranges = loopless_fva(oriented, loopless=True, seed=0, processes=2)
    sub_ranges = loopless_fva(
        oriented,
        loopless=True,
        seed=0,
        reaction_list=["R1", "R4"],
        processes=1,
    )
    assert list(sub_ranges.index) == ["R1", "R4"]
    assert np.allclose(sub_ranges.to_numpy(), full_ranges.loc[["R1", "R4"]].to_numpy())

    for rxn_id, verdict in verdicts.items():
        span = max(
            abs(full_ranges.loc[rxn_id, "minimum"]),
            abs(full_ranges.loc[rxn_id, "maximum"]),
        )
        if verdict == BLOCKED:
            assert span < 1e-4
        else:
            assert verdict == UNBLOCKED
            assert span >= 1e-4


@milp
@pytest.mark.parametrize("algorithm", ["ADSB", "ll_ACHRB", "HR"])
@pytest.mark.parametrize("loopcheck", ["TOF", "NINT", "LP"])
def test_loopless_flux_sampler_produces_balanced_loopless_samples(
    diamond_loop_model, algorithm, loopcheck
):
    """Every sampler + loopcheck combination yields mass-balanced, TIC-free samples."""
    if algorithm == "ADSB" and loopcheck == "LP":
        steps = 10
        n_samp = 30
    else:
        steps = 15
        n_samp = 60

    cycles, directions, _, oriented = thermopt_enum_milp(diamond_loop_model)
    res = loopless_flux_sampler(
        oriented,
        num_samples=n_samp,
        algorithm=algorithm,
        loopless=True,
        loopcheck=loopcheck,
        cycles=cycles,
        directions=directions,
        steps_per_point=steps,
        warm_up=False,
        diagnostics=True,
        seed=7,
    )

    df = res.to_frame(full_model=True)
    assert df.shape == (n_samp, len(oriented.reactions))

    # 1. Steady-state mass balance S v = 0 across all samples
    s_mat = np.asarray(
        create_stoichiometric_matrix(oriented, array_type="dense"), dtype=float
    )
    sample_mat = df.to_numpy().T  # n_rxns x n_samples
    assert np.max(np.abs(s_mat @ sample_mat)) < 1e-6

    # 2. Box bounds respected
    lbs = np.array([r.lower_bound for r in oriented.reactions])[:, None]
    ubs = np.array([r.upper_bound for r in oriented.reactions])[:, None]
    assert np.all(sample_mat >= lbs - 1e-7)
    assert np.all(sample_mat <= ubs + 1e-7)

    # 3. Every single sample is strictly free of TICs!
    tmat = tic_matrix([r.id for r in oriented.reactions], cycles, directions)
    assert np.all(loopless_check_tof(sample_mat, tmat, v_tol=1e-7))


def test_psrf_near_one_on_stationary_chains():
    """Stationary Gaussian chains yield split-R_hat close to 1."""
    rng = np.random.default_rng(123)
    chains = rng.standard_normal((400, 4, 3))
    r_hat, r_int, n_eff, tau, thin = psrf(chains, compute_autocorr=True)

    assert r_hat.shape == (4,)
    assert np.all((r_hat > 0.9) & (r_hat < 1.15))
    assert np.all(n_eff > 50.0)
    assert np.all(tau >= 1.0)
    assert np.all(thin >= 2.0)
