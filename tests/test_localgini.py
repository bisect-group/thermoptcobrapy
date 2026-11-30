"""Test LocalGini reaction importance and core extraction."""

import numpy as np
import pandas as pd
import pytest

from thermoptcobrapy import (
    LOCALGINI_METHODS,
    ThermOptValueError,
    gini_reaction_importance,
    gini_threshold,
    localgini_core_reactions,
    thermoptics,
)

from .conftest import milp


@pytest.fixture
def gpr_cycle_model(cycle_model):
    """Attach representative single, AND-complex, and OR-isozyme GPRs."""
    cycle_model.reactions.R1.gene_reaction_rule = "g1"
    cycle_model.reactions.R2.gene_reaction_rule = "g2 and g3"
    cycle_model.reactions.R3.gene_reaction_rule = "g4"
    cycle_model.reactions.R4.gene_reaction_rule = "(g1 and g2) or g5"
    # EX_A and EX_D remain non-gene-associated (no GPR).
    return cycle_model


@pytest.fixture
def expression_df() -> pd.DataFrame:
    """Multi-context expression table with clear context specificity."""
    return pd.DataFrame(
        {
            "ctx_high": [100.0, 80.0, 90.0, 1.0, 120.0],
            "ctx_mid": [10.0, 15.0, 12.0, 50.0, 5.0],
            "ctx_low": [1.0, 2.0, 1.0, 2.0, 1.0],
        },
        index=["g1", "g2", "g3", "g4", "g5"],
    )


def test_gini_threshold_matches_analytical_formula():
    """Verify Gini coefficient percentile threshold on a known vector."""
    data = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 9.0]])
    thr = gini_threshold(data)
    assert thr[0] == 0.0
    assert 1.0 <= thr[1] <= 9.0


@pytest.mark.parametrize("ths", [1, 2, 3])
@pytest.mark.parametrize("method", LOCALGINI_METHODS)
def test_all_methods_and_threshold_levels_produce_finite_scores(
    gpr_cycle_model, expression_df, ths, method
):
    """Every (MeM, ThS) combination returns a clean finite DataFrame."""
    scores = gini_reaction_importance(
        expression_df, gpr_cycle_model, method=method, ths=ths
    )
    assert list(scores.index) == [r.id for r in gpr_cycle_model.reactions]
    assert list(scores.columns) == ["ctx_high", "ctx_mid", "ctx_low"]
    assert np.all(np.isfinite(scores.to_numpy()))

    # Non-GPR reactions (EX_A, EX_D) follow MATLAB neutral assignments.
    if method == "FASTCORE":
        assert (scores.loc["EX_A"] == 0.0).all()
        assert set(np.unique(scores.to_numpy())) <= {0.0, 1.0}
    elif method == "iMAT":
        assert (scores.loc["EX_A"] == 5.0).all()
        assert set(np.unique(scores.to_numpy())) <= {0.0, 5.0, 10.0}
    elif method == "MBA":
        assert (scores.loc["EX_A"] == 0.0).all()
        assert set(np.unique(scores.to_numpy())) <= {0.0, 1.0, 2.0}
    elif method == "mCADRE":
        assert np.all((scores.to_numpy() >= 0.0) & (scores.to_numpy() <= 1.0))


def test_matlab_dict_input_and_core_rxn_override(gpr_cycle_model, expression_df):
    """Test dict input format and manual core_rxns promotion."""
    matlab_struct = {
        "value": expression_df.to_numpy(),
        "genes": list(expression_df.index),
        "context": list(expression_df.columns),
    }
    scores = gini_reaction_importance(
        matlab_struct,
        gpr_cycle_model,
        method="FASTCORE",
        core_rxns=["EX_A"],
    )
    assert (scores.loc["EX_A"] == 1.0).all()
    assert scores.loc["R4", "ctx_high"] == 1.0
    assert scores.loc["R4", "ctx_low"] == 0.0


@milp
def test_localgini_into_thermoptics_end_to_end(gpr_cycle_model, expression_df):
    """End-to-end protocol test: expression -> LocalGini core -> ThermOptiCS CSM."""
    core = localgini_core_reactions(
        expression_df, gpr_cycle_model, context="ctx_high"
    )
    assert "R4" in core
    assert "R1" in core  # R1 is in TIC, so ThermOptiCS should warn and drop it

    with pytest.warns(UserWarning, match="thermodynamically blocked"):
        csm, blocked_core = thermoptics(
            gpr_cycle_model, core=core, tol=1e-4, seed=0
        )

    assert "R1" in blocked_core
    assert "R4" in {r.id for r in csm.reactions}
    assert {"R1", "R2", "R3"} & {r.id for r in csm.reactions} == set()


def test_invalid_localgini_inputs_raise(gpr_cycle_model, expression_df):
    """Invalid method, ThS, or percentile bounds raise ThermOptValueError."""
    with pytest.raises(ThermOptValueError):
        gini_reaction_importance(expression_df, gpr_cycle_model, method="UNKNOWN")
    with pytest.raises(ThermOptValueError):
        gini_reaction_importance(expression_df, gpr_cycle_model, ths=4)
    with pytest.raises(ThermOptValueError):
        gini_reaction_importance(expression_df, gpr_cycle_model, lt=80, ut=20)
