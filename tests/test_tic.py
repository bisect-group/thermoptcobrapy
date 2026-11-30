"""Test the cycle sub-model machinery and its SPECTRA dependency."""

import numpy as np
import pytest

from thermoptcobrapy import ThermOptError, prepare
from thermoptcobrapy._tic import (
    consistent_reaction_ids,
    cycle_basis,
    cycle_stoichiometry,
)

from .conftest import milp


@milp
def test_missing_spectra_cc_is_a_clear_error(monkeypatch, cycle_model):
    """Test that an older cobrapy lacking spectra_cc fails loudly and clearly."""
    import cobra.flux_analysis as fa

    monkeypatch.delattr(fa, "spectra_cc", raising=False)
    monkeypatch.setitem(
        __import__("sys").modules, "cobra.flux_analysis.spectra_cc", None
    )

    with pytest.raises(ThermOptError, match="spectra_cc is not available"):
        consistent_reaction_ids(cycle_model, tol=1e-4)


@milp
def test_cycle_stoichiometry_matches_cycle_basis_orthogonality(
    double_cycle_model, acyclic_model
):
    """Sparse S_tic has ker(S_tic) == span(basis) and returns None when acyclic."""
    oriented, _ = prepare(double_cycle_model)
    ids_basis, basis = cycle_basis(oriented, tol=1e-4, seed=0)
    ids_stic, s_tic_csc = cycle_stoichiometry(oriented, tol=1e-4, seed=0)

    assert ids_stic == ids_basis
    assert s_tic_csc is not None
    assert s_tic_csc.shape[1] == len(ids_stic)
    assert np.max(np.abs(s_tic_csc.toarray() @ basis)) < 1e-8

    acyc_oriented, _ = prepare(acyclic_model)
    acyc_ids, acyc_stic = cycle_stoichiometry(acyc_oriented, tol=1e-4, seed=0)
    assert acyc_ids == []
    assert acyc_stic is None
