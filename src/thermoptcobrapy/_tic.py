"""Isolating the part of a model where thermodynamically infeasible cycles live.

Every ThermOpt routine narrows the problem the same way before doing anything
expensive. Close all the exchange reactions and drop any positive lower bound,
and any non-zero flux the model can still carry is cycling flux: with no input
or output of nutrients, a steady state has no other option. The reactions that
remain flux consistent under those conditions are exactly the reactions that
can take part in a TIC.

That is a consistency check, done with SPECTRA, mirroring the MATLAB's own
``spectraCC``.
"""

from typing import TYPE_CHECKING, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp

from ._copy import copy_model
from ._nullspace import fast_snp
from ._subset import subset_model
from ._validation import validate_positive_finite
from .exceptions import ThermOptError

if TYPE_CHECKING:
    from cobra.core import Model


def exchange_reaction_ids(model: "Model") -> Set[str]:
    """Return the identifiers of the model's exchange reactions.

    Parameters
    ----------
    model : cobra.Model
        The model to inspect.

    Returns
    -------
    set of str
        The reactions that touch exactly one metabolite, which is what
        MATLAB's ``findExcRxns`` detects and what cobrapy calls a boundary
        reaction. Exchanges, demands and sinks all qualify.

    """
    return {rxn.id for rxn in model.reactions if rxn.boundary}


def consistent_reaction_ids(
    model: "Model", tol: float, seed: Optional[int] = None
) -> Set[str]:
    """Return the flux consistent reactions of a model.

    Parameters
    ----------
    model : cobra.Model
        The model to check. Its solver tolerances are preserved.
    tol : float
        The flux threshold a reaction has to reach.
    seed : int, optional
        A seed for SPECTRA's own randomisation (default None).

    Returns
    -------
    set of str
        The identifiers of the reactions that can carry flux.

    Raises
    ------
    ThermOptError
        If the installed ``cobra`` version predates
        ``cobra.flux_analysis.spectra_cc``.

    """
    tol = validate_positive_finite(tol, "tol")
    try:
        from cobra.flux_analysis import spectra_cc
    except ImportError as error:
        raise ThermOptError(
            "cobra.flux_analysis.spectra_cc is not available in the installed "
            "cobrapy version. Install the latest cobrapy from GitHub: "
            "pip install git+https://github.com/opencobra/cobrapy.git@devel"
        ) from error

    find_ids = None
    try:
        from cobra.flux_analysis.spectra_cc import _find_consistent_reaction_ids

        find_ids = _find_consistent_reaction_ids
    except ImportError:
        find_ids = None

    saved = {}
    saved_model_tol = getattr(model, "tolerance", None)
    tols = getattr(getattr(model, "solver", None), "configuration", None)
    tols = getattr(tols, "tolerances", None)
    if tols is not None:
        for attr in ("feasibility", "optimality", "integrality"):
            try:
                saved[attr] = getattr(tols, attr)
            except (AttributeError, ValueError):
                pass
        for attr in ("feasibility", "optimality"):
            try:
                setattr(tols, attr, 1e-9)
            except (AttributeError, ValueError):
                pass
    if saved_model_tol is not None and saved_model_tol > min(1e-9, 0.5 * tol):
        try:
            model.tolerance = min(1e-9, 0.5 * tol)
        except (AttributeError, ValueError):
            pass
    try:
        if find_ids is not None:
            ids, _ = find_ids(model, tol=tol, zero_cutoff=0.99 * tol, seed=seed)
        else:
            pruned = spectra_cc(
                model, tol=tol, zero_cutoff=0.99 * tol, seed=seed
            )
            ids = {rxn.id for rxn in pruned.reactions}
    finally:
        if saved_model_tol is not None:
            try:
                model.tolerance = saved_model_tol
            except (AttributeError, ValueError):
                pass
        if tols is not None:
            for attr, val in saved.items():
                if val is not None:
                    try:
                        setattr(tols, attr, val)
                    except (AttributeError, ValueError):
                        pass
    return ids


def cycle_submodel(model: "Model") -> "Model":
    """Return the model with its exchanges shut and positive lower bounds freed.

    Parameters
    ----------
    model : cobra.Model
        The model to restrict. It is left unchanged.

    Returns
    -------
    cobra.Model
        A copy in which every boundary reaction is pinned to zero flux and no
        reaction is forced to carry flux. Whatever stays consistent in it is
        cycling.

    """
    restricted = copy_model(model)
    for reaction in restricted.reactions:
        lower, upper = reaction.bounds
        if lower > 0.0:
            lower = 0.0
        if reaction.boundary:
            lower, upper = 0.0, 0.0
        if (lower, upper) != reaction.bounds:
            reaction.bounds = (lower, upper)
    return restricted


def cycle_reaction_ids(
    model: "Model", tol: float, seed: Optional[int] = None
) -> List[str]:
    """Return the reactions that can take part in an internal cycle.

    Parameters
    ----------
    model : cobra.Model
        The model to inspect, already oriented. It is left unchanged.
    tol : float
        The flux threshold a reaction has to reach to count as cycling.
    seed : int, optional
        A seed for SPECTRA's own randomisation (default None).

    Returns
    -------
    list of str
        The identifiers, in model order.

    """
    tol = validate_positive_finite(tol, "tol")
    consistent = consistent_reaction_ids(cycle_submodel(model), tol, seed=seed)
    return [rxn.id for rxn in model.reactions if rxn.id in consistent]


def cycle_basis(
    model: "Model", tol: float, seed: Optional[int] = None
) -> Tuple[List[str], np.ndarray]:
    """Return the cycle reactions of a model and a sparse basis for them.

    Parameters
    ----------
    model : cobra.Model
        The model to inspect, already oriented. It is left unchanged.
    tol : float
        The flux threshold a reaction has to reach to count as cycling.
    seed : int, optional
        A seed for the randomisation in both the consistency pre-check
        (SPECTRA's own) and Fast-SNP's random weights (default None). The
        same seed is used for both.

    Returns
    -------
    tuple of (list of str, numpy.ndarray)
        The cycling reactions in model order, and the ``n_tic x K`` basis
        whose rows follow them. Both are empty when the model has no cycles.

    """
    tol = validate_positive_finite(tol, "tol")
    restricted = cycle_submodel(model)
    consistent = consistent_reaction_ids(restricted, tol, seed=seed)
    tic_ids = [rxn.id for rxn in model.reactions if rxn.id in consistent]
    if not tic_ids:
        return [], np.zeros((0, 0))

    reduced = subset_model(restricted, consistent)
    # Use a numerical zero tolerance (not the biological threshold tol) when
    # extracting the null-space basis so neither coarse tol values nor small
    # stoichiometric entries truncate valid basis vectors.
    basis = fast_snp(reduced, v_tol=1e-9, seed=seed)
    assert [rxn.id for rxn in reduced.reactions] == tic_ids
    return tic_ids, basis


def cycle_stoichiometry(
    model: "Model", tol: float, seed: Optional[int] = None
) -> Tuple[List[str], Optional[sp.csc_matrix]]:
    """Return cycling reaction IDs and the sparse stoichiometry of their submodel.

    Every reaction retained in ``reduced`` is stoichiometrically consistent
    with boundaries closed and has ``0`` inside ``[lb, ub]``, so a strict
    interior steady-state vector exists on ``reduced`` and the bounded cycle
    space spans the entire linear null space ``ker(S_tic)``. Consequently,
    ``{G : N_snp^T G = 0}`` is algebraically identical to
    ``{G : exists mu, G - S_tic^T mu = 0}``, avoiding dense ``O(n_tic * K)``
    null-space matrices on large genome-scale models.

    Parameters
    ----------
    model : cobra.Model
        The model to inspect, already oriented. Left unchanged.
    tol : float
        Flux threshold a reaction has to reach to count as cycling.
    seed : int, optional
        Seed for SPECTRA's randomisation (default None).

    Returns
    -------
    tuple of (list of str, scipy.sparse.csc_matrix or None)
        The cycling reaction identifiers in model order, and the
        ``m_mets x len(tic_ids)`` sparse stoichiometric matrix of the cycling
        submodel (``None`` when no reaction can cycle).

    """
    from cobra.util.array import create_stoichiometric_matrix

    tol = validate_positive_finite(tol, "tol")
    restricted = cycle_submodel(model)
    consistent = consistent_reaction_ids(restricted, tol, seed=seed)
    tic_ids = [rxn.id for rxn in model.reactions if rxn.id in consistent]
    if not tic_ids:
        return [], None

    reduced = subset_model(restricted, consistent)
    assert [rxn.id for rxn in reduced.reactions] == tic_ids
    s_tic_csc = create_stoichiometric_matrix(reduced, array_type="dok").tocsc()
    return tic_ids, s_tic_csc
