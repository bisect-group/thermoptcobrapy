"""Thermodynamically consistent context-specific models, ThermOptiCS.

CSM extraction normally asks for the most parsimonious sub-network carrying
non-zero flux through a given set of core reactions, and that flux is
usually required only to be flux consistent. This leaves a gap: a core
reaction can carry flux with support from a TIC, and the CSM then inherits
the TIC along with it.

ThermOptiCS closes the gap by requiring the flux to be thermodynamically
feasible as well, using the same indicator program as ThermOptCC. It works in
rounds, through the two MILP formulations the paper calls unBlockRxns and
minNetwork. Each round first establishes which of the still-unplaced core
reactions can carry thermodynamically feasible flux together, then identifies
a minimal network supporting them by penalising the inclusion of non-core
reactions (warm-started with ``x0`` from ``unBlockRxns``). Everything settled
drops out of the core and out of the penalty set, and the next round takes
what is left.
"""

from logging import getLogger
from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple
from warnings import warn

from ._milp import solve_indicator_problem
from ._orientation import prepare
from ._subset import subset_model
from ._tic import cycle_basis
from ._validation import validate_positive_finite
from .consistency import BLOCKED, thermopt_cc
from .exceptions import ThermOptInfeasibleCoreError

if TYPE_CHECKING:
    from cobra.core import Model

logger = getLogger(__name__)

#: Seconds allowed for each mixed-integer solve.
DEFAULT_TIME_LIMIT = 120.0


def thermoptics(
    model: "Model",
    core: Iterable[str],
    tol: float = 1e-4,
    do_tocc: bool = True,
    time_limit: float = DEFAULT_TIME_LIMIT,
    seed: Optional[int] = None,
) -> Tuple["Model", List[str]]:
    """Construct a thermodynamically consistent context-specific model.

    Parameters
    ----------
    model : cobra.Model
        The reference GEM to extract from. It is left unchanged.
    core : iterable of str
        The core reactions, which the resulting CSM has to carry non-zero
        flux through.
    tol : float, optional
        The flux a reaction has to reach to count as active (default 1e-4).
    do_tocc : bool, optional
        Whether to run ThermOptCC first and drop thermodynamically blocked
        reactions from the model and core (default True).
    time_limit : float, optional
        Seconds allowed for each mixed-integer solve (default 120).
    seed : int, optional
        A seed for Fast-SNP's random weights (default None).

    Returns
    -------
    tuple of (cobra.Model, list of str)
        The extracted model, and the core reactions that had to be dropped
        because they are thermodynamically blocked.

    Raises
    ------
    ThermOptInfeasibleCoreError
        If no thermodynamically feasible flux distribution activates any of
        the remaining core reactions.

    """
    tol = validate_positive_finite(tol, "tol")
    time_limit = validate_positive_finite(time_limit, "time_limit")

    working, flipped = prepare(model)
    if flipped:
        logger.info("oriented %d reverse-only reactions forward", len(flipped))

    all_ids = [rxn.id for rxn in working.reactions]
    known = set(all_ids)
    core_set = {rxn_id for rxn_id in core}
    unknown = core_set - known
    if unknown:
        raise KeyError(
            f"{len(unknown)} core reaction(s) are not in the model, "
            f"for example {sorted(unknown)[:5]}"
        )

    blocked_core: List[str] = []
    if do_tocc and working.reactions:
        verdicts, _ = thermopt_cc(
            working,
            tol=tol,
            get_direction=False,
            seed=seed,
            time_limit=time_limit,
            max_time_limit=max(time_limit, 3600.0),
        )
        blocked = {rxn_id for rxn_id, verdict in verdicts.items() if verdict == BLOCKED}
        blocked_core = [
            rxn_id for rxn_id in all_ids if rxn_id in core_set and rxn_id in blocked
        ]
        if blocked_core:
            warn(
                f"{len(blocked_core)} core reaction(s) are thermodynamically "
                "blocked and have been dropped from the core; they are "
                "returned alongside the model.",
                UserWarning,
                stacklevel=2,
            )
            core_set -= set(blocked_core)
        if blocked:
            unblocked_ids = [rxn_id for rxn_id in all_ids if rxn_id not in blocked]
            working = subset_model(working, unblocked_ids)
            known = set(unblocked_ids)

    if not core_set:
        return subset_model(working, set()), blocked_core

    tic_ids, basis = cycle_basis(working, tol, seed=seed)
    logger.info(
        "%d reactions can cycle; Fast-SNP returned %d basis vectors",
        len(tic_ids),
        basis.shape[1] if basis.size else 0,
    )

    minimal: set = set()
    penalty = known - core_set
    remaining = set(core_set)

    while remaining:
        feasible = solve_indicator_problem(
            working,
            tol=tol,
            tic_ids=tic_ids,
            basis=basis,
            objective_ids=remaining,
            maximise=True,
            minimum_for=None,
            time_limit=time_limit,
        )
        active = {rxn_id for rxn_id in feasible.active_ids() if rxn_id in remaining}
        if not active:
            raise ThermOptInfeasibleCoreError(
                f"None of the {len(remaining)} remaining core reaction(s) can "
                f"carry thermodynamically feasible flux (solver status "
                f"{feasible.status!r}). Run with do_tocc=True, which drops "
                f"the blocked ones first, or raise time_limit."
            )

        smallest = solve_indicator_problem(
            working,
            tol=tol,
            tic_ids=tic_ids,
            basis=basis,
            objective_ids=penalty,
            maximise=False,
            minimum_for=None,
            force_active=active,
            time_limit=time_limit,
            warm_start=feasible,
        )
        if not smallest.usable:
            raise ThermOptInfeasibleCoreError(
                f"The minimal-network step found nothing for {len(active)} "
                f"core reaction(s) already shown feasible (solver status "
                f"{smallest.status!r}). Raising time_limit usually helps."
            )

        # Every active reaction in smallest has minimum_for=None (at least tol);
        # checking 0.5 * tol stays strictly above solver feasibility noise on
        # inactive reactions while catching every reaction carrying real flux.
        carried = {
            rxn_id
            for rxn_id, value in smallest.fluxes.items()
            if abs(value) >= 0.5 * tol
        }
        chosen = set(smallest.active_ids()) | carried
        minimal |= chosen
        remaining -= chosen
        penalty -= chosen
        logger.debug(
            "round kept %d reactions, %d core still to place",
            len(chosen),
            len(remaining),
        )

    minimal |= core_set & known
    extracted = subset_model(working, minimal)
    logger.info("extracted %d of %d reactions", len(extracted.reactions), len(all_ids))
    return extracted, blocked_core
