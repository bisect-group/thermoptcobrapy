"""Enumerating a model's thermodynamically infeasible cycles (TICs).

``thermopt_enum_milp`` minimises the *number* of active reactions in a cycle
sub-model and excludes each TIC it finds with a no-good cut, so the next
solve has to produce a different one. It needs a real mixed-integer solver.

It works on the cycle sub-model: exchanges shut, positive lower bounds
released, so any non-zero flux left is cycling flux.
"""

import time
from logging import getLogger
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from cobra.util.array import create_stoichiometric_matrix
from optlang.interface import FEASIBLE, OPTIMAL
from optlang.symbolics import Zero

from ._copy import copy_model
from ._orientation import flip_reverse_only, normalise_bounds
from ._subset import subset_model
from ._tic import consistent_reaction_ids, exchange_reaction_ids
from ._validation import validate_positive_finite
from .exceptions import ThermOptSolverError, ThermOptTimeLimitError

if TYPE_CHECKING:
    from cobra.core import Model

logger = getLogger(__name__)

#: The default flux threshold used throughout the enumerator.
CYCLE_TOL = 1.0
#: Fluxes below ``tol * SUPPORT_FRACTION`` are not part of the cycle.
SUPPORT_FRACTION = 1e-3
#: Integrality tolerance enforced during cycle enumeration MILPs.
ENUM_INTEGRALITY = 1e-9
#: Feasibility tolerance enforced during cycle enumeration MILPs.
ENUM_FEASIBILITY = 1e-8
USABLE_FEAS = frozenset({OPTIMAL, FEASIBLE})


def _prepare_for_enumeration(model: "Model") -> "Model":
    """Return the oriented copy the enumerator starts from (`modModel`)."""
    working = copy_model(model)
    flip_reverse_only(working)
    for reaction in working.reactions:
        lower, upper = reaction.bounds
        if lower > 0.0:
            reaction.bounds = (0.0, upper)
    normalise_bounds(working)
    return working


def _close_exchanges(model: "Model") -> "Model":
    """Return a copy with every boundary reaction pinned shut."""
    closed = copy_model(model)
    exchanges = exchange_reaction_ids(closed)
    for reaction in closed.reactions:
        if reaction.id in exchanges:
            reaction.bounds = (0.0, 0.0)
    return closed


def reaction_order(model: "Model") -> List[str]:
    """Order reactions by the size of the component they belong to.

    Parameters
    ----------
    model : cobra.Model
        The model to order.

    Returns
    -------
    list of str
        The reaction identifiers, smallest connected component first and
        model order within a component.

    """
    neighbours: Dict[str, Set[str]] = {rxn.id: set() for rxn in model.reactions}
    for metabolite in model.metabolites:
        touching = [rxn.id for rxn in metabolite.reactions]
        for rxn_id in touching:
            neighbours[rxn_id].update(touching)

    seen: Set[str] = set()
    components: List[List[str]] = []
    for reaction in model.reactions:
        if reaction.id in seen:
            continue
        stack, component = [reaction.id], []
        seen.add(reaction.id)
        while stack:
            current = stack.pop()
            component.append(current)
            for other in neighbours[current]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        components.append(component)

    position = {rxn.id: i for i, rxn in enumerate(model.reactions)}
    components.sort(key=lambda comp: (len(comp), min(position[r] for r in comp)))
    return [
        rxn_id
        for component in components
        for rxn_id in sorted(component, key=lambda r: position[r])
    ]


def _can_force(reaction, direction: float, magnitude: float) -> bool:
    """Return whether ``reaction``'s bounds admit flux in ``direction``."""
    lower, upper = reaction.bounds
    if direction > 0:
        return max(magnitude, lower) <= upper
    return -magnitude >= lower


def _force(reaction, direction: float, magnitude: float) -> bool:
    """Pin a reaction to carry flux in one direction, if it can."""
    lower, upper = reaction.bounds
    if direction > 0:
        wanted = max(magnitude, lower)
        if wanted > upper:
            return False
        reaction.bounds = (wanted, upper)
    else:
        wanted = -magnitude
        if wanted < lower:
            return False
        reaction.bounds = (lower, wanted)
    return True


def _support(
    fluxes: Dict[str, float], order: Sequence[str], tol: float = CYCLE_TOL
) -> List[str]:
    """Return the reactions carrying flux, in the given order."""
    peak = max((abs(v) for v in fluxes.values()), default=0.0)
    cutoff = (
        max(1e-7, min(tol * SUPPORT_FRACTION, peak * 1e-6))
        if peak > 0.0
        else tol * SUPPORT_FRACTION
    )
    return [rxn_id for rxn_id in order if abs(fluxes.get(rxn_id, 0.0)) >= cutoff]


def _remaining_budget(deadline: Optional[float]) -> Optional[float]:
    """Return remaining seconds until ``deadline``, raising if expired."""
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0.0:
        raise ThermOptTimeLimitError(
            "thermopt_enum_milp exceeded time_limit before completing TIC enumeration."
        )
    return left


def _cycle_milp(
    model: "Model",
    core_id: str,
    direction: float,
    cuts: Sequence[Set[str]],
    minimise: bool,
    tol: float = CYCLE_TOL,
    deadline: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    """Find a cycle through one reaction, excluding the cycles already found."""
    budget = _remaining_budget(deadline)

    # A 1-reaction empty-stoichiometry cycle {core_id} already in cuts leaves
    # no proper subset to branch on and excludes every superset.
    if any(cut <= {core_id} for cut in cuts):
        return None

    core_rxn = model.reactions.get_by_id(core_id)
    if not _can_force(core_rxn, direction, tol):
        return None

    prob = model.problem
    indicators: Dict[str, object] = {}
    to_add, coefficients = [], []

    for reaction in model.reactions:
        if reaction.id == core_id:
            continue
        lower, upper = reaction.bounds
        switch = prob.Variable(f"to_y_{reaction.id}", type="binary")
        indicators[reaction.id] = switch
        to_add.append(switch)
        # v_i >= lb_i y_i and v_i <= ub_i y_i, so y_i off pins the reaction.
        low = prob.Constraint(Zero, name=f"to_yl_{reaction.id}", lb=0.0)
        high = prob.Constraint(Zero, name=f"to_yu_{reaction.id}", ub=0.0)
        to_add.extend([low, high])
        coefficients.append(
            (
                low,
                {
                    reaction.forward_variable: 1.0,
                    reaction.reverse_variable: -1.0,
                    switch: -lower,
                },
            )
        )
        coefficients.append(
            (
                high,
                {
                    reaction.forward_variable: 1.0,
                    reaction.reverse_variable: -1.0,
                    switch: -upper,
                },
            )
        )

    for number, cut in enumerate(cuts):
        terms = {indicators[r]: 1.0 for r in cut if r in indicators}
        if not terms:
            continue
        constraint = prob.Constraint(
            Zero, name=f"to_cut_{number}", ub=float(len(terms) - 1)
        )
        to_add.append(constraint)
        coefficients.append((constraint, terms))

    with model:
        if not _force(model.reactions.get_by_id(core_id), direction, tol):
            return None
        model.add_cons_vars(to_add)
        model.solver.update()
        for constraint, terms in coefficients:
            constraint.set_linear_coefficients(terms)
        to_add.reverse()

        model.objective = prob.Objective(Zero, direction="min")
        if minimise and indicators:
            model.objective.set_linear_coefficients(
                {switch: 1.0 for switch in indicators.values()}
            )
        configuration = model.solver.configuration
        previous_timeout = configuration.timeout
        previous_integrality = previous_feasibility = None
        try:
            previous_integrality = configuration.tolerances.integrality
            configuration.tolerances.integrality = ENUM_INTEGRALITY
        except (AttributeError, ValueError):
            pass
        try:
            previous_feasibility = configuration.tolerances.feasibility
            if previous_feasibility < ENUM_FEASIBILITY:
                configuration.tolerances.feasibility = ENUM_FEASIBILITY
        except (AttributeError, ValueError):
            pass
        if budget is not None:
            configuration.timeout = max(1, int(round(budget)))
        try:
            model.solver.optimize()
            status = model.solver.status
            if status == "time_limit" or (
                deadline is not None and time.monotonic() >= deadline
            ):
                raise ThermOptTimeLimitError(
                    "thermopt_enum_milp hit time_limit before proving whether "
                    f"more TICs exist through {core_id!r}."
                )
            # Minimisation must reach OPTIMAL so composite unions of two TICs
            # are never mistaken for an elementary TIC.
            acceptable = {OPTIMAL} if minimise else USABLE_FEAS
            if status not in acceptable:
                return None

            fluxes = {rxn.id: rxn.flux for rxn in model.reactions}
            y_vals = {r: var.primal for r, var in indicators.items()}

            # Audit binary integrality, core flux, and no-good cut compliance
            # so defective MILP solvers (e.g. GLPK) fail loudly instead of
            # looping indefinitely or returning non-cycles.
            for r, yv in y_vals.items():
                if min(abs(yv), abs(yv - 1.0)) > 1e-3:
                    raise ThermOptSolverError(
                        f"{type(model.solver).__module__} returned non-binary "
                        f"indicator y[{r!r}]={yv:.4g} in thermopt_enum_milp. "
                        "Use Gurobi or CPLEX.",
                        status=status,
                    )
                rxn = model.reactions.get_by_id(r)
                y_leak = max(1e-5, tol * SUPPORT_FRACTION * 0.5)
                if yv < 0.5 and abs(fluxes[r]) > y_leak:
                    raise ThermOptSolverError(
                        f"{type(model.solver).__module__} returned flux "
                        f"{fluxes[r]:.3g} on {r!r} with y=0. Use Gurobi or CPLEX.",
                        status=status,
                    )
                if rxn.lower_bound >= 0.0 and fluxes[r] < -1e-5:
                    raise ThermOptSolverError(
                        f"{type(model.solver).__module__} violated lb on {r!r}.",
                        status=status,
                    )
            if direction > 0 and fluxes[core_id] < tol * 0.99:
                raise ThermOptSolverError(
                    f"{type(model.solver).__module__} failed to drive {core_id!r} "
                    f"to +{tol:g} (got {fluxes[core_id]:.3g}).",
                    status=status,
                )
            if direction < 0 and fluxes[core_id] > -tol * 0.99:
                raise ThermOptSolverError(
                    f"{type(model.solver).__module__} failed to drive {core_id!r} "
                    f"to -{tol:g} (got {fluxes[core_id]:.3g}).",
                    status=status,
                )
            active_support = set(
                _support(fluxes, [rxn.id for rxn in model.reactions], tol=tol)
            )
            for cut in cuts:
                if cut <= active_support and not minimise:
                    # In feasibility mode, active_support can be a union only if
                    # at least one y in cut was 0 yet carried flux (already caught),
                    # unless cut had no indicators.
                    pass
                if minimise and cut <= active_support:
                    raise ThermOptSolverError(
                        f"{type(model.solver).__module__} returned an excluded "
                        f"cycle {sorted(cut)} despite its no-good cut. "
                        "Use Gurobi or CPLEX.",
                        status=status,
                    )
            if model.metabolites:
                s_mat = np.asarray(
                    create_stoichiometric_matrix(model, array_type="dense"),
                    dtype=float,
                )
                v_vec = np.array([fluxes[rxn.id] for rxn in model.reactions])
                if float(np.abs(s_mat @ v_vec).max()) > max(1e-4, 1e-4 * tol):
                    raise ThermOptSolverError(
                        f"{type(model.solver).__module__} returned a non-steady-state "
                        "vector in thermopt_enum_milp.",
                        status=status,
                    )
            return fluxes
        finally:
            configuration.timeout = previous_timeout
            for attribute, value in (
                ("integrality", previous_integrality),
                ("feasibility", previous_feasibility),
            ):
                if value is None:
                    continue
                try:
                    setattr(configuration.tolerances, attribute, value)
                except (AttributeError, ValueError):
                    pass


def _tic_models(
    model: "Model",
    core_id: str,
    direction: float,
    cuts: List[Set[str]],
    tol: float = CYCLE_TOL,
    deadline: Optional[float] = None,
) -> Tuple[List[List[str]], List[List[float]]]:
    """Recursively pull out the cycles through one reaction."""
    _remaining_budget(deadline)
    order = [rxn.id for rxn in model.reactions]
    feasible = _cycle_milp(
        model, core_id, direction, cuts, minimise=False, tol=tol, deadline=deadline
    )
    if feasible is None:
        return [], []
    support = _support(feasible, order, tol=tol)
    if core_id not in support:
        return [], []

    narrowed = subset_model(model, set(support))
    inner_cuts = [cut for cut in cuts if cut <= set(support)]
    smallest = _cycle_milp(
        narrowed,
        core_id,
        direction,
        inner_cuts,
        minimise=True,
        tol=tol,
        deadline=deadline,
    )
    if smallest is None:
        return [], []
    cycle = _support(smallest, [rxn.id for rxn in narrowed.reactions], tol=tol)
    if core_id not in cycle:
        return [], []

    fluxes = [smallest[rxn_id] for rxn_id in cycle]
    cuts.append(set(cycle))
    deeper, deeper_flux = _tic_models(
        narrowed, core_id, direction, cuts, tol=tol, deadline=deadline
    )
    return [cycle] + deeper, [fluxes] + deeper_flux


def thermopt_enum_milp(
    model: "Model",
    tol: float = CYCLE_TOL,
    time_limit: Optional[float] = None,
    seed: Optional[int] = None,
) -> Tuple[List[List[str]], List[List[float]], List[str], "Model"]:
    """Enumerate all TICs of a model by mixed-integer programming.

    Parameters
    ----------
    model : cobra.Model
        The GEM to search. It is left unchanged.
    tol : float, optional
        The flux threshold for the internal flux consistency check and core
        cycle activation (default 1).
    time_limit : float, optional
        Total wall-clock seconds allowed for enumeration (default None).
        Raises :class:`~thermoptcobrapy.ThermOptTimeLimitError` if exceeded
        before enumeration finishes.
    seed : int, optional
        Optional seed for SPECTRA's consistency pre-checks (default None).

    Returns
    -------
    tuple of (list of list of str, list of list of float, list of str, cobra.Model)
        The TICs, the relative flux coefficient of each of their reactions
        normalised so the smallest magnitude is 1, the superset of all
        reactions taking part in a TIC, and the oriented working model
        (``modModel``).

    """
    tol = validate_positive_finite(tol, "tol")
    deadline = None
    if time_limit is not None:
        time_limit = validate_positive_finite(time_limit, "time_limit")
        deadline = time.monotonic() + time_limit

    working = _prepare_for_enumeration(model)
    if not working.reactions:
        return [], [], [], working

    closed = _close_exchanges(working)
    cycling = consistent_reaction_ids(closed, tol, seed=seed)
    if not cycling:
        return [], [], [], working

    cycle_rxns = [rxn.id for rxn in working.reactions if rxn.id in cycling]
    search = subset_model(closed, cycling)
    pending = reaction_order(search)

    cycles: List[List[str]] = []
    directions: List[List[float]] = []

    while pending:
        _remaining_budget(deadline)
        head = pending[0]
        reversible = {rxn.id for rxn in search.reactions if rxn.lower_bound < 0.0}
        cuts: List[Set[str]] = []

        forward_cycles: List[Tuple[List[str], List[float]]] = []
        while True:
            found, found_flux = _tic_models(
                search, head, 1.0, cuts, tol=tol, deadline=deadline
            )
            if not found:
                break
            for cycle, flux in zip(found, found_flux):
                normed = _normalise(flux)
                cycles.append(cycle)
                directions.append(normed)
                forward_cycles.append((cycle, normed))

        reverse_cuts: List[Set[str]] = []
        for cycle, normed in forward_cycles:
            if set(cycle) <= reversible:
                cycles.append(list(cycle))
                directions.append([-value for value in normed])
                reverse_cuts.append(set(cycle))

        if head in reversible:
            while True:
                found, found_flux = _tic_models(
                    search, head, -1.0, reverse_cuts, tol=tol, deadline=deadline
                )
                if not found:
                    break
                for cycle, flux in zip(found, found_flux):
                    cycles.append(cycle)
                    directions.append(_normalise(flux))

        search.reactions.get_by_id(head).bounds = (0.0, 0.0)
        still = consistent_reaction_ids(search, tol, seed=seed)
        search = subset_model(search, still)
        pending = [rxn_id for rxn_id in pending if rxn_id in still]
        logger.debug("%d reactions left to enumerate", len(pending))

    logger.info("found %d cycles over %d reactions", len(cycles), len(cycle_rxns))
    return cycles, directions, cycle_rxns, working


def _normalise(fluxes: Sequence[float]) -> List[float]:
    """Scale a cycle's fluxes so the smallest magnitude is one."""
    smallest = min(abs(value) for value in fluxes)
    if smallest == 0.0:
        return list(fluxes)
    return [value / smallest for value in fluxes]
