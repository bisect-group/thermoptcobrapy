"""Orienting reactions and taming bounds, as every ThermOpt routine does first.

Each entry point in the MATLAB package opens with the same two steps:

.. code-block:: matlab

    IrR = model.ub<=0;                  % irreversible in the reverse direction
    temp = model.ub(IrR);
    model.S(:,IrR) = -model.S(:,IrR);
    model.ub(IrR) = -1*model.lb(IrR);
    model.lb(IrR) = -1*temp;

    temp1 = max(abs(model.lb));         % normalise extreme bounds to max 1000
    temp2 = max(abs(model.ub));
    model.lb(abs(model.lb)==temp1) = sign(model.lb(abs(model.lb)==temp1))*1000;
    model.ub(abs(model.ub)==temp2) = sign(model.ub(abs(model.ub)==temp2))*1000;

The first is a change of variables: negating a reaction's column, negating its
objective coefficient, and swapping/negating its bounds leave the network and
objective unchanged while ensuring no active reaction is restricted to
negative flux.

The second clamps extreme default bounds exceeding ``BOUND_NORM`` (such as
``10000``, ``1000000``, or ``inf``) down to ``BOUND_NORM`` without inflating
models whose bounds are already smaller than ``BOUND_NORM`` or corrupting
forced positive lower bounds.
"""

import math
from typing import TYPE_CHECKING, List, Tuple

from ._copy import copy_model
from .exceptions import ThermOptValueError

if TYPE_CHECKING:
    from cobra.core import Model

#: The magnitude extreme default bounds exceeding 1000 are clamped to.
BOUND_NORM = 1000.0


def flip_reverse_only(model: "Model") -> List[str]:
    """Convert every reaction irreversible in reverse to forward, in place.

    Parameters
    ----------
    model : cobra.Model
        The model to reorient. Modified in place, so hand it a copy.

    Returns
    -------
    list of str
        The identifiers of the reactions that were flipped, in model order.

    Notes
    -----
    A reaction qualifies when its upper bound is at most zero and its lower
    bound is strictly below zero, which is the MATLAB's ``model.ub<=0``
    restricted to reactions that can actually carry flux. A reaction pinned
    shut at ``(0, 0)`` is left alone. Any non-zero linear objective
    coefficient on a flipped reaction is negated so the oriented model
    optimises the identical objective.

    """
    flipped = []
    obj_updates = {}
    for reaction in model.reactions:
        lower, upper = reaction.bounds
        if math.isnan(lower) or math.isnan(upper) or lower > upper:
            raise ThermOptValueError(
                f"Reaction {reaction.id!r} has invalid bounds ({lower}, {upper})."
            )
        if upper > 0.0 or lower >= 0.0:
            continue
        coeff = reaction.objective_coefficient
        if coeff:
            obj_updates[reaction] = -coeff
        # Adding -2x the current coefficients leaves -x of each behind.
        reaction.add_metabolites(
            {met: -2.0 * coef for met, coef in reaction.metabolites.items()},
            combine=True,
        )
        reaction.bounds = (-upper, -lower)
        flipped.append(reaction.id)

    for reaction, new_coeff in obj_updates.items():
        reaction.objective_coefficient = new_coeff

    return flipped


def normalise_bounds(model: "Model") -> None:
    """Clamp extreme bound magnitudes exceeding ``BOUND_NORM`` down to 1000.

    Parameters
    ----------
    model : cobra.Model
        The model to adjust. Modified in place.

    Notes
    -----
    Only reactions attaining the maximum negative lower bound magnitude (when
    that maximum exceeds ``BOUND_NORM``, or is ``-inf``) and reactions
    attaining the maximum positive upper bound (when that maximum exceeds
    ``BOUND_NORM``, or is ``+inf``) are clamped to ``BOUND_NORM``. Models whose
    bounds are already within ``[-BOUND_NORM, BOUND_NORM]`` and forced positive
    lower bounds (such as ATPM maintenance) are left untouched.

    """
    if not model.reactions:
        return

    finite_neg_lowers = [
        abs(rxn.lower_bound)
        for rxn in model.reactions
        if rxn.lower_bound < 0.0 and math.isfinite(rxn.lower_bound)
    ]
    finite_pos_uppers = [
        rxn.upper_bound
        for rxn in model.reactions
        if rxn.upper_bound > 0.0 and math.isfinite(rxn.upper_bound)
    ]
    max_lower = max(finite_neg_lowers, default=0.0)
    max_upper = max(finite_pos_uppers, default=0.0)

    for reaction in model.reactions:
        lower, upper = reaction.bounds
        new_lower, new_upper = lower, upper

        if lower < 0.0 and (
            math.isinf(lower)
            or (max_lower > BOUND_NORM and abs(lower) == max_lower)
        ):
            new_lower = -BOUND_NORM

        if upper > 0.0 and (
            math.isinf(upper)
            or (max_upper > BOUND_NORM and upper == max_upper)
        ):
            new_upper = max(new_lower, BOUND_NORM)

        if (new_lower, new_upper) != (lower, upper):
            reaction.bounds = (new_lower, new_upper)


def prepare(model: "Model") -> Tuple["Model", List[str]]:
    """Return the working copy every ThermOpt entry point starts from.

    Parameters
    ----------
    model : cobra.Model
        The model to prepare. It is left unchanged.

    Returns
    -------
    tuple of (cobra.Model, list of str)
        A copy in which the reactions irreversible in the reverse direction
        have been converted to forward irreversible reactions and extreme
        bounds exceeding ``BOUND_NORM`` clamped, plus the identifiers of the
        reactions that were converted.

    """
    working = copy_model(model)
    flipped = flip_reverse_only(working)
    normalise_bounds(working)
    return working, flipped


def is_reversible(reaction) -> bool:
    """Return whether a reaction may carry negative flux.

    Parameters
    ----------
    reaction : cobra.Reaction
        The reaction to inspect, already oriented by :func:`flip_reverse_only`.

    Returns
    -------
    bool
        Whether the lower bound is negative, which is the MATLAB's
        ``model.lb < 0``.

    """
    return reaction.lower_bound < 0.0
