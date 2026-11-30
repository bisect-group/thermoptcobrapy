"""Copying a cobrapy model safely even when its solver serialiser fails.

``cobra.Model.copy`` deep-copies the attached optlang solver, which for some
solvers writes an LP file and parses it back. Identifiers that collide with LP
format keywords (such as ``St`` in CarveMe models) fail that round trip even
though the metabolic network itself is valid. Falling back to cobrapy's
dictionary round trip preserves reactions, metabolites, genes, GPRs, groups,
bounds, objective, and annotations without going through LP text format.
"""

from logging import getLogger
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cobra.core import Model

logger = getLogger(__name__)


def copy_model(model: "Model") -> "Model":
    """Return an independent copy of ``model`` using the same solver interface.

    Parameters
    ----------
    model : cobra.Model
        The model to copy.

    Returns
    -------
    cobra.Model
        A copy of ``model``.

    """
    try:
        return model.copy()
    except Exception as error:  # noqa: BLE001
        from cobra.io.dict import model_from_dict, model_to_dict

        logger.warning(
            "%s could not copy its solver (%s: %s); rebuilding the copy via "
            "dictionary serialisation instead.",
            type(model.solver).__module__,
            type(error).__name__,
            error,
        )
        copied = model_from_dict(model_to_dict(model))
        try:
            copied.solver = model.solver.interface
        except Exception:  # noqa: BLE001
            copied.solver = model.problem
        try:
            copied.tolerance = model.tolerance
        except Exception:  # noqa: BLE001
            pass
        return copied
