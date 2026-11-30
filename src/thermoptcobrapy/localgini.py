"""LocalGini reaction importance and core-reaction extraction.

A Python port of ``Localgini/GiniReactionImportance.m`` from
``Protocol_ThermOptCOBRA`` (Kumar & Bhatt, 2025, *npj Systems Biology and
Applications*). Quantifies gene-expression variability across contexts using
Gini-coefficient percentile thresholds and maps expression onto metabolic
reactions for context-specific model reconstruction (including
:func:`~thermoptcobrapy.context.thermoptics`).
"""

import ast
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .exceptions import ThermOptValueError

if TYPE_CHECKING:
    from cobra.core import Model

METHODS = ("FASTCORE", "iMAT", "MBA", "GIMME", "INIT", "mCADRE")


def _matlab_prctile_1d(values: np.ndarray, percentiles: Union[float, np.ndarray]):
    """Match MATLAB's ``prctile`` (piecewise linear midpoint interpolation).

    Parameters
    ----------
    values : numpy.ndarray
        1D array of observations (NaNs are ignored).
    percentiles : float or numpy.ndarray
        Percentile(s) in ``[0, 100]``.

    Returns
    -------
    float or numpy.ndarray
        Interpolated percentile value(s), or ``np.nan`` if no finite values.

    """
    finite = np.sort(values[np.isfinite(values)])
    n = finite.size
    if n == 0:
        if np.ndim(percentiles) == 0:
            return float("nan")
        return np.full(np.shape(percentiles), np.nan, dtype=float)
    if n == 1:
        if np.ndim(percentiles) == 0:
            return float(finite[0])
        return np.full(np.shape(percentiles), float(finite[0]), dtype=float)

    ranks = 100.0 * (np.arange(1, n + 1, dtype=float) - 0.5) / float(n)
    clipped = np.clip(percentiles, 0.0, 100.0)
    out = np.interp(clipped, ranks, finite)
    if np.ndim(percentiles) == 0:
        return float(out)
    return out


def gini_threshold(data: np.ndarray) -> np.ndarray:
    """Compute the per-row LocalGini percentile threshold (``ginicoeff``).

    Parameters
    ----------
    data : numpy.ndarray
        2D expression array of shape ``(n_features, n_contexts)``.

    Returns
    -------
    numpy.ndarray
        1D threshold vector of length ``n_features``.

    """
    n_rows = data.shape[0]
    thresholds = np.full(n_rows, np.nan, dtype=float)
    for row_idx in range(n_rows):
        row = data[row_idx, :]
        finite = row[np.isfinite(row)]
        n = finite.size
        if n == 0:
            continue
        sorted_x = np.sort(finite)
        denom = float(np.sum(sorted_x)) * float(n)
        if denom == 0.0:
            gc_pct = 0.0
        else:
            weights = 2.0 * np.arange(1, n + 1, dtype=float) - float(n) - 1.0
            gc_pct = float(np.sum(weights * sorted_x) / denom) * 100.0
        gc_pct = float(np.clip(gc_pct, 0.0, 100.0))
        thresholds[row_idx] = _matlab_prctile_1d(finite, gc_pct)
    return thresholds


def _standardise_against_gini(
    matrix: np.ndarray, lt: float, ut: float
) -> np.ndarray:
    """Threshold rows with clamped LocalGini and scale by sample row std."""
    nonzero_finite = matrix[np.isfinite(matrix) & (matrix != 0.0)]
    if nonzero_finite.size == 0:
        lt_val, ut_val = 0.0, 0.0
    else:
        lt_val = float(_matlab_prctile_1d(nonzero_finite, lt))
        ut_val = float(_matlab_prctile_1d(nonzero_finite, ut))

    loc_gini = gini_threshold(matrix)
    loc_gini = np.where(
        np.isfinite(loc_gini), np.clip(loc_gini, lt_val, ut_val), np.nan
    )
    shifted = matrix - loc_gini[:, None]

    out = np.full_like(shifted, np.nan, dtype=float)
    for i in range(shifted.shape[0]):
        row = shifted[i, :]
        finite_mask = np.isfinite(row)
        n_fin = int(np.count_nonzero(finite_mask))
        if n_fin == 0:
            continue
        vals = row[finite_mask]
        ddof = 1 if n_fin > 1 else 0
        sigma = float(np.std(vals, ddof=ddof))
        if sigma > 0.0:
            out[i, finite_mask] = vals / sigma
        else:
            # Constant expression across contexts: preserve sign relative to
            # threshold without dividing by zero.
            out[i, finite_mask] = np.sign(vals)
    return out


def _ast_to_dnf(node: ast.AST) -> List[Tuple[str, ...]]:
    """Expand a cobrapy boolean GPR AST node into Disjunctive Normal Form."""
    if isinstance(node, ast.Expression):
        return _ast_to_dnf(node.body)
    if isinstance(node, ast.Name):
        return [(node.id,)]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [(node.value,)] if node.value else []
    if isinstance(node, ast.BoolOp):
        child_dnfs = [_ast_to_dnf(val) for val in node.values]
        child_dnfs = [d for d in child_dnfs if d]
        if not child_dnfs:
            return []
        if isinstance(node.op, ast.Or):
            seen = set()
            merged: List[Tuple[str, ...]] = []
            for group in child_dnfs:
                for clause in group:
                    key = tuple(sorted(set(clause)))
                    if key not in seen:
                        seen.add(key)
                        merged.append(key)
            return merged
        if isinstance(node.op, ast.And):
            product = child_dnfs[0]
            for nxt in child_dnfs[1:]:
                combined: List[Tuple[str, ...]] = []
                seen = set()
                for left in product:
                    for right in nxt:
                        key = tuple(sorted(set(left + right)))
                        if key not in seen:
                            seen.add(key)
                            combined.append(key)
                product = combined
            return product
    raise ThermOptValueError(f"Unsupported GPR AST node: {ast.dump(node)}")


def _parse_model_gprs(model: "Model") -> List[List[Tuple[str, ...]]]:
    """Parse every reaction's GPR into DNF complexes (matching ``GPRparser``)."""
    parsed: List[List[Tuple[str, ...]]] = []
    for reaction in model.reactions:
        rule = (reaction.gene_reaction_rule or "").strip()
        if not rule:
            parsed.append([])
            continue
        gpr_obj = getattr(reaction, "gpr", None)
        body = getattr(gpr_obj, "body", None)
        if body is not None:
            parsed.append(_ast_to_dnf(body))
        else:
            # Normalise AND/OR casing for ast.parse fallback.
            norm_rule = (
                rule.replace(" AND ", " and ")
                .replace(" OR ", " or ")
                .replace("(", " ( ")
                .replace(")", " ) ")
            )
            tokens = [
                tok if tok in {"and", "or", "(", ")"} else f"__g__{i}"
                for i, tok in enumerate(norm_rule.split())
            ]
            raw_tokens = norm_rule.split()
            id_map = {
                f"__g__{i}": raw_tokens[i]
                for i in range(len(raw_tokens))
                if raw_tokens[i] not in {"and", "or", "(", ")"}
            }
            tree = ast.parse(" ".join(tokens), mode="eval")
            dnf = _ast_to_dnf(tree)
            parsed.append([tuple(id_map[g] for g in clause) for clause in dnf])
    return parsed


def _select_gene_from_gpr(
    parsed_gpr: Sequence[Sequence[Tuple[str, ...]]],
    gene_map: Dict[str, int],
    gene_col: np.ndarray,
) -> np.ndarray:
    """Map a single context's gene expression to reactions (AND=min, OR=max)."""
    rxn_col = np.full(len(parsed_gpr), np.nan, dtype=float)
    for r_idx, clauses in enumerate(parsed_gpr):
        clause_vals = []
        for clause in clauses:
            indices = [gene_map[g] for g in clause if g in gene_map]
            if not indices:
                continue
            vals = gene_col[indices]
            finite = vals[np.isfinite(vals)]
            if finite.size:
                clause_vals.append(float(np.min(finite)))
        if clause_vals:
            rxn_col[r_idx] = float(np.max(clause_vals))
    return rxn_col


def _gene_to_enzyme_matrix(
    parsed_gpr: Sequence[Sequence[Tuple[str, ...]]],
    gene_map: Dict[str, int],
    model_exp: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, int], List[List[str]]]:
    """Map gene expression to unique enzyme complexes across all contexts."""
    enzyme_index: Dict[str, int] = {}
    enzyme_rows: List[np.ndarray] = []
    rxn_enzymes: List[List[str]] = []

    for clauses in parsed_gpr:
        names_for_rxn: List[str] = []
        for clause in clauses:
            if not clause:
                continue
            if len(clause) == 1:
                enz_name = clause[0]
                names_for_rxn.append(enz_name)
                if enz_name not in enzyme_index and enz_name in gene_map:
                    enzyme_index[enz_name] = len(enzyme_rows)
                    enzyme_rows.append(model_exp[gene_map[enz_name], :].copy())
            else:
                enz_name = " and ".join(sorted(clause))
                names_for_rxn.append(enz_name)
                if enz_name not in enzyme_index and all(g in gene_map for g in clause):
                    indices = [gene_map[g] for g in clause]
                    enzyme_index[enz_name] = len(enzyme_rows)
                    enzyme_rows.append(np.min(model_exp[indices, :], axis=0))
        rxn_enzymes.append(names_for_rxn)

    if not enzyme_rows:
        return (
            np.zeros((0, model_exp.shape[1]), dtype=float),
            enzyme_index,
            rxn_enzymes,
        )
    return np.vstack(enzyme_rows), enzyme_index, rxn_enzymes


def _enzyme_to_rxn_matrix(
    enz_exp: np.ndarray,
    enzyme_index: Dict[str, int],
    rxn_enzymes: Sequence[Sequence[str]],
    n_contexts: int,
) -> np.ndarray:
    """Map thresholded enzyme scores back to reactions via OR = max."""
    rxn_exp = np.full((len(rxn_enzymes), n_contexts), np.nan, dtype=float)
    for r_idx, names in enumerate(rxn_enzymes):
        present = [enzyme_index[name] for name in names if name in enzyme_index]
        if present:
            rxn_exp[r_idx, :] = np.nanmax(enz_exp[present, :], axis=0)
    return rxn_exp


def _unpack_expression(
    gene_expression,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Normalise DataFrame or dict/object expression input into arrays."""
    if isinstance(gene_expression, pd.DataFrame):
        values = gene_expression.to_numpy(dtype=float, copy=True)
        genes = [str(g) for g in gene_expression.index]
        contexts = [str(c) for c in gene_expression.columns]
    elif isinstance(gene_expression, dict):
        raw_val = gene_expression.get("value", gene_expression.get("values"))
        raw_genes = gene_expression.get("genes")
        raw_ctx = gene_expression.get(
            "context", gene_expression.get("contexts")
        )
        if raw_val is None or raw_genes is None:
            raise ThermOptValueError(
                "gene_expression dict must contain 'value' (or 'values') and 'genes'."
            )
        values = np.asarray(raw_val, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        genes = [str(g) for g in raw_genes]
        contexts = (
            [str(c) for c in raw_ctx]
            if raw_ctx is not None
            else [f"context_{i}" for i in range(values.shape[1])]
        )
    else:
        try:
            raw_val = getattr(gene_expression, "value", None)
            if raw_val is None:
                raw_val = getattr(gene_expression, "values")
            raw_genes = getattr(gene_expression, "genes")
            raw_ctx = getattr(
                gene_expression,
                "context",
                getattr(gene_expression, "contexts", None),
            )
            values = np.asarray(raw_val, dtype=float)
            if values.ndim == 1:
                values = values[:, None]
            genes = [str(g) for g in raw_genes]
            contexts = (
                [str(c) for c in raw_ctx]
                if raw_ctx is not None
                else [f"context_{i}" for i in range(values.shape[1])]
            )
        except AttributeError as err:
            raise ThermOptValueError(
                "gene_expression must be a pandas.DataFrame or an object/dict "
                "with 'value', 'genes', and optional 'context'."
            ) from err

    if values.ndim != 2:
        raise ThermOptValueError(
            f"Expression matrix must be 2D (n_genes x n_contexts), "
            f"got shape {values.shape}."
        )
    if values.shape[0] != len(genes):
        raise ThermOptValueError(
            f"Expression matrix has {values.shape[0]} rows for {len(genes)} gene IDs."
        )
    if values.shape[1] != len(contexts):
        raise ThermOptValueError(
            f"Expression matrix has {values.shape[1]} columns for "
            f"{len(contexts)} contexts."
        )
    return values, genes, contexts


def gini_reaction_importance(
    gene_expression,
    model: "Model",
    method: str = "FASTCORE",
    ut: float = 100.0,
    lt: float = 0.0,
    ths: int = 1,
    core_rxns: Optional[Iterable[Union[str, int]]] = None,
) -> pd.DataFrame:
    """Compute LocalGini reaction importance scores across contexts.

    A direct port of ``Localgini/GiniReactionImportance.m`` from
    ``Protocol_ThermOptCOBRA``.

    Parameters
    ----------
    gene_expression : pandas.DataFrame or mapping
        Either a ``DataFrame`` with gene IDs as index and sample/context names
        as columns, or a mapping/object with ``value`` (``n_genes x n_samples``),
        ``genes``, and optional ``context``.
    model : cobra.Model
        The reference metabolic model.
    method : {"FASTCORE", "iMAT", "MBA", "GIMME", "INIT", "mCADRE"}, optional
        Target model extraction scoring scheme (default ``"FASTCORE"``, whose
        binary ``1``/``0`` core mask feeds directly into :func:`thermoptics`).
    ut : float, optional
        Upper percentile clamp in ``[0, 100]`` for LocalGini thresholds
        (default 100.0).
    lt : float, optional
        Lower percentile clamp in ``[0, 100]`` for LocalGini thresholds
        (default 0.0).
    ths : {1, 2, 3}, optional
        Level at which LocalGini thresholding is applied:
        ``1`` = gene level then GPR mapping (default),
        ``2`` = enzyme-complex level then reaction mapping,
        ``3`` = GPR mapping first then reaction-level thresholding.
    core_rxns : iterable of str or int, optional
        Reaction IDs (or 0-based reaction indices) manually promoted to
        maximum importance across all contexts (default None).

    Returns
    -------
    pandas.DataFrame
        Reaction importance table of shape ``(len(model.reactions), n_contexts)``,
        indexed by reaction ID and keyed by context name.

    """
    canonical_methods = {m.upper(): m for m in METHODS}
    method_key = canonical_methods.get(str(method).upper())
    if method_key is None:
        raise ThermOptValueError(
            f"method must be one of {METHODS}, got {method!r}."
        )
    if ths not in (1, 2, 3):
        raise ThermOptValueError(f"ths must be one of (1, 2, 3), got {ths!r}.")
    ut_f, lt_f = float(ut), float(lt)
    if not (0.0 <= lt_f <= 100.0 and 0.0 <= ut_f <= 100.0 and lt_f <= ut_f):
        raise ThermOptValueError(
            f"lt and ut must satisfy 0 <= lt <= ut <= 100, got lt={lt!r}, ut={ut!r}."
        )

    values, genes, contexts = _unpack_expression(gene_expression)
    n_rxns = len(model.reactions)
    n_contexts = len(contexts)
    rxn_ids = [rxn.id for rxn in model.reactions]
    rxn_pos = {rxn_id: idx for idx, rxn_id in enumerate(rxn_ids)}

    core_indices: List[int] = []
    if core_rxns is not None:
        for item in core_rxns:
            if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                idx = int(item)
                if idx < 0 or idx >= n_rxns:
                    raise IndexError(
                        f"core_rxns index {idx} out of range [0, {n_rxns})."
                    )
                core_indices.append(idx)
            elif str(item) in rxn_pos:
                core_indices.append(rxn_pos[str(item)])
            else:
                raise KeyError(f"core_rxns reaction {item!r} is not in the model.")

    model_gene_set = {g.id for g in model.genes}
    keep_rows = [idx for idx, g in enumerate(genes) if g in model_gene_set]
    model_exp_value = values[keep_rows, :] if keep_rows else np.zeros((0, n_contexts))
    model_exp_genes = [genes[idx] for idx in keep_rows]
    # Keep first occurrence if duplicate gene rows exist, matching MATLAB ismember.
    gene_map: Dict[str, int] = {}
    for idx, g in enumerate(model_exp_genes):
        if g not in gene_map:
            gene_map[g] = idx

    parsed_gpr = _parse_model_gprs(model)

    if ths == 1:
        gene_scores = (
            _standardise_against_gini(model_exp_value, lt_f, ut_f)
            if model_exp_value.shape[0]
            else model_exp_value
        )
        rxn_exp = np.column_stack(
            [
                _select_gene_from_gpr(parsed_gpr, gene_map, gene_scores[:, c])
                for c in range(n_contexts)
            ]
        ) if n_contexts else np.zeros((n_rxns, 0))
    elif ths == 2:
        enz_raw, enz_idx, rxn_enzymes = _gene_to_enzyme_matrix(
            parsed_gpr, gene_map, model_exp_value
        )
        enz_scores = (
            _standardise_against_gini(enz_raw, lt_f, ut_f)
            if enz_raw.shape[0]
            else enz_raw
        )
        rxn_exp = _enzyme_to_rxn_matrix(
            enz_scores, enz_idx, rxn_enzymes, n_contexts
        )
    else:
        raw_rxn_exp = np.column_stack(
            [
                _select_gene_from_gpr(parsed_gpr, gene_map, model_exp_value[:, c])
                for c in range(n_contexts)
            ]
        ) if n_contexts else np.zeros((n_rxns, 0))
        rxn_exp = (
            _standardise_against_gini(raw_rxn_exp, lt_f, ut_f)
            if n_rxns and n_contexts
            else raw_rxn_exp
        )

    no_gpr = np.array([len(rxn.genes) == 0 for rxn in model.reactions], dtype=bool)
    unmeasured = ~np.isfinite(rxn_exp)

    if method_key == "FASTCORE":
        rxn_imp = np.zeros_like(rxn_exp, dtype=float)
        rxn_imp[rxn_exp >= 0.0] = 1.0
        rxn_imp[no_gpr, :] = 0.0
        if core_indices:
            rxn_imp[core_indices, :] = 1.0

    elif method_key == "iMAT":
        rxn_imp = np.full_like(rxn_exp, 5.0, dtype=float)
        rxn_imp[rxn_exp >= 0.0] = 10.0
        rxn_imp[rxn_exp < 0.0] = 0.0
        rxn_imp[no_gpr, :] = 5.0
        if core_indices:
            rxn_imp[core_indices, :] = 10.0

    elif method_key == "MBA":
        rxn_imp = np.zeros_like(rxn_exp, dtype=float)
        non_neg = rxn_exp[np.isfinite(rxn_exp) & (rxn_exp >= 0.0)]
        thr = float(_matlab_prctile_1d(non_neg, 50.0)) if non_neg.size else 0.0
        rxn_imp[(rxn_exp >= 0.0) & (rxn_exp < thr)] = 1.0
        rxn_imp[rxn_exp >= thr] = 2.0
        rxn_imp[no_gpr, :] = 0.0
        if core_indices:
            rxn_imp[core_indices, :] = 2.0

    elif method_key == "GIMME":
        eps = 0.001
        rxn_imp = np.where(unmeasured, -eps, rxn_exp)
        rxn_imp = np.maximum(rxn_imp, -10.0)
        rxn_imp[no_gpr, :] = -eps
        if core_indices and rxn_imp.size:
            rxn_imp[core_indices, :] = float(np.max(rxn_imp))

    elif method_key == "INIT":
        rxn_imp = np.where(unmeasured, 0.0, rxn_exp)
        rxn_imp = np.maximum(rxn_imp, -10.0)
        rxn_imp[no_gpr, :] = 0.0
        if core_indices and rxn_imp.size:
            rxn_imp[core_indices, :] = float(np.max(rxn_imp))

    else:  # mCADRE
        eps = 0.001
        rxn_imp = np.where(unmeasured, 1.0 - eps, rxn_exp)
        rxn_imp = np.maximum(rxn_imp, -10.0)
        rxn_imp[rxn_exp >= 0.0] = 1.0
        rxn_imp[no_gpr, :] = 1.0 - eps
        neg_mask = rxn_imp < 0.0
        if np.any(neg_mask):
            neg_vals = rxn_imp[neg_mask]
            mnl = float(np.min(neg_vals))
            mxl = float(np.max(neg_vals))
            if mxl > mnl:
                rxn_imp[neg_mask] = ((neg_vals - mnl) / (mxl - mnl)) * (1.0 - eps)
            else:
                rxn_imp[neg_mask] = 0.0
        if core_indices:
            rxn_imp[core_indices, :] = 1.0

    return pd.DataFrame(rxn_imp, index=rxn_ids, columns=contexts)


def localgini_core_reactions(
    gene_expression,
    model: "Model",
    context: Optional[str] = None,
    ut: float = 100.0,
    lt: float = 0.0,
    ths: int = 1,
    core_rxns: Optional[Iterable[Union[str, int]]] = None,
) -> Union[List[str], Dict[str, List[str]]]:
    """Extract LocalGini core reaction IDs ready for :func:`thermoptics`.

    Parameters
    ----------
    gene_expression : pandas.DataFrame or mapping
        Gene expression table across contexts.
    model : cobra.Model
        The reference metabolic model.
    context : str, optional
        Name of a single context column to return core reactions for. When
        ``None`` (default), returns a ``list`` if there is only one context,
        or a ``dict`` mapping every context name to its core reaction list.
    ut, lt, ths, core_rxns
        Passed through to :func:`gini_reaction_importance` with
        ``method="FASTCORE"``.

    Returns
    -------
    list of str or dict of {str: list of str}
        Core reaction identifiers in model order.

    """
    scores = gini_reaction_importance(
        gene_expression,
        model,
        method="FASTCORE",
        ut=ut,
        lt=lt,
        ths=ths,
        core_rxns=core_rxns,
    )
    if context is not None:
        if context not in scores.columns:
            raise KeyError(
                f"Context {context!r} not in contexts {list(scores.columns)}."
            )
        col = scores[context]
        return [str(rxn_id) for rxn_id, val in col.items() if val >= 0.5]

    if len(scores.columns) == 1:
        col = scores.iloc[:, 0]
        return [str(rxn_id) for rxn_id, val in col.items() if val >= 0.5]

    return {
        str(ctx): [str(rxn_id) for rxn_id, val in scores[ctx].items() if val >= 0.5]
        for ctx in scores.columns
    }
