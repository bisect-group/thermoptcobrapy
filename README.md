# thermoptcobrapy

**ThermOpt for cobrapy.**

A complete Python replica of the
[Protocol_ThermOptCOBRA](https://github.com/bisect-group/Protocol_ThermOptCOBRA)
MATLAB suite, built on [cobrapy](https://github.com/opencobra/cobrapy).

Flux balance analysis constrains a network with the mass balance alone, and
the mass balance does not account for *thermodynamically infeasible cycles*
(TICs). Analogous to perpetual motion machines, these cycles violate the
second law of thermodynamics by cycling metabolites indefinitely without any
real change.

`thermoptcobrapy` implements every module of the protocol:

| Routine | MATLAB Counterpart | What it does |
|---|---|---|
| `thermopt_cc` | `ThermOptCC.m` | Detects stoichiometrically and thermodynamically blocked reactions (and, with `get_direction=True`, the feasible direction of every reaction) |
| `thermopt_enum_milp` | `ThermOptEnumMILP.m` | Enumerates all TICs of a model and the relative flux coefficients of the reactions involved |
| `thermopt_flux` | `ThermOptFlux.m` | Detects and removes active TIC loops from single flux distributions or flux sample tables |
| `thermoptics` | `ThermOptiCS.m` | Constructs thermodynamically consistent context-specific models (CSMs) |
| `gini_reaction_importance` / `localgini_core_reactions` | `GiniReactionImportance.m` (`Localgini`) | Computes LocalGini reaction importance and core reaction sets from multi-context gene expression (`FASTCORE`, `iMAT`, `MBA`, `GIMME`, `INIT`, `mCADRE`) |
| `loopless_flux_sampler` / `loopless_fva` | `looplessFluxSampler.m` / `generalFVA.m` | Samples the non-convex loopless flux space with `ADSB`, `ll_ACHRB`, or `HR` using `TOF`, `LP`, or `NINT` loop checking and Brooks-Gelman PSRF diagnostics |

References:

1. Pavan Kumar S. and Nirav Pravinbhai Bhatt (2025). ThermOptCobra:
   Thermodynamically optimal construction and analysis of metabolic networks for
   reliable phenotype predictions. *iScience* **28**(8), 113005.
   <https://doi.org/10.1016/j.isci.2025.113005>
2. Pavan Kumar S. and Nirav Pravinbhai Bhatt (2026). Protocol for
   thermodynamically optimal construction and analysis of metabolic networks
   using ThermOptCOBRA. *STAR Protocols*.
3. Pavan Kumar S. and Nirav Pravinbhai Bhatt (2025). Modelling reliable
   metabolic phenotypes by analysing the context-specific transcriptomics data.
   *npj Systems Biology and Applications* **11**(1), 23.
4. Pedro A. Saa,S. Zapararte, C. C. Drovandi, and L. K. Nielsen (2024).
   LooplessFluxSampler: An efficient algorithm for sampling the loopless flux
   solution space of metabolic models. *BMC Bioinformatics* **25**, 12.

## Installation

Every internal flux-consistency check runs through `cobra.flux_analysis.spectra_cc`
in [cobrapy](https://github.com/opencobra/cobrapy) (available on the `devel`
branch until the next PyPI release):

```bash
pip install "git+https://github.com/opencobra/cobrapy.git@devel"
```

Then install `thermoptcobrapy`:

```bash
git clone https://github.com/bisect-group/thermoptcobrapy.git
cd thermoptcobrapy
pip install -e .
```

The mixed-integer routines require Gurobi or CPLEX:

```bash
pip install -e ".[gurobi]"
```

GLPK is rejected rather than trusted when it returns solutions violating binary
integrality or indicator constraints.

## Choosing `tol`

`tol` is the flux a reaction must reach to count as carrying flux. Under Big-M
encoding, an indicator binary sitting `integrality` away from zero buys
`ub_i * integrality` of slack; when `tol` is finer than Big-M can resolve and
Gurobi is active, `thermoptcobrapy` automatically switches to native indicator
constraints. On Big-M solves, the feasibility tolerance is held at or above
`1e-6` so Gurobi does not misreport optima on ill-conditioned Big-M rows, and
your model's own solver tolerances are always restored afterwards.
