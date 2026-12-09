# Changelog

Prior release tag (`v1.0.0`) is preserved unchanged as a reproducibility reference.

## v1.3.1 (2026-12-09)
- **Corrected unresolved grid-bound reporting for `2022-010C` (`paper/main.tex` §4.3, `verify_all_claims.py`):** Replaced `[0.1314, \infty)` with the exact interpretation of the stored `null` upper endpoint in `evidence/per_object_calibration.json`: `2022-010C`'s lower endpoint is `0.1314 m²/kg`, while its upper endpoint lies beyond the tested finite grid maximum of `0.5 m²/kg` (shortest sampled decay time `0.357 d` vs. `0.326 d` lower date-tolerance target) and was not determined within the grid. Replaced `float("inf")` substitution in `verify_all_claims.py` with explicit grid-max truncation semantics verifying invariance of all five overlapping (`AC, AD, AL, BD, DL`) and five non-overlapping (`AB, BC, BL, CD, CL`) pair classifications. Frozen numerical evidence is unchanged.

## v1.3.0 (2026-12-09)
- **Inverse-problem framing & literature attribution (`paper/main.tex` Abstract, §1, §3):** Framed the Abstract and Introduction directly around what public catalogue decay dates can constrain and how object classification, initial-state conventions, and model assumptions affect inferred parameters; explicitly situated reciprocal density–drag scaling (Bellman & Åström 1970) and shared-state PRESS leverage (Allen 1974) in the established literature while clarifying the study-specific contribution (COSPAR `2022-010` census, controlled $J_2$ invariant experiments, and conditional per-object SGP4 fits).
- **Exact pairwise interval wording (`paper/main.tex` Abstract, §4.3, §6; `verify_all_claims.py`):** Replaced *"disjoint ±0.5 d tolerance bands"* with the exact stored result from `evidence/per_object_calibration.json`: among the ten pairs formed by the five converged payload intervals, five pairs are non-overlapping while five other pairs overlap, ruling out any single common scalar parameter across all five payloads under the declared assumptions and ±0.5 d date tolerance. Added automated check of both overlapping and non-overlapping pair counts to `verify_all_claims.py`.
- **Tightened independent density-constraint discussion (`paper/main.tex` §5):** Clarified that accelerometry measures non-gravitational acceleration (requiring independently constrained aerodynamics and flight history or independent neutral-density information to infer density), and noted the aerodynamic and energy-accommodation assumptions of any co-orbiting calibration sphere; retained the `0.23%` stationary-density-control qualification.
- **README & metadata sync:** Updated `README.md` from stale `v1.0.0` to `v1.3.0`, linked `paper/Paper2_Supplementary_Material.pdf`, recompiled both PDFs, bumped `CITATION.cff`, and refreshed `MANIFEST.sha256`. Frozen numerical evidence and test logic are unchanged.

## v1.2.0 (2026-12-01)
- Reformatted manuscript to compact two-column journal layout (`paper/Paper2_Structural_Non_Identifiability_and_Catalogue_Bounds.pdf`) and moved extended numerical checks and outcome-selected CV tables into companion `paper/Paper2_Supplementary_Material.pdf`.

## v1.0.0 (2026-11-25)
- Initial standalone reproducibility release for Paper II.
