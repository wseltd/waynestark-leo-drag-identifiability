# waynestark-leo-drag-identifiability

Standalone open-source reproducibility repository for **Paper II**:

> **Structural Non-Identifiability and Public Catalogue Calibration Bounds in Post-Deployment Low-Earth-Orbit Drag Reconstruction**  
> Onur A. W. Aydogan — Waynestark Enterprises Limited  
> Release: `v1.3.2` (prior tag `v1.0.0` preserved; see `CHANGELOG.md` and `CITATION.cff`)

## Scope
This repository archives **Paper II**, a **methodological case study on the limits and pitfalls of reconstructing drag from public catalogue data**, illustrated on the February 2022 Starlink Group 4-7 deployment (COSPAR `2022-010`):
- Compiled compact two-column manuscript PDF and LaTeX source ([`paper/Paper2_Structural_Non_Identifiability_and_Catalogue_Bounds.pdf`](paper/Paper2_Structural_Non_Identifiability_and_Catalogue_Bounds.pdf), `paper/main.tex`).
- Companion Supplementary Material PDF and LaTeX source ([`paper/Paper2_Supplementary_Material.pdf`](paper/Paper2_Supplementary_Material.pdf), `paper/supplement.tex`), archiving cached-versus-uncached density-grid checks, 20-period drag-free $J_2$ control residuals, 652-case ensemble corner cases, and outcome-selected cross-validation sensitivities.
- Shared Apache-2.0 propagation, calibration, and identifiability library (`src/thermosphere_consequence/`, byte-identical kernel provenance pinned in `KERNEL_PROVENANCE.json` against baseline `08c8b86` and commit `882e68f0eb8d`).
- Deterministic diagnostic & calibration scripts (`scripts/`).
- Frozen derived scientific evidence (`evidence/`), preserving archived numerical records and SHA-256 hashes untouched, together with the hash-bound bibliography verification receipt (`evidence/BIBLIOGRAPHY_VERIFICATION.json`, covering all 13/13 references: 11 Crossref/arXiv records and 2 substantiated official data portals).
- Independent offline + live verification suite (`verify_all_claims.py`, `tests/test_standalone_paper2.py`) and clean-install receipt (`CLEAN_INSTALL_RECEIPT.json`).

## Applying This Diagnostic Workflow to Another Deployment

This repository delivers a reproducible diagnostic procedure and reusable propagation/inversion library modules rather than a turnkey CLI or HTTP API accepting arbitrary deployments out of the box. Researchers auditing another post-deployment decay event can follow the four-step procedure demonstrated here:

1. **Establish object classes and catalogue completeness:** Retrieve the full international-designator census, separate payloads (`PAY`) from rocket-body or upper-stage debris (`DEB`/`R/B`) using authenticated catalogue typing before pooling, count untracked objects and post-event survivors, and quantify calendar-date rounding ($\pm 0.5\,\mathrm{d}$) alongside launch-to-deployment clock alignment.
2. **Specify each object's initial state and invariant conventions:** Initialise each object from its own earliest tracked state rather than one shared nominal insertion state, check early-element semi-major-axis consistency (`element-0` versus `element-1`), and verify conserved drag-free $J_2$ mechanical energy ($E$), polar angular momentum ($h_z$), and mean perigee ($\bar{h}_p$) whenever varying orbital phase or argument of perigee.
3. **Identify which parameter combinations observations can constrain:** Report the structurally identifiable dimensional product $\Pi = k\,C_D A/m$ ($\mathrm{m^2\,kg^{-1}}$) rather than an unqualified $C_D$ or density multiplier $k$, verify reciprocal scaling invariance $(ck, \gamma/c)$ directly in the propagator, and test whether per-object tolerance bands admit any common scalar parameter.
4. **Compare predictive performance against a simple baseline:** Evaluate out-of-sample leave-one-out skill relative to the training-mean predictor ($S_{\mathrm{skill}} = 1 - \mathrm{SSE}_{\mathrm{LOO}} / \mathrm{SSE}_{\mathrm{baseline}}$), treating $\mathrm{RMSE}_{\mathrm{LOO}}/\mathrm{RMSE}_{\mathrm{in}} = N/(N-1)$ as a constant-predictor leverage identity rather than model validation.

### Required Inputs and Script Scope
- **Required inputs for a new deployment:** Full SATCAT census with `OBJECT_TYPE` and decay dates; per-object initial GP/TLE histories (or state vectors) with explicit UTC epochs; and time-aligned geomagnetic/solar driver histories (such as GFZ $K_p/ap$ and CelesTrak $F_{10.7}/F_{10.7a}$).
- **Reusable library building blocks (`src/thermosphere_consequence/`):** Cowell $J_2$ + co-rotating atmosphere propagation (`propagation.propagator`), NRLMSISE-00 driver interface (`providers.nrlmsise00`), decay-curve inversion (`scenarios.ballistic_inversion`), per-object calibration and leave-one-out skill utilities (`scenarios.per_object_calibration`), and shared-state audit routines (`validation.calibration_audit`).
- **Deployment-specific scripts (`scripts/`):** `scripts/fetch_catalogue.py`, `scripts/fetch_drivers.py`, `scripts/run_calibration_audit.py`, `scripts/run_per_object_calibration.py`, `scripts/run_uncertainty_analysis.py`, and `scripts/run_referee_revision_diagnostics.py` are configured specifically for the February 2022 COSPAR `2022-010` deployment (`config/events/starlink_group_4_7_2022.yaml`, `src/thermosphere_consequence/events/starlink_g4_7.py`) and serve as worked templates to adapt for other events.

## Quick Start (Offline Clean Install & Verification)
```bash
python3 -m venv .venv && . .venv/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pip install -r requirements.portable.txt
pip install --no-deps -e .
python verify_all_claims.py
pytest -q
```

## External Data & Account-Restricted Records (Not Redistributed)
- **Public upstream inputs:** GFZ Potsdam Kp/ap (CC BY 4.0) and CelesTrak daily F10.7 / SATCAT (`scripts/fetch_drivers.py`, `scripts/fetch_catalogue.py`), pinned in `evidence/DATA_MANIFEST_PAPER2.json`.
- **Account-restricted Space-Track records:** Authenticated `PAY`/`DEB` typing and per-object SGP4 initial states (`evidence/per_object_calibration.json`) rely on Space-Track (`https://www.space-track.org/`, designator `2022-010`). In compliance with the Space-Track user agreement, **zero raw TLEs or verbatim Space-Track records are redistributed**; researchers with a free Space-Track research account can regenerate `evidence/per_object_calibration.json` via `python scripts/run_per_object_calibration.py`.

## Scientific Limitations
- Per-object fits (`0.046325`–`0.211038 m²/kg` across five converged payloads, with `2022-010Q` failing its 61-point `[0.004, 0.5] m²/kg` grid) are model-conditional counterexamples under NRLMSISE-00 / SGP4-at-epoch, never independent measurements of spacecraft drag or attitude. Among the ten pairs formed by the five fitted payload $\pm 0.5\,\mathrm{d}$ intervals, five pairs are non-overlapping while five other pairs overlap, ruling out any single common scalar parameter across all five payloads under the declared assumptions and date tolerance.
- Full-population leave-one-out cross-validation retaining `2022-010Q` yields negative predictive skill (`-0.8833` on all 6 payloads; `-0.3912` on all 10 storm-window objects).
- In axisymmetric drag-free $J_2$ dynamics, specific mechanical energy $E$ and polar angular momentum $h_z$ are exact conserved integrals, whereas mean perigee altitude $\bar{h}_p$ is an orbit-shape diagnostic. In the same-orbit $J_2$ experiment, the residual `0.23%` four-state spread has not been separated from terminal crossing geometry by a stationary-density negative control.
- Accelerometry measures non-gravitational acceleration rather than neutral density directly; separating density from aerodynamics still requires independently constrained spacecraft aerodynamics and flight/attitude history, or independent neutral-density information (and any calibration-sphere reference remains conditional on modelled spherical drag and surface energy-accommodation assumptions).

## Licence
Original code and documentation are released under the Apache License 2.0 (`LICENSE`, `NOTICE`).
