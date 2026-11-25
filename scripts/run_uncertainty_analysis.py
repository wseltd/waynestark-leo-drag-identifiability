"""Propagate every stated input uncertainty through to the four headline numbers.

The committed report quotes four bare point estimates: a storm cost of 0.4656 d,
6.0372% of orbital life, a fitted inverse ballistic coefficient of
0.0262 m^2/kg, and a peak density enhancement of 17.1%. Each is one point in a
box of inputs nobody measured. This script sweeps that box and replaces every
point with a minimum, a nominal value, a maximum, a median and the input
configuration that produced each extreme.

Three sampling strategies, chosen by what the parameter is:

  * **Sobol' variance decomposition** over the seven continuous inputs, using
    ``uq.sensitivity``. It answers which input the answer moves along, and the
    bootstrap half-widths it reports say whether the design was large enough to
    rank them.
  * **Full corner enumeration** over the six inputs with the widest ranges. A
    one-at-a-time sweep cannot find a combined extreme, and the reported
    minimum and maximum have to be the extremes of the box rather than of its
    axes.
  * **Explicit case enumeration** for everything categorical: the reentry
    threshold, the integrator settings, the decay-date convention, the neutral
    wind, the thrust cases and the atmosphere branch. There is no distribution
    over "80 km or 100 km or 120 km" and pretending there is would be the same
    error the whole report exists to avoid.

Reads only from the immutable raw store; touches no network.

Nothing here is a probability statement. See ``uq.propagation`` and the caveat
it prints on every artefact.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from thermosphere_consequence.drivers import space_weather as sw
from thermosphere_consequence.drivers.raw_store import RawStore
from thermosphere_consequence.propagation import propagator as PROP
from thermosphere_consequence.provenance import execution_environment as _EXEC_ENV
from thermosphere_consequence.providers.nrlmsise00 import Nrlmsise00Provider
from thermosphere_consequence.uq import propagation as UP
from thermosphere_consequence.uq import sensitivity as SENS

REPO = pathlib.Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "evidence"
STORE = RawStore(REPO / "data" / "raw")

#: Seed for every random design drawn here. Fixed so two runs of this script
#: produce the same sample and therefore the same reported extremes; the value
#: is the Group 4-7 deployment date, arbitrary but traceable.
DESIGN_SEED = 20220203

#: Base sample size for the Sobol' design over the decay quantities.
#: 16 * (2*7 + 2) = 256 configurations, each of which costs a twelve-propagation
#: forward grid plus two propagations at the parameter it fits. The bootstrap
#: half-widths reported beside every index say whether that was enough to rank a
#: given parameter; where it was not, the report says so rather than presenting
#: a noisy ordering as a finding. This is a SMALL design and it is small for a
#: stated reason: a single configuration is fourteen multi-day orbit
#: propagations, and n_model_evaluations() prices the alternative honestly.
DECAY_SOBOL_N_BASE = 16

#: The peak-enhancement model is a density-field evaluation rather than a
#: trajectory, so its decomposition runs at a design size where the indices
#: actually converge.
ENHANCEMENT_SOBOL_N_BASE = 1024
ENHANCEMENT_MORRIS_TRAJECTORIES = 64

#: Zonal winds enumerated for the wind branch, m/s positive eastward. Mirrors
#: ``providers.wind.WIND_SENSITIVITY_CASES_M_S``; the zero case is the nominal
#: run and is not repeated here.
WIND_CASES_M_S = (-500.0, -250.0, 250.0, 500.0)

#: The reported name of the peak-enhancement quantity. Named once because the
#: report looks it up by name to contrast the model branches; a positional index
#: into the range list would start describing a different quantity the day one
#: is inserted.
PEAK_ENHANCEMENT_QUANTITY = "peak storm-time density enhancement at the staging altitude"

_WORKER: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Worker plumbing
# ---------------------------------------------------------------------------


def load_drivers() -> tuple[sw.KpApSeries, sw.F107Series]:
    """Parse the space-weather drivers out of the immutable raw store."""
    kp = sw.parse_gfz_kp_ap(
        STORE.read("gfz", "kp_2022_extended", ".json"),
        STORE.read("gfz", "kp_2022_extended_ap", ".json"),
    )
    f107 = sw.parse_celestrak_f107(STORE.read("celestrak", "sw_last5years", ".csv"))
    return kp, f107


def _init_worker() -> None:
    """Load the drivers and the atmosphere model once per process.

    Re-reading and re-parsing the raw store inside every job would dominate the
    runtime of the cheap jobs and would re-verify the same SHA-256 tens of
    thousands of times.
    """
    kp, f107 = load_drivers()
    _WORKER["kp"] = kp
    _WORKER["f107"] = f107
    _WORKER["provider"] = Nrlmsise00Provider()


def _decay_job(job: tuple[int, UP.UncertaintyCase, float, str]) -> dict[str, Any]:
    index, case, value, mode = job
    point = UP.decay_point(
        case,
        value,
        mode=mode,
        provider=_WORKER["provider"],
        kp_ap=_WORKER["kp"],
        f107=_WORKER["f107"],
    )
    return {
        "case_index": index,
        "mode": mode,
        "inverse_ballistic_coefficient": point.inverse_ballistic_coefficient,
        "decay_days": point.decay_days,
        "final_perigee_km": point.final_perigee_km,
        "reentered": point.reentered,
    }


def _enhancement_job(job: tuple[int, UP.UncertaintyCase]) -> dict[str, Any]:
    index, case = job
    result = UP.peak_density_enhancement(
        case, _WORKER["provider"], _WORKER["kp"], _WORKER["f107"]
    )
    result["case_index"] = index
    result["case_id"] = case.case_id
    return result


# ---------------------------------------------------------------------------
# Case construction
# ---------------------------------------------------------------------------


def _case_from_overrides(overrides: dict[str, float], case_id: str) -> UP.UncertaintyCase:
    return UP.case_from_sample(
        UP.sample_row(overrides, UP.PROPAGATION_PARAMETERS),
        case_id=case_id,
        parameters=UP.PROPAGATION_PARAMETERS,
    )


def _oat_cases() -> list[UP.UncertaintyCase]:
    """Each continuous parameter alone at each end of its justified range."""
    cases: list[UP.UncertaintyCase] = []
    for parameter in UP.PROPAGATION_PARAMETERS:
        if parameter.name == "decay_date_offset_days":
            # Free: it changes which elapsed times are inverted, not the forward
            # curve, so it is evaluated as a derived variant of every case.
            continue
        for label, value in (("low", parameter.low), ("high", parameter.high)):
            cases.append(
                _case_from_overrides(
                    {parameter.name: value}, f"oat_{parameter.name}_{label}"
                )
            )
    for anomaly in (90.0, 180.0, 270.0):
        cases.append(
            _case_from_overrides(
                {"true_anomaly_deg": anomaly}, f"oat_true_anomaly_{anomaly:.0f}"
            )
        )
    return cases


def _corner_cases() -> list[UP.UncertaintyCase]:
    """Full 2^6 factorial over the six widest continuous ranges.

    True anomaly is entered at 0 and 180 degrees rather than at its numeric
    bounds, because 0 and 360 are the same point on the orbit and a factorial
    over them would sweep five parameters while claiming six.
    """
    axes: list[tuple[str, tuple[float, float]]] = []
    for parameter in UP.PROPAGATION_PARAMETERS:
        if parameter.name == "decay_date_offset_days":
            continue
        if parameter.name == "true_anomaly_deg":
            axes.append((parameter.name, (0.0, 180.0)))
        else:
            axes.append((parameter.name, (parameter.low, parameter.high)))

    cases: list[UP.UncertaintyCase] = []
    for corner in range(1 << len(axes)):
        chosen: dict[str, float] = {}
        bits: list[str] = []
        for position, (name, bounds) in enumerate(axes):
            high = bool(corner & (1 << position))
            chosen[name] = bounds[1] if high else bounds[0]
            bits.append("H" if high else "L")
        cases.append(_case_from_overrides(chosen, "corner_" + "".join(bits)))
    return cases


def _categorical_cases() -> list[UP.UncertaintyCase]:
    """Everything that is a choice between named alternatives, not a range."""
    cases: list[UP.UncertaintyCase] = [
        UP.UncertaintyCase(case_id="reentry_threshold_80km", reentry_threshold_m=80_000.0),
        UP.UncertaintyCase(case_id="reentry_threshold_120km", reentry_threshold_m=120_000.0),
        UP.UncertaintyCase(case_id="solver_loose", rtol=1e-8, atol=1e-5, max_step_s=180.0),
        UP.UncertaintyCase(case_id="solver_tight", rtol=1e-10, atol=1e-7, max_step_s=45.0),
        UP.UncertaintyCase(case_id="sample_interval_1800s", sample_interval_s=1800.0),
        UP.UncertaintyCase(case_id="sample_interval_7200s", sample_interval_s=7200.0),
        UP.UncertaintyCase(case_id="storm_stress_x2", storm_density_factor=2.0),
        UP.UncertaintyCase(case_id="mass_275kg", mass_kg=275.0),
        UP.UncertaintyCase(case_id="mass_303kg", mass_kg=303.0),
        UP.UncertaintyCase(case_id="area_pinned_2m2", projected_area_m2=2.0),
        UP.UncertaintyCase(case_id="area_pinned_12m2", projected_area_m2=12.0),
    ]
    cases.extend(
        UP.UncertaintyCase(case_id=f"wind_east_{wind:+.0f}ms", wind_east_m_s=wind)
        for wind in WIND_CASES_M_S
    )
    for delta_v in (5.0, 20.0):
        for epoch_days in (1.0, 3.0):
            cases.append(
                UP.UncertaintyCase(
                    case_id=f"thrust_{delta_v:.0f}ms_at_{epoch_days:.0f}d",
                    thrust_delta_v_m_s=delta_v,
                    thrust_epoch_days=epoch_days,
                )
            )
    return cases


def _sobol_cases(n_base: int) -> tuple[list[UP.UncertaintyCase], Any]:
    design, problem = SENS.sobol_sample(UP.PROPAGATION_PARAMETERS, n_base, seed=DESIGN_SEED)
    cases = [
        UP.case_from_sample(
            row, case_id=f"sobol_{index:05d}", parameters=UP.PROPAGATION_PARAMETERS
        )
        for index, row in enumerate(design)
    ]
    return cases, problem


def _derived_variants(case: UP.UncertaintyCase) -> list[UP.UncertaintyCase]:
    """Variants that reuse a computed curve pair unchanged.

    The decay-date offset and the decay-date convention change only which
    elapsed times are inverted, never the forward curve, so they are free once
    the curve exists. Sweeping them by re-propagating would multiply the run's
    cost by four for no additional information.
    """
    variants = [
        dataclasses.replace(
            case,
            case_id=f"{case.case_id}+offset{offset:+.1f}d",
            decay_date_offset_days=offset,
        )
        for offset in (-0.5, 0.5)
    ]
    variants.append(
        dataclasses.replace(
            case,
            case_id=f"{case.case_id}+from_deployment",
            decay_date_convention="days_from_deployment",
        )
    )
    return variants


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _grid_fidelity() -> dict[str, Any]:
    """Measure what the coarse sweep grid costs, against the committed curve.

    The sweep runs six forward points where ``evidence`` holds twenty-eight. How
    much accuracy that gives up is a measurable quantity, not a claim, so it is
    measured here on every run: subsample the committed curve onto the sweep's
    grid, redo the inversion, and report the difference in both the fitted
    parameter and the interpolated storm cost.

    The two numbers differ by an order of magnitude, and that gap is the whole
    reason the sweep propagates directly at the fitted parameter instead of
    reading the cost off the curve.
    """
    committed = EVIDENCE / "decay_vs_inverse_ballistic_coefficient.json"
    if not committed.is_file():
        return {"measured": False, "reason": f"{committed} is absent; fidelity not measured"}
    rows = json.loads(committed.read_text(encoding="utf-8"))
    storm = UP.curve_from_rows([r for r in rows if r["mode"] == "storm"])
    quiet = UP.curve_from_rows([r for r in rows if r["mode"] == "quiet"])
    if len(storm) < 2 or len(quiet) < 2:
        return {"measured": False, "reason": "the committed curve has too few points"}

    def nearest(curve: tuple[Any, ...], target: float) -> Any:
        return min(
            curve,
            key=lambda point: abs(
                math.log(point.inverse_ballistic_coefficient) - math.log(target)
            ),
        )

    coarse_storm = tuple(nearest(storm, target) for target in UP.DECAY_GRID_M2_KG)
    coarse_quiet = tuple(nearest(quiet, target) for target in UP.DECAY_GRID_M2_KG)
    reference = UP.outcomes_from_curves(UP.NOMINAL_CASE, storm, quiet)
    coarse = UP.outcomes_from_curves(UP.NOMINAL_CASE, coarse_storm, coarse_quiet)

    def relative(a: float | None, b: float | None) -> float | None:
        if a is None or b is None or not b:
            return None
        return abs(a - b) / abs(b)

    return {
        "measured": True,
        "reference_points": len(storm),
        "sweep_points": len(UP.DECAY_GRID_M2_KG),
        "reference_b_median_m2_kg": reference.inferred_b_median_m2_kg,
        "coarse_b_median_m2_kg": coarse.inferred_b_median_m2_kg,
        "b_median_relative_error": relative(
            coarse.inferred_b_median_m2_kg, reference.inferred_b_median_m2_kg
        ),
        "reference_storm_cost_days": reference.storm_cost_days,
        "coarse_interpolated_storm_cost_days": coarse.storm_cost_days,
        "storm_cost_relative_error_if_interpolated": relative(
            coarse.storm_cost_days, reference.storm_cost_days
        ),
    }


def _run_curves(
    cases: list[UP.UncertaintyCase], workers: int
) -> dict[int, dict[str, list[dict[str, Any]]]]:
    jobs = [
        (index, case, value, mode)
        for index, case in enumerate(cases)
        for mode in ("storm", "quiet")
        for value in UP.DECAY_GRID_M2_KG
    ]
    print(f"  {len(jobs)} propagations over {workers} workers", flush=True)
    collected: dict[int, dict[str, list[dict[str, Any]]]] = {
        index: {"storm": [], "quiet": []} for index in range(len(cases))
    }
    started = time.perf_counter()
    done = 0
    with mp.Pool(processes=workers, initializer=_init_worker) as pool:
        for row in pool.imap_unordered(_decay_job, jobs, chunksize=1):
            collected[row["case_index"]][row["mode"]].append(row)
            done += 1
            if done % 1000 == 0:
                rate = done / (time.perf_counter() - started)
                print(
                    f"    {done}/{len(jobs)} propagations, {rate:.1f}/s, "
                    f"~{(len(jobs) - done) / rate / 60.0:.1f} min left",
                    flush=True,
                )
    return collected


def _outcomes(
    cases: list[UP.UncertaintyCase],
    workers: int,
    *,
    include_variants: bool,
) -> tuple[list[tuple[UP.UncertaintyCase, UP.CaseOutcome]], int]:
    """Two passes: locate the fitted parameter, then measure the cost at it.

    Pass one propagates the forward decay grid and inverts the catalogued decay
    dates against it, which locates the fitted C_d*A/m to a few tenths of a
    percent. Pass two propagates both atmosphere branches AT that value, because
    the storm cost is a fraction of a day out of seven and a half and reading it
    off an interpolated curve leaves it wrong by of order ten percent.
    """
    curves = _run_curves(cases, workers)
    expanded: list[
        tuple[UP.UncertaintyCase, tuple[Any, ...], tuple[Any, ...]]
    ] = []
    for index, case in enumerate(cases):
        storm = UP.curve_from_rows(curves[index]["storm"])
        quiet = UP.curve_from_rows(curves[index]["quiet"])
        expanded.append((case, storm, quiet))
        if include_variants:
            expanded.extend((variant, storm, quiet) for variant in _derived_variants(case))

    provisional = [
        UP.outcomes_from_curves(case, storm, quiet) for case, storm, quiet in expanded
    ]
    jobs = [
        (index, case, float(outcome.inferred_b_median_m2_kg), mode)
        for index, ((case, _s, _q), outcome) in enumerate(zip(expanded, provisional, strict=True))
        if outcome.inferred_b_median_m2_kg is not None
        for mode in ("storm", "quiet")
    ]
    print(
        f"  refining {len(jobs) // 2} fitted points with {len(jobs)} direct propagations",
        flush=True,
    )
    direct: dict[int, dict[str, float | None]] = {}
    with mp.Pool(processes=workers, initializer=_init_worker) as pool:
        for row in pool.imap_unordered(_decay_job, jobs, chunksize=1):
            direct.setdefault(int(row["case_index"]), {})[str(row["mode"])] = row["decay_days"]

    out: list[tuple[UP.UncertaintyCase, UP.CaseOutcome]] = []
    for index, ((case, storm, quiet), fallback) in enumerate(
        zip(expanded, provisional, strict=True)
    ):
        measured = direct.get(index, {})
        out.append(
            (
                case,
                UP.outcomes_from_curves(
                    case,
                    storm,
                    quiet,
                    direct_storm_decay_days=measured.get("storm"),
                    direct_quiet_decay_days=measured.get("quiet"),
                )
                if measured.get("storm") is not None and measured.get("quiet") is not None
                else fallback,
            )
        )
    return out, len(cases) * len(UP.DECAY_GRID_M2_KG) * 2 + len(jobs)


def _enhancement_cases() -> tuple[list[UP.UncertaintyCase], dict[str, tuple[int, int]], Any, Any]:
    """Enumerated, Sobol' and Morris cases for the peak-enhancement quantity."""
    parameters = UP.ENHANCEMENT_PARAMETERS
    names = [p.name for p in parameters]
    rows: list[tuple[str, list[float]]] = [
        ("nominal", UP.nominal_sample_row(parameters))
    ]
    for parameter in parameters:
        for label, value in (("low", parameter.low), ("high", parameter.high)):
            row = UP.nominal_sample_row(parameters)
            row[names.index(parameter.name)] = value
            rows.append((f"oat_{parameter.name}_{label}", row))
    for corner in range(1 << len(parameters)):
        row = [
            parameter.high if corner & (1 << position) else parameter.low
            for position, parameter in enumerate(parameters)
        ]
        bits = "".join("H" if corner & (1 << p) else "L" for p in range(len(parameters)))
        rows.append((f"corner_{bits}", row))
    enumerated = len(rows)

    sobol_design, sobol_problem = SENS.sobol_sample(
        parameters, ENHANCEMENT_SOBOL_N_BASE, seed=DESIGN_SEED
    )
    rows.extend((f"sobol_{index:05d}", list(row)) for index, row in enumerate(sobol_design))
    morris_design, morris_problem = SENS.morris_sample(
        parameters, ENHANCEMENT_MORRIS_TRAJECTORIES, seed=DESIGN_SEED
    )
    rows.extend((f"morris_{index:05d}", list(row)) for index, row in enumerate(morris_design))

    spans = {
        "enumerated": (0, enumerated),
        "sobol": (enumerated, enumerated + len(sobol_design)),
        "morris": (
            enumerated + len(sobol_design),
            enumerated + len(sobol_design) + len(morris_design),
        ),
    }
    cases = [
        UP.case_from_sample(row, case_id=label, parameters=parameters)
        for label, row in rows
    ]
    return cases, spans, (sobol_problem, sobol_design), (morris_problem, morris_design)


def _enhancement_sweep(workers: int) -> dict[str, Any]:
    cases, spans, sobol, morris = _enhancement_cases()
    sobol_problem, _sobol_design = sobol
    morris_problem, morris_design = morris
    jobs = list(enumerate(cases))
    print(f"  {len(jobs)} density-field evaluations over {workers} workers", flush=True)
    with mp.Pool(processes=workers, initializer=_init_worker) as pool:
        results = list(pool.imap_unordered(_enhancement_job, jobs, chunksize=16))
    results.sort(key=lambda row: int(row["case_index"]))

    peaks = np.asarray([row["peak_fraction"] for row in results], dtype=float)
    sobol_lo, sobol_hi = spans["sobol"]
    morris_lo, morris_hi = spans["morris"]
    sobol_indices = SENS.analyse_sobol(sobol_problem, peaks[sobol_lo:sobol_hi])
    morris_indices = SENS.analyse_morris(
        morris_problem, morris_design, peaks[morris_lo:morris_hi]
    )
    return {
        "cases": cases,
        "results": results,
        "spans": spans,
        "sobol_indices": sobol_indices,
        "sobol_report": SENS.screening_report(sobol_problem, sobol_indices),
        "morris_indices": morris_indices,
    }


def _decay_sobol_indices(
    problem: Any,
    outcomes: list[tuple[UP.UncertaintyCase, UP.CaseOutcome]],
    attribute: str,
) -> dict[str, Any]:
    """Decompose one decay quantity, or say plainly why it could not be decomposed."""
    values = [getattr(outcome, attribute) for _case, outcome in outcomes]
    missing = sum(1 for value in values if value is None)
    if missing:
        return {
            "computed": False,
            "reason": (
                f"{missing} of {len(values)} Sobol' configurations produced no value for "
                f"{attribute}. A variance decomposition over an imputed set would "
                "attribute the imputation's variance to the inputs, so none is reported. "
                "The failing configurations are listed in the case table."
            ),
            "n_missing": missing,
            "n_total": len(values),
        }
    return {
        "computed": True,
        "n_missing": 0,
        "n_total": len(values),
        "indices": SENS.analyse_sobol(problem, np.asarray(values, dtype=float)),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


#: Cases whose inputs reconstruct the SAME C_d*A/m from a different (mass, area,
#: drag coefficient) triple. Any spread in their outcomes is round-off amplified
#: by the integration, which makes them the natural probe for the numerical noise
#: floor on every other number in this report.
DEGENERATE_CASE_IDS = ("nominal", "mass_275kg", "mass_303kg", "area_pinned_2m2", "area_pinned_12m2")


def _numerical_noise_floor(payload: dict[str, Any]) -> dict[str, Any]:
    """Measure the run-to-run spread across analytically identical cases.

    ``mass_275kg`` and ``nominal`` describe the same trajectory: mass, area and
    drag coefficient enter only through C_d*A/m, and both cases carry the same
    C_d*A/m. Algebraically their decay times are equal. In binary floating point
    the reconstruction ``C_d * (B*m/C_d) / m`` is not exactly ``B``, and a
    multi-day integration through a binned density field turns that last-bit
    difference into something visible.

    The spread across these cases is therefore a NOISE FLOOR: a sensitivity
    smaller than it is not a sensitivity, it is arithmetic. Reporting the other
    ranges without it would invite a 0.3% shift somewhere else to be read as a
    finding.
    """
    outcomes = {
        str(entry["case"]["case_id"]): entry["outcome"]
        for entry in payload["cases"]
        if str(entry["case"]["case_id"]) in DEGENERATE_CASE_IDS
    }
    missing = [name for name in DEGENERATE_CASE_IDS if name not in outcomes]
    if missing:
        return {"measured": False, "reason": f"cases {missing} are absent from the sweep"}

    def spread(key: str) -> dict[str, Any]:
        values = [outcomes[name][key] for name in DEGENERATE_CASE_IDS]
        if any(value is None for value in values):
            return {"measured": False}
        low, high = min(values), max(values)
        return {
            "measured": True,
            "minimum": low,
            "maximum": high,
            "relative_spread": (high - low) / abs(low) if low else None,
        }

    return {
        "measured": True,
        "cases": list(DEGENERATE_CASE_IDS),
        "inferred_b_median_m2_kg": spread("inferred_b_median_m2_kg"),
        "storm_cost_days": spread("storm_cost_days"),
        "storm_cost_fraction": spread("storm_cost_fraction"),
    }


def _sobol_reliability(indices: dict[str, dict[str, float]]) -> list[str]:
    """Name every index this design was too small to have actually estimated.

    Two symptoms, both checkable rather than eyeballed: a bootstrap half-width
    that exceeds its own index means the estimate is consistent with zero, and a
    first-order index outside [0, 1] is outside the range a variance share can
    occupy at all. Either one means the ordering must not be read as a ranking.
    """
    remarks: list[str] = []
    for name, entry in indices.items():
        if entry["ST_conf"] > abs(entry["ST"]):
            remarks.append(
                f"`{name}`: total-order half-width {entry['ST_conf']:.3g} exceeds the "
                f"index itself ({entry['ST']:.3g}), so this design did not resolve it "
                "(it does bound the index near that magnitude)"
            )
        if not 0.0 <= entry["S1"] <= 1.0:
            remarks.append(
                f"`{name}`: first-order index {entry['S1']:.3g} lies outside [0, 1], "
                "which a variance share cannot; this is estimator noise, not a result"
            )
    return remarks


def _noise_floor_sentence(floor: dict[str, Any]) -> str:
    """State the measured numerical noise floor, or say it was not measured."""
    if not floor.get("measured"):
        return f"- Numerical noise floor not measured: {floor.get('reason', 'unknown')}."
    cost = floor["storm_cost_days"]
    fitted = floor["inferred_b_median_m2_kg"]
    if not cost.get("measured") or not fitted.get("measured"):
        return "- Numerical noise floor not measured: one of the probe cases produced no value."
    return (
        "- Effect on decay time at fixed C_d*A/m: analytically ZERO, because the "
        "propagator only ever sees the product. Propagating "
        f"{len(floor['cases'])} analytically identical cases anyway "
        f"({', '.join('`' + name + '`' for name in floor['cases'])}) leaves a spread of "
        f"{fitted['relative_spread']:.2%} in the fitted C_d*A/m and "
        f"{cost['relative_spread']:.2%} in the storm cost "
        f"({cost['minimum']:.5f} to {cost['maximum']:.5f} d). That is not physics: it is "
        "floating-point round-off in reconstructing the same C_d*A/m from a different "
        "(mass, area, C_d) triple, amplified by a multi-day integration through a "
        "binned density field. It is the NOISE FLOOR of this report — a shift smaller "
        "than it, anywhere in these tables, is arithmetic rather than a finding."
    )


def _fidelity_sentence(fidelity: dict[str, Any]) -> str:
    """One line stating, in measured numbers, what the coarse grid costs."""
    if not fidelity.get("measured"):
        return f"- Grid fidelity was not measured: {fidelity.get('reason', 'unknown')}."
    return (
        f"- Grid fidelity, measured against the committed "
        f"{fidelity['reference_points']}-point curve: subsampling it onto this "
        f"{fidelity['sweep_points']}-point grid moves the fitted C_d*A/m by "
        f"{fidelity['b_median_relative_error']:.2%} and would move an INTERPOLATED "
        f"storm cost by {fidelity['storm_cost_relative_error_if_interpolated']:.2%}. "
        "The second figure is why the storm cost is not interpolated: every case "
        "here is propagated directly at the parameter its own inversion fitted."
    )


def _sobol_table(indices: dict[str, dict[str, float]]) -> str:
    lines = [
        "| Parameter | S1 | S1 +/- | ST | ST +/- |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {name} | {entry['S1']:.4f} | {entry['S1_conf']:.4f} | "
        f"{entry['ST']:.4f} | {entry['ST_conf']:.4f} |"
        for name, entry in indices.items()
    )
    return "\n".join(lines)


def _ranges_from_payload(payload: dict[str, Any]) -> list[UP.SensitivityRange]:
    """Rebuild the reported ranges from the serialised artefact.

    The markdown is rendered from the JSON rather than from live objects, so
    ``--report-only`` regenerates a byte-identical report from a finished run
    and the two artefacts cannot disagree about what the sweep found.
    """
    return [
        UP.SensitivityRange(
            **{key: value for key, value in entry.items() if key != "caveat"}
        )
        for entry in payload["ranges"]
    ]


def _report_sections(payload: dict[str, Any], *, sobol_report: str) -> list[tuple[str, str]]:
    """Assemble every narrative section from the serialised artefact alone."""
    design = payload["design"]
    parameters = payload["parameters"]
    bands = payload["published_envelope_bands"]
    refusal = payload["published_envelope_propagation_refusal"]
    degeneracy = payload["mass_area_drag_degeneracy"]
    decay_sobol = payload["sobol"]["decay"]
    ranges = _ranges_from_payload(payload)
    by_quantity = {item.quantity: item for item in ranges}
    if PEAK_ENHANCEMENT_QUANTITY not in by_quantity:
        raise KeyError(
            f"the artefact carries no range named {PEAK_ENHANCEMENT_QUANTITY!r}; it "
            f"carries {sorted(by_quantity)}"
        )
    combined_enhancement = by_quantity[PEAK_ENHANCEMENT_QUANTITY]
    msis_only = UP.SensitivityRange(
        **{
            key: value
            for key, value in payload["peak_enhancement_msis_branch_only"].items()
            if key != "caveat"
        }
    )
    sections: list[tuple[str, str]] = [
        (
            "How the box was sampled",
            "\n".join(
                [
                    f"- {design['enumerated_cases']} enumerated configurations (nominal, "
                    "one-at-a-time, a 2^6 corner factorial, and the categorical "
                    f"branches), each expanded into {design['derived_variants_per_case']} "
                    "further outcomes by re-inverting the same forward curves under the "
                    "decay-date offset and the alternative decay-date convention.",
                    f"- {design['decay_sobol_evaluations']} Sobol' configurations "
                    f"(N = {design['decay_sobol_n_base']}, seven parameters, Saltelli "
                    f"design, seed {design['seed']}).",
                    f"- {design['total_outcomes']} outcomes in total, from "
                    f"{design['propagations']} orbit propagations, plus "
                    f"{design['enhancement_evaluations']} density-field evaluations.",
                    f"- Forward decay grid, C_d*A/m in m^2/kg: {design['grid_m2_kg']}. "
                    "Inversion between grid points is log-log linear.",
                    _fidelity_sentence(design["grid_fidelity"]),
                    "- Wall time "
                    f"{design['wall_seconds'] / 60.0:.1f} min on {design['workers']} "
                    "worker processes.",
                ]
            ),
        ),
        (
            "Input ranges and where they come from",
            "\n".join(
                [
                    "| Parameter | Range | Units | Why this range |",
                    "| --- | --- | --- | --- |",
                    *[
                        f"| {p['name']} | {p['low']:g} to {p['high']:g} | {p['units']} | "
                        f"{p['justification']} |"
                        for p in parameters["decay"]
                    ],
                    *[
                        f"| {p['name']} (enhancement) | {p['low']:g} to {p['high']:g} | "
                        f"{p['units']} | {p['justification']} |"
                        for p in parameters["enhancement"]
                    ],
                ]
            ),
        ),
        (
            "Categorical branches, enumerated rather than sampled",
            "\n".join(
                [
                    "There is no distribution over 'the reentry threshold is 80 km or "
                    "100 km or 120 km', so these are enumerated and each named case "
                    "appears in the case table of the JSON artefact.",
                    "",
                    "| Branch | Cases enumerated |",
                    "| --- | --- |",
                    "| Reentry threshold | 80 km, 100 km (committed), 120 km geodetic |",
                    "| Integrator settings | rtol/atol 1e-8/1e-5 with max step 180 s; "
                    "1e-9/1e-6 with 90 s (committed); 1e-10/1e-7 with 45 s |",
                    "| Output sampling interval | 1800 s, 3600 s (committed), 7200 s |",
                    "| Decay-date convention | days from launch date (committed); days "
                    "from deployment epoch, which is 0.7694 d earlier |",
                    "| Decay-date offset | -0.5 d, 0 d (committed), +0.5 d |",
                    "| Neutral wind | -500, -250, 0 (committed), +250, +500 m/s zonal |",
                    "| Thrust | none (committed, matching the safe-mode account); 5 and "
                    "20 m/s along-track impulse at 1 d and at 3 d |",
                    "| Mass | 275 kg, 297 kg (committed), 303 kg |",
                    "| Projected area | solved from C_d*A/m (committed); pinned at 2 m^2; "
                    "pinned at 12 m^2 |",
                    "| Storm density response | scalar stress test x1 (committed), x2, x3.5 |",
                    "| Atmosphere model for the enhancement | NRLMSISE-00; the three "
                    "published bands below |",
                ]
            ),
        ),
    ]

    band_lines = [
        "The published-envelope provider is used where it is valid — reporting a cited "
        "enhancement at 210 km inside the window its sources cover — and is NOT used to "
        "drive a decay run, because a decay from 210 km leaves both its altitude "
        "coverage and its time coverage within hours and it refuses to extrapolate. "
        "That refusal was provoked rather than assumed; the exception text is below.",
        "",
        "| Band | Provenance | Coverage (km) | Low | At 210 km | High | 210 km status |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]

    def _nominal_cell(band: dict[str, Any]) -> str:
        value = band.get("enhancement_nominal")
        return "—" if value is None else f"{value:.1%}"

    def _nominal_status(band: dict[str, Any]) -> str:
        if band.get("enhancement_nominal") is None:
            return "refused: source supplies no altitude profile"
        return "derived interpolation, not a published value"

    band_lines.extend(
        f"| {band['citation']} ({band['doi_or_url']}) | {band['provenance_kind']} | "
        f"{band['coverage_km'][0]:.0f}-{band['coverage_km'][1]:.0f} | "
        f"{band['enhancement_low']:.1%} | {_nominal_cell(band)} | "
        f"{band['enhancement_high']:.1%} | {_nominal_status(band)} |"
        for band in bands
    )
    band_lines.extend(
        [
            "",
            f"Refusal probe: {refusal['provider']} asked for {refusal['probe_altitude_m']} m "
            f"at {refusal['probe_time_utc']} -> refused = {refusal['refused']}.",
            "",
            f"> {refusal['message']}",
            "",
            "For the DECAY quantities the atmosphere-model branch is therefore the scalar "
            "density stress test at x1, x2 and x3.5. Those runs are NOT WAM-IPE results "
            "and NOT MAGE results: multiplying a storm-minus-quiet difference by a "
            "constant adds no dynamics, no composition transport, no electrodynamics and "
            "no Joule heating.",
            "",
            "Splitting the enhancement range by branch: the NRLMSISE-00 sweep alone spans "
            f"{msis_only.minimum:.2%} to {msis_only.maximum:.2%}; adding the published "
            f"bands widens it to {combined_enhancement.minimum:.2%} to "
            f"{combined_enhancement.maximum:.2%}. The "
            "whole of that widening is model choice, and NRLMSISE-00 sits at the bottom "
            "of it — which is the direction He et al. 2023 predict, since they report the "
            "MSIS family as understating this event's enhancement.",
        ]
    )
    sections.append(("Atmosphere-model choice", "\n".join(band_lines)))

    sections.append(
        (
            "Mass, projected area and drag coefficient",
            "\n".join(
                [
                    str(degeneracy["statement"]),
                    "",
                    f"- Mass swept over {degeneracy['mass_range_kg']} kg, projected area "
                    f"over {degeneracy['area_range_m2']} m^2, drag coefficient over "
                    f"{degeneracy['drag_coefficient_range']}.",
                    _noise_floor_sentence(payload["numerical_noise_floor"]),
                    "- Effect on the implied projected area at the fitted C_d*A/m: "
                    f"{degeneracy['implied_area_min_m2']:.3f} to "
                    f"{degeneracy['implied_area_max_m2']:.3f} m^2, a span of "
                    f"{degeneracy['implied_area_span_fraction']:.0%}.",
                    "- Effect on the implied drag coefficient at an assumed area: "
                    f"{degeneracy['implied_drag_coefficient_min']:.3f} to "
                    f"{degeneracy['implied_drag_coefficient_max']:.3f}.",
                ]
            ),
        )
    )

    sections.append(
        (
            "Neutral wind",
            "\n".join(
                [
                    "The propagator has no wind term and this analysis does not add one. A "
                    "constant zonal wind changes the drag-relevant relative speed, and drag "
                    "goes as C_d*A/m times density times relative speed squared, so to "
                    "first order in wind/orbital speed a wind of W m/s is equivalent to "
                    "multiplying C_d*A/m by the orbit-averaged ratio of squared relative "
                    "speeds. That ratio is computed from "
                    "`providers.wind.relative_velocity_with_wind` on the actual insertion "
                    "orbit, averaged over 24 true anomalies.",
                    "",
                    "| Zonal wind (m/s) | Equivalent drag scale |",
                    "| ---: | ---: |",
                    *[
                        f"| {wind:+.0f} | {UP.wind_equivalent_drag_scale(wind):.5f} |"
                        for wind in (-500.0, -250.0, 0.0, 250.0, 500.0)
                    ],
                    "",
                    "Consequence, and it is a real one: because the same scale applies to "
                    "the storm branch and the quiet branch alike, a wind shifts the FITTED "
                    "C_d*A/m but leaves the storm-cost DIFFERENCE between the two branches "
                    "nearly unchanged. The `wind_east_*` cases were propagated in full to "
                    "check that, rather than the cancellation being asserted.",
                    "",
                    "This is an approximation and is recorded as one: it captures the "
                    "change in relative speed and neglects the rotation of the drag "
                    "vector's direction, which enters at order (500/7400)^2.",
                ]
            ),
        )
    )

    decay_lines = [
        "Sobol' first-order (S1) and total-order (ST) indices for the decay quantities, "
        f"from the {design['decay_sobol_evaluations']}-configuration Saltelli design. The "
        "+/- columns are bootstrap 95% half-widths on the INDEX ESTIMATE at this design "
        "size — sampling error of the estimator, not an uncertainty on any physical "
        "quantity. Where a half-width is comparable to its index, this design was too "
        "small to rank that parameter and the ranking must not be quoted as a finding.",
    ]
    for quantity, result in decay_sobol.items():
        decay_lines.extend(["", f"### {quantity}", ""])
        if not result["computed"]:
            decay_lines.append(str(result["reason"]))
            continue
        decay_lines.append(_sobol_table(result["indices"]))
        remarks = _sobol_reliability(result["indices"])
        if remarks:
            decay_lines.extend(
                [
                    "",
                    "Not resolved by this design, stated rather than glossed:",
                    *[f"- {remark}" for remark in remarks],
                ]
            )
    decay_lines.extend(["", "### Peak density enhancement", "", sobol_report])
    sections.append(("Variance decomposition", "\n".join(decay_lines)))

    return sections


def _parameter_records() -> dict[str, list[dict[str, Any]]]:
    """The swept ranges and their justifications, as the library states them now."""
    return {
        key: [
            {
                "name": parameter.name,
                "low": parameter.low,
                "high": parameter.high,
                "units": parameter.units,
                "justification": parameter.justification,
            }
            for parameter in group
        ]
        for key, group in (
            ("decay", UP.PROPAGATION_PARAMETERS),
            ("enhancement", UP.ENHANCEMENT_PARAMETERS),
        )
    }


def _complete_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Fill in the derived records the narrative needs, if they are not there yet.

    Every one is a deterministic function of what the sweep already recorded, so
    an artefact written before a section existed can still be rendered without
    re-running twenty minutes of propagation — and a fresh run computes exactly
    the same values.
    """
    payload["design"].setdefault("grid_fidelity", _grid_fidelity())
    payload.setdefault("numerical_noise_floor", _numerical_noise_floor(payload))
    # Recomputed rather than kept: the degeneracy record is a pure function of
    # the fitted parameter, so a stored copy can only ever be a stale version of
    # what the library says now, and an artefact that contradicts the library it
    # came from is worse than one that is slightly slower to render.
    fitted = payload["nominal"]["outcome"]["inferred_b_median_m2_kg"]
    if fitted is not None:
        payload["mass_area_drag_degeneracy"] = UP.degeneracy_evidence(float(fitted))
    # Same argument: the ranges and their justifications belong to the library,
    # and a stored copy can only go stale against it. The sampled VALUES are not
    # recomputed — those are the run — only the declaration of what was sampled.
    payload["parameters"] = _parameter_records()
    enhancement = payload["sobol"]["peak_density_enhancement"]
    enhancement.setdefault(
        "report",
        SENS.screening_report(
            SENS.build_salib_problem(UP.ENHANCEMENT_PARAMETERS), enhancement["indices"]
        ),
    )
    return payload


def _write_report(payload: dict[str, Any]) -> pathlib.Path:
    """Render UNCERTAINTY_ANALYSIS.md from the serialised sweep and return its path."""
    _complete_payload(payload)
    markdown = UP.render_markdown(
        _ranges_from_payload(payload),
        sections=_report_sections(
            payload, sobol_report=payload["sobol"]["peak_density_enhancement"]["report"]
        ),
    )
    target = EVIDENCE / "UNCERTAINTY_ANALYSIS.md"
    target.write_text(markdown, encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    # Refuse to produce a publication artefact from code that is not
    # this checkout's. The venv here is a symlink to a sibling
    # worktree's environment, so this is a live hazard, not a theory.
    _EXEC_ENV.require_source_tree()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, mp.cpu_count() - 8),
        help="worker processes (default: cpu_count - 8)",
    )
    parser.add_argument(
        "--sobol-base",
        type=int,
        default=DECAY_SOBOL_N_BASE,
        help="base sample size for the decay Sobol' design; must be a power of two",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help=(
            "re-render evidence/UNCERTAINTY_ANALYSIS.md from an existing "
            "evidence/uncertainty_analysis.json without re-running the sweep"
        ),
    )
    args = parser.parse_args(argv)

    if args.report_only:
        artefact = EVIDENCE / "uncertainty_analysis.json"
        if not artefact.is_file():
            print(f"{artefact} does not exist; run the sweep first", file=sys.stderr)
            return 1
        stored: dict[str, Any] = json.loads(artefact.read_text(encoding="utf-8"))
        report = _write_report(stored)
        artefact.write_text(
            json.dumps(stored, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print(f"re-rendered {report} from {artefact}")
        return 0

    started_utc = dt.datetime.now(dt.UTC)
    wall_started = time.perf_counter()
    EVIDENCE.mkdir(exist_ok=True)

    print("building the case set ...", flush=True)
    enumerated = [UP.NOMINAL_CASE, *_oat_cases(), *_corner_cases(), *_categorical_cases()]
    sobol_cases, sobol_problem = _sobol_cases(args.sobol_base)
    print(
        f"  {len(enumerated)} enumerated cases + {len(sobol_cases)} Sobol' cases; "
        f"{len(UP.DECAY_GRID_M2_KG)} grid points x 2 atmospheres each",
        flush=True,
    )

    print("propagating enumerated cases ...", flush=True)
    enumerated_outcomes, enumerated_propagations = _outcomes(
        enumerated, args.workers, include_variants=True
    )

    print("propagating the Sobol' design ...", flush=True)
    sobol_outcomes, sobol_propagations = _outcomes(
        sobol_cases, args.workers, include_variants=False
    )
    propagation_count = enumerated_propagations + sobol_propagations

    print("sweeping the density field ...", flush=True)
    enhancement = _enhancement_sweep(args.workers)

    all_outcomes = enumerated_outcomes + sobol_outcomes
    nominal_outcome = enumerated_outcomes[0][1]

    kp, f107 = load_drivers()
    provider = Nrlmsise00Provider()
    nominal_enhancement = UP.peak_density_enhancement(UP.NOMINAL_CASE, provider, kp, f107)
    bands = UP.published_envelope_enhancements()
    refusal = UP.published_envelope_propagation_refusal(provider, kp, f107)
    degeneracy = UP.degeneracy_evidence(
        nominal_outcome.inferred_b_median_m2_kg or float("nan")
    )

    enhancement_samples = [
        UP.RangeSample(
            label=str(row["case_id"]),
            configuration=case.differences_from_nominal(),
            value=float(row["peak_fraction"]),
        )
        for case, row in zip(enhancement["cases"], enhancement["results"], strict=True)
    ]
    band_samples = [
        UP.RangeSample(
            label=f"published_band[{band['citation']}]_{selection}",
            configuration={
                "atmosphere_model": band["citation"],
                "source": band["doi_or_url"],
                "provenance_kind": band["provenance_kind"],
                "band_selection": selection,
            },
            value=float(band[f"enhancement_{selection}"]),
        )
        for band in bands
        for selection in ("low", "nominal", "high")
    ]

    ranges = [
        UP.sensitivity_range(
            "storm cost",
            "days",
            UP.outcome_samples(all_outcomes, "storm_cost_days"),
            nominal=nominal_outcome.storm_cost_days,
        ),
        UP.sensitivity_range(
            "storm cost as a fraction of quiet-atmosphere orbital life",
            "dimensionless fraction",
            UP.outcome_samples(all_outcomes, "storm_cost_fraction"),
            nominal=nominal_outcome.storm_cost_fraction,
        ),
        UP.sensitivity_range(
            "fitted inverse ballistic coefficient C_d*A/m, median over 10 catalogued decays",
            "m^2/kg",
            UP.outcome_samples(all_outcomes, "inferred_b_median_m2_kg"),
            nominal=nominal_outcome.inferred_b_median_m2_kg,
        ),
        UP.sensitivity_range(
            PEAK_ENHANCEMENT_QUANTITY,
            "dimensionless fraction",
            [*enhancement_samples, *band_samples],
            nominal=float(nominal_enhancement["peak_fraction"]),
        ),
    ]
    msis_only = UP.sensitivity_range(
        "peak density enhancement, NRLMSISE-00 branch only",
        "dimensionless fraction",
        enhancement_samples,
        nominal=float(nominal_enhancement["peak_fraction"]),
    )

    decay_sobol = {
        attribute: _decay_sobol_indices(sobol_problem, sobol_outcomes, attribute)
        for attribute in ("storm_cost_days", "storm_cost_fraction", "inferred_b_median_m2_kg")
    }

    elapsed = time.perf_counter() - wall_started
    design = {
        "seed": DESIGN_SEED,
        "decay_sobol_n_base": args.sobol_base,
        "decay_sobol_evaluations": len(sobol_cases),
        "enhancement_sobol_n_base": ENHANCEMENT_SOBOL_N_BASE,
        "enhancement_morris_trajectories": ENHANCEMENT_MORRIS_TRAJECTORIES,
        "enhancement_evaluations": len(enhancement["results"]),
        "enumerated_cases": len(enumerated),
        "derived_variants_per_case": 3,
        "total_outcomes": len(all_outcomes),
        "propagations": propagation_count,
        "grid_m2_kg": list(UP.DECAY_GRID_M2_KG),
        "grid_fidelity": _grid_fidelity(),
        "wall_seconds": elapsed,
        "workers": args.workers,
    }
    parameters = _parameter_records()

    payload: dict[str, Any] = {
        "generated_utc": started_utc.isoformat(),
        "caveat": UP.SENSITIVITY_RANGE_CAVEAT,
        "reentry_threshold_default_m": PROP.REENTRY_ALTITUDE_M,
        "design": design,
        "parameters": parameters,
        "nominal": {
            "outcome": nominal_outcome.to_dict(),
            "peak_density_enhancement": nominal_enhancement,
        },
        "ranges": [item.to_dict() for item in ranges],
        "peak_enhancement_msis_branch_only": msis_only.to_dict(),
        "published_envelope_bands": bands,
        "published_envelope_propagation_refusal": refusal,
        "mass_area_drag_degeneracy": degeneracy,
        "wind_equivalent_drag_scale": {
            f"{wind:+.0f}": UP.wind_equivalent_drag_scale(wind)
            for wind in (-500.0, -250.0, 0.0, 250.0, 500.0)
        },
        "sobol": {
            "decay": decay_sobol,
            "peak_density_enhancement": {
                "indices": enhancement["sobol_indices"],
                "morris": enhancement["morris_indices"],
                "report": enhancement["sobol_report"],
            },
        },
        "cases": [
            {"case": case.to_dict(), "outcome": outcome.to_dict()}
            for case, outcome in all_outcomes
        ],
        "enhancement_cases": enhancement["results"][: enhancement["spans"]["enumerated"][1]],
    }

    _complete_payload(payload)
    (EVIDENCE / "uncertainty_analysis.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    _write_report(payload)

    print(f"\nwrote {EVIDENCE / 'uncertainty_analysis.json'}")
    print(f"wrote {EVIDENCE / 'UNCERTAINTY_ANALYSIS.md'}")
    print(f"total wall time {elapsed / 60.0:.1f} min\n")
    for item in ranges:
        print(
            f"  {item.quantity}: {item.minimum:.6g} .. {item.maximum:.6g} "
            f"(nominal {item.nominal!r}) [{item.units}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
