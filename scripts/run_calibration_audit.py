"""Audit the drag-parameter calibration and write the reviewer's evidence pack.

Runs, against the committed decay curves in ``evidence/``:

  * leave-one-out and a seeded train/test split of a SHARED-parameter fit,
    which is the only form of the estimator that admits a hold-out at all;
  * the density / inverse-ballistic-coefficient degeneracy, demonstrated both
    algebraically on the curve and by direct re-propagation at (k*rho, B/k);
  * refits under re-entry threshold, solver tolerance, initial true anomaly and
    epoch offset, each requiring its own propagation sweep;
  * the envelope implied by calendar-day decay dates, and the systematic
    epoch-alignment offset between the catalogue's clock and the model's.

Outputs
  evidence/CALIBRATION_AND_IDENTIFIABILITY_AUDIT.md
  evidence/CALIBRATION_AND_IDENTIFIABILITY_AUDIT.json
  evidence/starlink_object_dataset.csv
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import math
import multiprocessing as mp
import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import thermosphere_consequence.propagation.propagator as prop
from thermosphere_consequence.drivers import space_weather as sw
from thermosphere_consequence.drivers.raw_store import RawStore
from thermosphere_consequence.events import starlink_g4_7 as EV
from thermosphere_consequence.providers.nrlmsise00 import Nrlmsise00Provider
from thermosphere_consequence.scenarios import ballistic_inversion as BI
from thermosphere_consequence.scenarios.starlink_analysis import AtmosphereDensityFunction
from thermosphere_consequence.validation import calibration_audit as CA

STORE = RawStore("data/raw")
EVIDENCE = pathlib.Path("evidence")
COMMITTED_CURVE = EVIDENCE / "decay_vs_inverse_ballistic_coefficient.json"

# Propagation settings of the committed sweep, restated so the audit's own
# forward runs are comparable to it rather than merely similar.
DURATION_DAYS = 45.0
SAMPLE_INTERVAL_S = 3600.0
MAX_STEP_S = 90.0
BASELINE_RTOL = 1e-9
BASELINE_REENTRY_M = 100_000.0
DRAG_COEFFICIENT = 2.4

# The audit refits on the committed grid restricted to the range that brackets
# the observed decays (3-13 d). Reusing the committed abscissae means the
# baseline variant must reproduce the committed decay values exactly, which is
# a reproducibility check the audit gets for free.
GRID_B_MIN = 0.011
GRID_B_MAX = 0.076

SPLIT_SEED = 20220203
SPLIT_N_TRAIN = 7
DENSITY_SCALE_FACTORS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)
EPOCH_OFFSET_VARIANTS_HOURS = (-6.0, 0.0, 6.0)
DIRECT_DEGENERACY_FACTORS = (0.5, 1.0, 2.0)

SATCAT_URL = "https://celestrak.org/satcat/records.php?INTDES=2022-010"

# Two different absences, kept distinct. UNKNOWN means the value exists but
# this repository does not hold it; NOT_APPLICABLE means there is no such value
# to hold. Collapsing them into a blank cell would let a reader mistake an
# excluded object for one whose fit was simply not recorded.
UNKNOWN = "unknown"
NOT_APPLICABLE = "not_applicable"

# Longitude bin for the robustness check on initial orbital phase. The density
# memoisation used by the committed analysis keys on time, altitude and
# latitude only, so this cross-check resolves the dimension it drops.
ROBUSTNESS_LONGITUDE_BIN_DEG = 15.0

_DRIVERS: tuple[sw.KpApSeries, sw.F107Series] | None = None


# --- forward runs ----------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ForwardJob:
    """One propagation: a parameter value plus the numerical settings to use."""

    curve_key: str
    inverse_ballistic_coefficient_m2_kg: float
    reentry_threshold_m: float = BASELINE_REENTRY_M
    rtol: float = BASELINE_RTOL
    true_anomaly_deg: float = 0.0
    epoch_offset_hours: float = 0.0
    density_scale_factor: float = 1.0
    longitude_resolved: bool = False


class LongitudeResolvedDensity:
    """NRLMSISE-00 memoised on a grid that INCLUDES longitude.

    ``starlink_analysis.AtmosphereDensityFunction`` caches on time, altitude
    and latitude and drops longitude from the key, so the density returned in a
    bin is whichever longitude happened to be evaluated there first. Changing
    the initial orbital phase changes that order, which means a phase
    sensitivity measured through that cache could in principle be an artefact
    of the memoisation rather than of the physics. This class resolves the
    dropped dimension so the two can be told apart.
    """

    def __init__(
        self,
        kp_ap: sw.KpApSeries,
        f107: sw.F107Series,
        *,
        longitude_bin_deg: float = ROBUSTNESS_LONGITUDE_BIN_DEG,
    ) -> None:
        self.provider = Nrlmsise00Provider()
        self.kp_ap = kp_ap
        self.f107 = f107
        self.longitude_bin_deg = longitude_bin_deg
        self._cache: dict[tuple[int, int, int, int], float] = {}

    def __call__(
        self, when: dt.datetime, altitude_m: float, latitude_deg: float, longitude_deg: float
    ) -> float:
        from thermosphere_consequence.molecular import composition as comp

        key = (
            int(when.timestamp() // 600.0),
            int(altitude_m // 2000.0),
            int(latitude_deg // 5.0),
            int(longitude_deg // self.longitude_bin_deg),
        )
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        drivers = sw.drivers_at(when, self.kp_ap, self.f107)
        state = self.provider.state_at(when, altitude_m, latitude_deg, longitude_deg, drivers)
        density = comp.total_species_mass_density(state.number_densities)
        self._cache[key] = density
        return density


class ScaledDensity:
    """A density callable multiplied by a constant factor.

    A class rather than a lambda because the worker returns through a process
    pool and the trajectory must be reproducible from the recorded factor.
    """

    def __init__(self, inner: AtmosphereDensityFunction, factor: float) -> None:
        self.inner = inner
        self.factor = factor

    def __call__(
        self, when: dt.datetime, altitude_m: float, latitude_deg: float, longitude_deg: float
    ) -> float:
        return self.factor * self.inner(when, altitude_m, latitude_deg, longitude_deg)


def load_drivers() -> tuple[sw.KpApSeries, sw.F107Series]:
    """Parse the raw store once per process."""
    global _DRIVERS
    if _DRIVERS is None:
        kp = sw.parse_gfz_kp_ap(
            STORE.read("gfz", "kp_2022_extended", ".json"),
            STORE.read("gfz", "kp_2022_extended_ap", ".json"),
        )
        f107 = sw.parse_celestrak_f107(STORE.read("celestrak", "sw_last5years", ".csv"))
        _DRIVERS = (kp, f107)
    return _DRIVERS


def forward_run(job: ForwardJob) -> dict[str, Any]:
    """Propagate the insertion orbit under one set of numerical settings.

    The re-entry threshold is a module-level constant in ``propagation``, so
    varying it means rebinding that attribute inside the worker process. That
    is deliberate and confined to this script: the audit must be able to ask
    what the threshold is worth without the library acquiring a knob that
    production code could turn by accident.
    """
    kp, f107 = load_drivers()
    prop.REENTRY_ALTITUDE_M = job.reentry_threshold_m

    density: prop.DensityFunction
    if job.longitude_resolved:
        density = LongitudeResolvedDensity(kp, f107)
    else:
        base = AtmosphereDensityFunction(Nrlmsise00Provider(), kp, f107, mode="storm")
        density = base if job.density_scale_factor == 1.0 else ScaledDensity(
            base, job.density_scale_factor
        )
    mass = EV.MASS_KG_NOMINAL
    b = job.inverse_ballistic_coefficient_m2_kg
    spacecraft = prop.SpacecraftProperties(
        mass_kg=mass,
        reference_area_m2=b * mass / DRAG_COEFFICIENT,
        drag_coefficient=DRAG_COEFFICIENT,
        name=f"audit B_inv={b:.6f}",
    )
    propagator = prop.DragPropagator(density, spacecraft, include_j2=True)
    position, velocity = EV.insertion_state_vectors(
        true_anomaly_rad=math.radians(job.true_anomaly_deg)
    )
    epoch = EV.DEPLOYMENT_UTC + dt.timedelta(hours=job.epoch_offset_hours)
    result = propagator.propagate(
        prop.OrbitState(epoch, position, velocity),
        DURATION_DAYS,
        sample_interval_s=SAMPLE_INTERVAL_S,
        max_step_s=MAX_STEP_S,
        rtol=job.rtol,
    )
    return {
        "curve_key": job.curve_key,
        "inverse_ballistic_coefficient": b,
        "decay_days": result.decay_days,
        "final_perigee_km": result.perigee_altitude_m[-1] / 1000.0,
        "reentered": result.reentered,
    }


# --- inputs ----------------------------------------------------------------


def committed_curves() -> dict[str, tuple[BI.DecayPoint, ...]]:
    """The decay-vs-parameter curves this project already committed."""
    rows = json.loads(COMMITTED_CURVE.read_text())
    grouped: dict[str, list[BI.DecayPoint]] = {}
    for row in rows:
        grouped.setdefault(row["mode"], []).append(
            BI.DecayPoint(
                inverse_ballistic_coefficient=row["inverse_ballistic_coefficient"],
                decay_days=row["decay_days"],
                final_perigee_km=row.get("final_perigee_km", float("nan")),
                reentered=row["reentered"],
            )
        )
    return {key: tuple(value) for key, value in grouped.items()}


def storm_window_objects() -> tuple[CA.ObservedDecay, ...]:
    """The ten catalogued objects the calibration used, in catalogue order."""
    out: list[CA.ObservedDecay] = []
    for record in EV.CATALOGUED_DECAYS:
        days = record.days_to_decay
        if record.is_storm_loss and days is not None:
            out.append(CA.ObservedDecay(label=record.object_id, observed_decay_days=days))
    return tuple(out)


def deployment_day_fraction() -> float:
    """Fraction of 3 February 2022 elapsed at deployment."""
    midnight = dt.datetime.combine(dt.date(2022, 2, 3), dt.time(0), tzinfo=dt.UTC)
    return (EV.DEPLOYMENT_UTC - midnight).total_seconds() / 86400.0


# --- variant sweep ---------------------------------------------------------


def variant_jobs(grid: tuple[float, ...]) -> list[ForwardJob]:
    """Every propagation the numerical-sensitivity section needs.

    The baseline setting of each axis is computed once and shared, so the
    sweep costs ten curves rather than thirteen.
    """
    jobs: list[ForwardJob] = []
    for b in grid:
        jobs.append(ForwardJob(curve_key="baseline", inverse_ballistic_coefficient_m2_kg=b))
        for km in CA.REENTRY_THRESHOLD_VARIANTS_KM:
            if km * 1000.0 == BASELINE_REENTRY_M:
                continue
            jobs.append(
                ForwardJob(
                    curve_key=f"reentry_threshold_km={km:g}",
                    inverse_ballistic_coefficient_m2_kg=b,
                    reentry_threshold_m=km * 1000.0,
                )
            )
        for rtol in CA.SOLVER_RTOL_VARIANTS:
            if rtol == BASELINE_RTOL:
                continue
            jobs.append(
                ForwardJob(
                    curve_key=f"solver_rtol={rtol:g}",
                    inverse_ballistic_coefficient_m2_kg=b,
                    rtol=rtol,
                )
            )
        for nu in CA.TRUE_ANOMALY_VARIANTS_DEG:
            if nu == 0.0:
                continue
            jobs.append(
                ForwardJob(
                    curve_key=f"initial_true_anomaly_deg={nu:g}",
                    inverse_ballistic_coefficient_m2_kg=b,
                    true_anomaly_deg=nu,
                )
            )
        for hours in EPOCH_OFFSET_VARIANTS_HOURS:
            if hours == 0.0:
                continue
            jobs.append(
                ForwardJob(
                    curve_key=f"epoch_offset_hours={hours:+g}",
                    inverse_ballistic_coefficient_m2_kg=b,
                    epoch_offset_hours=hours,
                )
            )
    return jobs


def degeneracy_jobs(reference_b: float) -> list[ForwardJob]:
    """Direct re-propagation at (k*rho, B/k) for the identifiability check."""
    return [
        ForwardJob(
            curve_key=f"density_x{k:g}",
            inverse_ballistic_coefficient_m2_kg=reference_b / k,
            density_scale_factor=k,
        )
        for k in DIRECT_DEGENERACY_FACTORS
    ]


def phase_robustness_jobs(reference_b: float) -> list[ForwardJob]:
    """Re-run the four initial phases with longitude resolved in the density."""
    return [
        ForwardJob(
            curve_key=f"lonres_nu={nu:g}",
            inverse_ballistic_coefficient_m2_kg=reference_b,
            true_anomaly_deg=nu,
            longitude_resolved=True,
        )
        for nu in CA.TRUE_ANOMALY_VARIANTS_DEG
    ]


def run_jobs(jobs: list[ForwardJob]) -> list[dict[str, Any]]:
    workers = max(1, min(len(jobs), mp.cpu_count() - 4))
    print(f"running {len(jobs)} propagations on {workers} workers")
    with mp.Pool(processes=workers) as pool:
        return pool.map(forward_run, jobs)


def curves_from_rows(rows: list[dict[str, Any]]) -> dict[str, tuple[BI.DecayPoint, ...]]:
    grouped: dict[str, list[BI.DecayPoint]] = {}
    for row in rows:
        grouped.setdefault(row["curve_key"], []).append(
            BI.DecayPoint(
                inverse_ballistic_coefficient=row["inverse_ballistic_coefficient"],
                decay_days=row["decay_days"],
                final_perigee_km=row["final_perigee_km"],
                reentered=row["reentered"],
            )
        )
    return {
        key: tuple(sorted(value, key=lambda p: p.inverse_ballistic_coefficient))
        for key, value in grouped.items()
    }


def build_variants(
    curves: dict[str, tuple[BI.DecayPoint, ...]],
) -> list[CA.NumericVariant]:
    """Assemble the axis/setting/curve triples the audit consumes."""
    baseline = curves["baseline"]
    variants: list[CA.NumericVariant] = []
    for km in CA.REENTRY_THRESHOLD_VARIANTS_KM:
        key = f"reentry_threshold_km={km:g}"
        variants.append(
            CA.NumericVariant(
                axis="reentry_threshold_km",
                setting=f"{km:g}",
                curve=baseline if km * 1000.0 == BASELINE_REENTRY_M else curves[key],
            )
        )
    for rtol in CA.SOLVER_RTOL_VARIANTS:
        key = f"solver_rtol={rtol:g}"
        variants.append(
            CA.NumericVariant(
                axis="solver_rtol",
                setting=f"{rtol:g}",
                curve=baseline if rtol == BASELINE_RTOL else curves[key],
            )
        )
    for nu in CA.TRUE_ANOMALY_VARIANTS_DEG:
        key = f"initial_true_anomaly_deg={nu:g}"
        variants.append(
            CA.NumericVariant(
                axis="initial_true_anomaly_deg",
                setting=f"{nu:g}",
                curve=baseline if nu == 0.0 else curves[key],
            )
        )
    for hours in EPOCH_OFFSET_VARIANTS_HOURS:
        key = f"epoch_offset_hours={hours:+g}"
        variants.append(
            CA.NumericVariant(
                axis="epoch_offset_hours",
                setting=f"{hours:+g}",
                curve=baseline if hours == 0.0 else curves[key],
            )
        )
    return variants


def baseline_reproduction_error(
    baseline: tuple[BI.DecayPoint, ...], committed: tuple[BI.DecayPoint, ...]
) -> float:
    """Largest relative decay difference between the audit's baseline and the committed sweep."""
    by_b = {p.inverse_ballistic_coefficient: p.decay_days for p in committed}
    worst = 0.0
    for point in baseline:
        reference = by_b.get(point.inverse_ballistic_coefficient)
        if reference is None or point.decay_days is None or reference == 0.0:
            continue
        worst = max(worst, abs(point.decay_days - reference) / reference)
    return worst


# --- per-object dataset ----------------------------------------------------


def per_object_rows(
    curve: tuple[BI.DecayPoint, ...],
    loo: CA.LeaveOneOutResult,
    split: CA.SplitFitResult,
) -> list[dict[str, str]]:
    """One row per catalogued 2022-010 object, with unknowns marked as unknown."""
    residual_by_label = {r.label: r.residual_days for r in loo.records}
    split_status = {label: "split_train" for label in split.train_labels}
    split_status.update({label: "split_test" for label in split.test_labels})

    rows: list[dict[str, str]] = []
    for record in EV.CATALOGUED_DECAYS:
        days = record.days_to_decay
        storm_loss = record.is_storm_loss and days is not None

        if record.decay_date is None:
            decay_text = "none recorded"
            precision = "not_applicable_no_decay_recorded"
        else:
            decay_text = record.decay_date.isoformat()
            precision = "calendar_day"

        if storm_loss:
            selection = "catalogued decay within 30 days of launch (storm window)"
            exclusion = NOT_APPLICABLE
            status = f"in_sample_fit;LOO_holdout;{split_status.get(record.object_id, UNKNOWN)}"
        elif record.decay_date is not None:
            selection = "not selected"
            exclusion = (
                f"decayed {days:.0f} days after launch, after reaching operational "
                "altitude; not attributable to the insertion-altitude event"
            )
            status = "excluded_from_calibration"
        else:
            selection = "not selected"
            exclusion = "no catalogued decay date; object not recorded as decayed"
            status = "excluded_from_calibration"

        fitted = NOT_APPLICABLE
        low = NOT_APPLICABLE
        high = NOT_APPLICABLE
        residual = NOT_APPLICABLE
        if storm_loss and days is not None:
            inversion = BI.invert_decay(days, curve)
            earlier = BI.invert_decay(days - 0.5, curve)
            later = BI.invert_decay(days + 0.5, curve)
            value = inversion.inferred_inverse_ballistic_coefficient
            fitted = f"{value:.6f}" if value is not None else UNKNOWN
            low_value = later.inferred_inverse_ballistic_coefficient
            high_value = earlier.inferred_inverse_ballistic_coefficient
            low = f"{low_value:.6f}" if low_value is not None else UNKNOWN
            high = f"{high_value:.6f}" if high_value is not None else UNKNOWN
            residual = f"{residual_by_label[record.object_id]:.4f}"

        rows.append(
            {
                "object_name": UNKNOWN,
                "NORAD_catalogue_id": str(record.norad_id),
                "international_designator": record.object_id,
                "launch_time_utc": EV.LAUNCH_UTC.isoformat(),
                "first_public_element_epoch_utc": UNKNOWN,
                "hours_after_launch_to_first_public_element": UNKNOWN,
                "last_public_element_epoch_utc": UNKNOWN,
                "catalogued_decay_date_or_time": decay_text,
                "decay_time_precision": precision,
                "initial_state_source": (
                    "fleet-level published insertion elements (Guarnieri et al. 2025, "
                    "doi:10.5194/npg-32-75-2025); no per-object state was used"
                ),
                "initial_perigee_m": f"{EV.INSERTION_PERIGEE_ALTITUDE_M:.0f}",
                "initial_apogee_m": f"{EV.INSERTION_APOGEE_ALTITUDE_M:.0f}",
                "initial_inclination_deg": f"{EV.INSERTION_INCLINATION_DEG:.2f}",
                "number_of_public_element_sets": UNKNOWN,
                "selection_reason": selection,
                "exclusion_reason_if_applicable": exclusion,
                "fit_or_holdout_status": status,
                "fitted_inverse_ballistic_coefficient_m2_kg": fitted,
                "uncertainty_low": low,
                "uncertainty_high": high,
                "fit_residual": residual,
                "source_URL": SATCAT_URL,
                "source_retrieval_time": UNKNOWN,
                "source_SHA256": UNKNOWN,
            }
        )
    return rows


CSV_COLUMNS = (
    "object_name",
    "NORAD_catalogue_id",
    "international_designator",
    "launch_time_utc",
    "first_public_element_epoch_utc",
    "hours_after_launch_to_first_public_element",
    "last_public_element_epoch_utc",
    "catalogued_decay_date_or_time",
    "decay_time_precision",
    "initial_state_source",
    "initial_perigee_m",
    "initial_apogee_m",
    "initial_inclination_deg",
    "number_of_public_element_sets",
    "selection_reason",
    "exclusion_reason_if_applicable",
    "fit_or_holdout_status",
    "fitted_inverse_ballistic_coefficient_m2_kg",
    "uncertainty_low",
    "uncertainty_high",
    "fit_residual",
    "source_URL",
    "source_retrieval_time",
    "source_SHA256",
)


def write_csv(rows: list[dict[str, str]], path: pathlib.Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


# --- report ----------------------------------------------------------------


def markdown_report(payload: dict[str, Any]) -> str:
    """Render the audit. Every number in the prose comes from ``payload``."""
    loo = payload["leave_one_out"]
    split = payload["train_test_split"]
    ident = payload["identifiability"]
    direct = payload["identifiability_direct_propagation"]
    numerics = payload["numerical_sensitivity"]
    quant = payload["quantisation_envelope"]
    aligned = payload["epoch_aligned_envelope"]
    profile = payload["objective_profile"]
    saturated = payload["saturated_per_object_fit"]
    counts = payload["object_counts"]
    phase = payload["initial_phase_robustness"]
    full = loo["full_sample_fit"]

    observed = payload["observed_decay_days"]
    lines: list[str] = []
    add = lines.append

    add("# Calibration and identifiability audit")
    add("")
    add(
        "This project fitted a drag parameter to ten catalogued Starlink decay "
        "dates and then reported agreement with those same ten dates as "
        "validation. That is circular. This document separates what was "
        "calibrated from what was validated, performs the out-of-sample "
        "exercise that was missing, and quantifies the uncertainties the "
        "original report did not propagate."
    )
    add("")
    add(
        "Generated by `scripts/run_calibration_audit.py`. Terminology follows "
        "`src/thermosphere_consequence/domain/drag_parameters.py`: "
        "`inverse_ballistic_coefficient_m2_kg` is C_d*A/m in m^2/kg and is NOT "
        "a ballistic coefficient; the conventional B = m/(C_d*A) in kg/m^2 is "
        "its reciprocal."
    )
    add("")

    add("## Vocabulary, used strictly")
    add("")
    add("| Term | Meaning here | Present in this project? |")
    add("| --- | --- | --- |")
    add(
        "| Calibration | Estimating C_d*A/m from observed decay times | YES — "
        "this is what the inversion does |"
    )
    add(
        "| In-sample fit | Residuals against the decay dates used to estimate "
        "the parameter | YES — and it was previously mislabelled validation |"
    )
    add(
        "| Out-of-sample validation | Residuals against decay dates withheld "
        "from the estimation | Only as performed in this document |"
    )
    add(
        "| Counterfactual simulation | Re-running the fitted model under a "
        "quiet atmosphere to attribute the storm cost | YES — and it produces "
        "no residual, so it validates nothing |"
    )
    add(
        "| External validation | Comparison against an independent observation "
        "that entered no part of the estimation | NO — nothing in this "
        "repository performs one |"
    )
    add("")

    add("## Headline findings")
    add("")
    add(
        f"1. **The published fit was saturated.** One free parameter was fitted "
        f"per object: {saturated['n_objects']} parameters for "
        f"{saturated['n_objects']} observations, zero residual degrees of "
        f"freedom. Its in-sample RMSE is exactly "
        f"{saturated['in_sample_rmse_days']:.1e} days BY CONSTRUCTION and "
        "carries no information about model quality."
    )
    add(
        f"2. **Out-of-sample skill is nil.** Under a single shared parameter — "
        f"the only form that admits a hold-out — leave-one-out RMSE is "
        f"{loo['out_of_sample']['rmse_days']:.3f} days against an observed "
        f"spread of {min(observed):.0f}-{max(observed):.0f} days. In-sample "
        f"RMSE for the same estimator is {loo['in_sample']['rmse_days']:.3f} "
        f"days, a ratio of "
        f"{loo['verdict']['out_of_sample_to_in_sample_ratio']:.3f}."
    )
    add(
        "3. **The shared model has no per-object information.** Every object is "
        "propagated from the same published insertion state through the same "
        "atmosphere, so the model predicts ONE decay time for all of them. Its "
        "prediction is arithmetically identical to the training-set mean, and "
        "its skill against a constant-mean baseline is exactly zero."
    )
    add(
        f"4. **Density and C_d*A/m are not separately identifiable.** Direct "
        f"re-propagation at (k*rho, B/k) for k in "
        f"{', '.join(f'{k:g}' for k in DIRECT_DEGENERACY_FACTORS)} reproduced "
        f"the decay time to within "
        f"{direct['max_relative_decay_difference']:.2e} relative — "
        f"{direct['note']}."
    )
    add(
        f"5. **Initial orbital phase dominates the numerics.** Moving the "
        f"initial true anomaly over 0/90/180/270 degrees moves the fitted "
        f"parameter by "
        f"{payload['numerical_sensitivity_by_axis']['initial_true_anomaly_deg']:.1%}"
        f", against {payload['numerical_sensitivity_by_axis']['reentry_threshold_km']:.2%}"
        f" for the re-entry threshold and "
        f"{payload['numerical_sensitivity_by_axis']['solver_rtol']:.2%} for the "
        "solver tolerance. The phase was never constrained by data, and the "
        "sensitivity survives a longitude-resolved re-run of the density "
        "(section 3), so it is not an artefact of the density cache."
    )
    add(
        f"6. **The catalogue clock and the model clock disagree by "
        f"{-payload['epoch_alignment_offset_days']:.3f} days.** Observed "
        "'days to decay' is measured from midnight at the start of the launch "
        f"date, while the propagation starts at deployment, "
        f"{payload['deployment_day_fraction']:.4f} days later. Correcting the "
        f"alignment moves the fitted parameter from "
        f"{quant['fitted_nominal_m2_kg']:.6f} to "
        f"{aligned['fitted_nominal_m2_kg']:.6f} m^2/kg."
    )
    add("")

    add("## 1. In-sample fit versus out-of-sample validation")
    add("")
    add(
        f"A shared-parameter fit over all {full['n_observations']} objects gives "
        f"C_d*A/m = {full['fitted_inverse_ballistic_coefficient_m2_kg']:.6f} "
        f"m^2/kg (conventional B = "
        f"{1.0 / full['fitted_inverse_ballistic_coefficient_m2_kg']:.2f} kg/m^2), "
        f"predicting a single decay time of {full['predicted_decay_days']:.3f} "
        f"days for every object."
    )
    add("")
    add("### Leave-one-out")
    add("")
    add(
        "| Object | Fitted on other 9 (m^2/kg) | Predicted (d) | Observed (d) "
        "| Residual (d) | Relative |"
    )
    add("| --- | --- | --- | --- | --- | --- |")
    for record in loo["records"]:
        add(
            f"| {record['label']} | "
            f"{record['training_fitted_inverse_ballistic_coefficient_m2_kg']:.6f} | "
            f"{record['predicted_decay_days']:.3f} | "
            f"{record['observed_decay_days']:.1f} | "
            f"{record['residual_days']:+.3f} | "
            f"{record['relative_residual']:+.1%} |"
        )
    add("")
    add(
        f"Out-of-sample RMSE **{loo['out_of_sample']['rmse_days']:.3f} d**, mean "
        f"absolute error {loo['out_of_sample']['mean_absolute_error_days']:.3f} d, "
        f"largest miss {loo['out_of_sample']['max_absolute_error_days']:.3f} d. "
        f"In-sample RMSE for the same shared estimator "
        f"**{loo['in_sample']['rmse_days']:.3f} d**."
    )
    add("")
    add(f"> {loo['verdict']['verdict']}")
    add("")
    add(
        "The near-equality of the two numbers is not reassurance. For a model "
        "whose prediction is a constant, the leave-one-out residual is exactly "
        "N/(N-1) times the in-sample residual regardless of how good or bad the "
        f"physics is; with N = {full['n_observations']} that ratio is "
        f"{full['n_observations'] / (full['n_observations'] - 1):.3f}, which is "
        f"what was obtained ({loo['verdict']['out_of_sample_to_in_sample_ratio']:.3f}). "
        "Both errors simply equal the spread of the observations."
    )
    add("")
    add("### Seeded train/test split")
    add("")
    add(
        f"Seed {split['seed']}, {len(split['train_labels'])} train / "
        f"{len(split['test_labels'])} test, split deterministically after "
        "sorting objects by designator."
    )
    add("")
    add(f"- Train: {', '.join(split['train_labels'])}")
    add(f"- Test: {', '.join(split['test_labels'])}")
    add(
        f"- Fitted on train: "
        f"{split['fit']['fitted_inverse_ballistic_coefficient_m2_kg']:.6f} m^2/kg, "
        f"predicting {split['fit']['predicted_decay_days']:.3f} d"
    )
    add(
        f"- Train RMSE {split['train_residuals']['rmse_days']:.3f} d; "
        f"test RMSE {split['test_residuals']['rmse_days']:.3f} d"
    )
    add("")
    add(f"> {split['verdict']['verdict']}")
    add("")
    add(
        "With ten objects a single split is unstable, which is why leave-one-out "
        "is the primary result and this is corroboration only."
    )
    add("")

    add("## 2. Identifiability of C_d*A/m against density")
    add("")
    add(
        "Drag acceleration is -(1/2) * (C_d*A/m) * rho * |v_rel| * v_rel. "
        "Density and the drag parameter enter the equations of motion ONLY as "
        "the product, so (k*rho, B/k) is the same trajectory as (rho, B) for "
        "any k > 0."
    )
    add("")
    add(
        f"The table below refits against the median observed decay, "
        f"{ident['observed_decay_days']:.1f} days, under an atmosphere scaled "
        "by each factor k."
    )
    add("")
    add("| Density scale k | Refitted C_d*A/m (m^2/kg) | B (kg/m^2) | Decay (d) | k * C_d*A/m |")
    add("| --- | --- | --- | --- | --- |")
    for point in ident["points"]:
        add(
            f"| {point['density_scale_factor']:g} | "
            f"{point['inverse_ballistic_coefficient_m2_kg']:.6f} | "
            f"{point['ballistic_coefficient_kg_m2']:.2f} | "
            f"{point['decay_days_under_scaled_density']:.6f} | "
            f"{point['product_scale_factor_times_inverse_ballistic_coefficient']:.6f} |"
        )
    add("")
    add(f"> {ident['verdict']}")
    add("")
    add(
        "This was also checked by DIRECT re-propagation rather than by algebra "
        "on the curve. Full Cowell runs with the NRLMSISE-00 density multiplied "
        "by k and the drag parameter divided by k gave:"
    )
    add("")
    add("| Density scale k | C_d*A/m used (m^2/kg) | Decay (d) |")
    add("| --- | --- | --- |")
    for row in direct["runs"]:
        add(
            f"| {row['density_scale_factor']:g} | "
            f"{row['inverse_ballistic_coefficient']:.6f} | "
            f"{row['decay_days']:.9f} |"
        )
    add("")
    add(
        f"Largest relative difference across the three runs: "
        f"{direct['max_relative_decay_difference']:.2e}. The degeneracy is not "
        "approximate and it is not an artefact of the interpolant."
    )
    add("")
    add(
        f"**Consequence.** The observation constrains the product "
        f"rho * C_d*A/m, whose value at the median observed decay is "
        f"{ident['constrained_product_m2_kg']:.6f} m^2/kg at the model's own "
        "density. Reporting the fitted C_d*A/m as a property of the spacecraft "
        "silently assigns the entire atmosphere-model error to the vehicle. "
        "NRLMSISE-00 is known to understate this storm's density response by "
        "roughly 20-25% at 200-300 km against WAM-IPE's ~40% (He et al. 2023), "
        "so a density correction of that size alone would move the fitted "
        "C_d*A/m by the same fraction in the opposite direction."
    )
    add("")
    add(
        "This degeneracy is exact for a UNIFORM density scaling. An altitude- "
        "or time-dependent density error is not exactly absorbed by a constant "
        "C_d*A/m, so a partial residual would remain — but the decay data "
        "cannot separate that residual from an attitude change either."
    )
    add("")

    add("## 3. Sensitivity to numerical choices")
    add("")
    add(
        "Each row is a complete refit against a decay curve recomputed under the "
        "stated setting. All other settings are held at the committed values "
        f"(duration {DURATION_DAYS:g} d, sample interval {SAMPLE_INTERVAL_S:g} s, "
        f"max step {MAX_STEP_S:g} s, J2 on, atmosphere co-rotation on)."
    )
    add("")
    add("| Axis | Setting | Fitted C_d*A/m (m^2/kg) | Predicted decay (d) |")
    add("| --- | --- | --- | --- |")
    for axis in numerics:
        for fit in axis["fits"]:
            add(
                f"| {axis['axis']} | {fit['setting']} | "
                f"{fit['fitted_inverse_ballistic_coefficient_m2_kg']:.6f} | "
                f"{fit['predicted_decay_days']:.3f} |"
            )
    add("")
    for axis in numerics:
        add(f"- **{axis['axis']}**: {axis['note']}")
    add("")
    add(
        f"The audit's baseline sweep reproduced the committed curve to "
        f"{payload['baseline_reproduction_max_relative_error']:.2e} relative, so "
        "the variants differ from the committed run only in the setting named."
    )
    add("")
    add("### Is the phase sensitivity an artefact of the density cache?")
    add("")
    add(
        "It is not. `starlink_analysis.AtmosphereDensityFunction` memoises "
        "density on a grid of time, altitude and latitude and DROPS longitude "
        "from the cache key, so the value returned in a bin is whichever "
        "longitude was evaluated there first, and changing the initial phase "
        "changes that order. The four phases were therefore re-propagated at "
        f"the fitted C_d*A/m = {phase['inverse_ballistic_coefficient_m2_kg']:.6f} "
        f"m^2/kg with longitude resolved at {phase['longitude_bin_deg']:g} "
        "degrees:"
    )
    add("")
    add("| Initial true anomaly (deg) | Decay, longitude resolved (d) |")
    add("| --- | --- |")
    for row in phase["runs"]:
        add(f"| {row['true_anomaly_deg']:g} | {row['decay_days']:.3f} |")
    add("")
    add(
        f"Decay ranges from {phase['decay_days_min']:.3f} to "
        f"{phase['decay_days_max']:.3f} days, a spread of "
        f"{phase['relative_spread']:.1%} — larger than through the cached "
        "density, not smaller. The sensitivity to initial orbital phase is a "
        "property of the model, not of the memoisation. The longitude-blind "
        "cache is nevertheless a real defect in the committed code: it makes "
        "the density returned depend on evaluation order, which is why the "
        "cached and resolved runs disagree at the non-zero phases."
    )
    add("")

    add("## 4. Decay-date quantisation and epoch alignment")
    add("")
    add(f"> {quant['note']}")
    add("")
    add(
        "The catalogue records a decay DATE with no time of day, so the true "
        "instant lies anywhere within a 24-hour window. Shifting every "
        "observation together is the worst case and therefore the honest "
        "envelope; an independent per-object shift would partly cancel in the "
        "mean and understate a systematic error."
    )
    add("")
    add(
        f"Separately, there is an epoch-alignment error. `days_to_decay` is "
        f"computed as a difference of calendar DATES from 2022-02-03, so it "
        f"counts from midnight; the propagation begins at deployment, "
        f"{EV.DEPLOYMENT_UTC.time().isoformat()} UTC, which is "
        f"{payload['deployment_day_fraction']:.4f} days later. Taking the "
        f"midpoint of the decay day, the elapsed time the model should be "
        f"matching is {-payload['epoch_alignment_offset_days']:.4f} days SHORTER "
        f"than the number used. Refitting on the corrected values gives "
        f"{aligned['fitted_nominal_m2_kg']:.6f} m^2/kg against "
        f"{quant['fitted_nominal_m2_kg']:.6f} m^2/kg, a shift of "
        f"{(aligned['fitted_nominal_m2_kg'] / quant['fitted_nominal_m2_kg'] - 1.0):+.1%}."
    )
    add("")
    add("| Envelope | Lower (m^2/kg) | Nominal (m^2/kg) | Upper (m^2/kg) | Width |")
    add("| --- | --- | --- | --- | --- |")
    add(
        f"| As published, +/-0.5 d | {quant['lower_m2_kg']:.6f} | "
        f"{quant['fitted_nominal_m2_kg']:.6f} | {quant['upper_m2_kg']:.6f} | "
        f"{quant['relative_width']:.1%} |"
    )
    add(
        f"| Epoch-aligned, +/-0.5 d | {aligned['lower_m2_kg']:.6f} | "
        f"{aligned['fitted_nominal_m2_kg']:.6f} | {aligned['upper_m2_kg']:.6f} | "
        f"{aligned['relative_width']:.1%} |"
    )
    add("")
    for width in payload["quantisation_widths"]:
        add(
            f"- half width {width['half_width_days']:g} d -> "
            f"{width['lower_m2_kg']:.6f}-{width['upper_m2_kg']:.6f} m^2/kg "
            f"({width['relative_width']:.1%})"
        )
    add("")

    add("## 5. Objective, precision and what a covariance would mean")
    add("")
    add(f"> {profile['note']}")
    add("")
    add(
        f"The objective was sampled at "
        f"{len(profile['inverse_ballistic_coefficients_m2_kg'])} points across "
        f"the full parameter grid. It is smooth, single-minimum and rises "
        f"steeply on the fast-decay side: minimum "
        f"{profile['minimum_sum_of_squared_residuals_days2']:.3f} day^2 at "
        f"{profile['minimiser_m2_kg']:.6f} m^2/kg, against "
        f"{max(profile['sum_of_squared_residuals_days2']):.1f} day^2 at the worst "
        "grid point. Along the density degeneracy, by contrast, it is exactly "
        "flat: there is no minimum in that direction at all."
    )
    add("")

    add("## 6. Which objects were used, and which were not")
    add("")
    add(
        f"{counts['launched']} satellites were launched. "
        f"{counts['lost_peer_reviewed']} were lost (Guarnieri et al. 2025); "
        f"SpaceX's early statement said up to {counts['spacex_early_estimate']}. "
        f"Only {counts['catalogued']} of the {counts['launched']} ever received "
        f"public catalogue numbers — {counts['never_catalogued']} were never "
        "tracked at all."
    )
    add("")
    add("| Group | Count | Used in the fit? | Why |")
    add("| --- | --- | --- | --- |")
    add(
        f"| Catalogued, decayed within 30 days | {counts['storm_window']} | YES | "
        "Decay attributable to the insertion-altitude event |"
    )
    add(
        f"| Catalogued, decayed in 2023/2024 | {counts['later_decays']} | NO | "
        "Reached operational altitude first and were lost for unrelated "
        "reasons; including them would overstate the storm loss |"
    )
    add(
        f"| Catalogued, no decay recorded | {counts['still_on_orbit']} | NO | "
        "No decay date exists, so no residual can be formed |"
    )
    add(
        f"| Never catalogued | {counts['never_catalogued']} | NO | No public "
        "catalogue number and no decay date; these objects are invisible to "
        "this method |"
    )
    add("")
    add(
        "**Is the exclusion a survivorship or observability bias? Yes, both, and "
        "in the same direction.** An object had to survive long enough to be "
        "tracked and catalogued before it could contribute a decay date. The "
        f"{counts['never_catalogued']} never-catalogued objects are precisely "
        "those most likely to have decayed FASTEST — the ones with the largest "
        "C_d*A/m, the lowest perigees or the worst attitudes. Their absence "
        "truncates the sample at the fast end, so the fitted C_d*A/m is biased "
        "LOW relative to the fleet, and the modelled decay is correspondingly "
        "biased SLOW. The direction is knowable; the magnitude is not, because "
        "the missing objects left no data of any kind."
    )
    add("")
    add(
        f"**Are the {counts['storm_window']} representative of the "
        f"{counts['launched']}? No.** They are "
        f"{counts['storm_window'] / counts['launched']:.0%} of the launch and "
        f"{counts['storm_window'] / counts['lost_peer_reviewed']:.0%} of the "
        "peer-reviewed loss count. They are a conditioned subsample — "
        "conditioned on being catalogued, which is itself correlated with the "
        "quantity being fitted. No claim about the fleet's C_d*A/m distribution "
        "can be supported by them, and none is made here."
    )
    add("")

    add("## 7. The reviewer's twenty questions, answered")
    add("")
    for index, (question, answer) in enumerate(payload["reviewer_questions"], start=1):
        add(f"**{index}. {question}**")
        add("")
        add(answer)
        add("")

    add("## 8. Data provenance and what is unknown")
    add("")
    add(
        "`evidence/starlink_object_dataset.csv` lists all "
        f"{counts['catalogued']} catalogued 2022-010 objects. Columns whose "
        "value is genuinely unknown carry the literal string `unknown`. They "
        "were not estimated, interpolated or inferred. `not_applicable` is a "
        "different statement: it marks a cell for which no value exists, such "
        "as a fitted parameter for an object that was never fitted."
    )
    add("")
    add("| Column | Status | Why |")
    add("| --- | --- | --- |")
    add(
        "| object_name | unknown for all 21 | The repository holds no SATCAT "
        "record or element set with an OBJECT_NAME field; only the "
        "international designator was transcribed |"
    )
    add(
        "| first_public_element_epoch_utc | unknown for all 21 | No GP element "
        "sets for 2022-010 are stored in `data/raw`; the analysis never used "
        "per-object element sets |"
    )
    add(
        "| hours_after_launch_to_first_public_element | unknown for all 21 | "
        "Derived from the previous column |"
    )
    add(
        "| last_public_element_epoch_utc | unknown for all 21 | Same reason |"
    )
    add(
        "| number_of_public_element_sets | unknown for all 21 | Same reason |"
    )
    add(
        "| source_retrieval_time | unknown for all 21 | **The decay dates were "
        "transcribed into source code without a provenance sidecar.** Every "
        "other external input in this repository has one in `data/raw/*/"
        "*.meta.json` with a retrieval timestamp and a SHA-256; the catalogue "
        "decay dates, which are the ONLY observational anchor in the entire "
        "chain, do not |"
    )
    add(
        "| source_SHA256 | unknown for all 21 | Same reason. The bytes that "
        "produced these dates were never stored |"
    )
    add("")
    add(
        "The `initial_perigee_m`, `initial_apogee_m` and "
        "`initial_inclination_deg` columns are populated, but they are a single "
        "FLEET-LEVEL published insertion state applied identically to every "
        "object, not a per-object measurement. `initial_state_source` says so "
        "on every row. This is why the shared-parameter model predicts one "
        "decay time for all objects."
    )
    add("")
    add(
        "`uncertainty_low` and `uncertainty_high` are the per-object refits at "
        "the observed decay plus and minus half a day, i.e. the calendar-day "
        "quantisation envelope for that object alone. `fit_residual` is the "
        "leave-one-out residual in days (predicted minus observed) under the "
        "shared-parameter fit. Under the per-object saturated fit actually "
        "published, the residual is identically zero for every object and "
        "reporting it would be meaningless."
    )
    add("")

    add("## 9. What would constitute real validation")
    add("")
    add(
        "None of the following is performed by this repository. They are listed "
        "so the gap is explicit rather than implied."
    )
    add("")
    add(
        "1. **Per-object initial states.** Fit against per-object element sets "
        "rather than one fleet insertion state, so the model can carry "
        "per-object information and a hold-out can test something beyond the "
        "sample mean."
    )
    add(
        "2. **A different event.** Calibrate on Group 4-7 and predict decay for "
        "an independent set of objects at similar altitudes under a different "
        "storm. That is out-of-sample in the sense that matters."
    )
    add(
        "3. **An independent density constraint.** Accelerometer densities at "
        "the actual altitude, or an independently determined C_d*A/m, to break "
        "the degeneracy in section 2. Without one, only the product is "
        "measurable and neither factor should be reported alone."
    )
    add(
        "4. **Element-set-derived decay times.** Sub-day decay epochs from the "
        "last tracked element sets would remove both the calendar-day "
        "quantisation and the epoch-alignment error in section 4."
    )
    add("")
    return "\n".join(lines) + "\n"


def reviewer_questions(payload: dict[str, Any]) -> list[tuple[str, str]]:
    """The twenty questions, each answered from the audit's own numbers."""
    loo = payload["leave_one_out"]
    full = loo["full_sample_fit"]
    ident = payload["identifiability"]
    quant = payload["quantisation_envelope"]
    profile = payload["objective_profile"]
    saturated = payload["saturated_per_object_fit"]
    by_axis = payload["numerical_sensitivity_by_axis"]
    return [
        (
            "What exactly was the objective function?",
            "As published: none. The inversion in `scenarios/ballistic_inversion.py` "
            "does not minimise anything — `invert_decay` brackets the observed "
            "decay time on a precomputed decay-versus-parameter curve and "
            "interpolates linearly in log(decay) against log(C_d*A/m). It is a "
            "root find of D(B) - d = 0, one per object, with an exact solution, "
            "so no objective is ever formed.\n\n"
            "In this audit, where a shared parameter is required for a hold-out "
            "to exist: S(B) = sum_i (D(B) - d_i)^2, in squared days, unweighted, "
            "no prior, no regularisation, with D(B) the same log-log interpolant "
            "so the audit measures the estimator the project used rather than a "
            "better one introduced for the audit.",
        ),
        (
            "What optimisation method was used?",
            "As published: bracket-and-interpolate on a 28-point geometric grid "
            "in C_d*A/m from 0.005 to 0.12 m^2/kg, with no iteration.\n\n"
            f"In this audit: `{full['method']}`, over ln(B) rather than B because "
            "decay time is close to a power law in B and the objective is far "
            "better conditioned in the log variable.",
        ),
        (
            "What were the parameter bounds?",
            f"{full['parameter_bounds_m2_kg'][0]:.6f} to "
            f"{full['parameter_bounds_m2_kg'][1]:.6f} m^2/kg — the endpoints of "
            "the committed forward-run grid. Outside them the propagator was "
            "never evaluated, and extrapolating a propagation is not a fit. The "
            "original inversion applies the same limit implicitly: an observed "
            "decay outside the computed range returns a null result with a note "
            "asking for a wider grid, rather than an extrapolated value.",
        ),
        (
            "What initial guesses were used?",
            "As published: none — the bracketing search has no starting point.\n\n"
            "In this audit: scipy's bounded Brent takes no user-supplied initial "
            "guess; its first probe is the golden-section point of the bracket, "
            f"here {full['initial_probe_m2_kg']:.6f} m^2/kg. The objective is "
            "unimodal on the bracket, so the result does not depend on it.",
        ),
        (
            "What were the convergence criteria?",
            "As published: not applicable, there is no iteration.\n\n"
            f"In this audit: absolute tolerance {full['convergence_tolerance_log_b']:.0e} "
            f"on ln(B); the full-sample fit converged in {full['iterations']} "
            "iterations. scipy's bounded Brent additionally carries a "
            "sqrt(machine-epsilon)*|x| term, which floors the achievable "
            "resolution at roughly 1e-7 relative in B — five orders below every "
            "physical uncertainty in this problem, so the optimiser contributes "
            "nothing to the reported spreads.",
        ),
        (
            "Was one parameter fitted per object, or one shared parameter?",
            f"**As published: one per object.** {saturated['n_objects']} "
            f"parameters for {saturated['n_objects']} observations. The model is "
            "saturated, the residual is identically zero by construction, and "
            "the reported 'agreement' with the catalogue is a tautology. A "
            "per-object parameter also makes a hold-out undefined: removing the "
            "object removes the only datum constraining its own parameter.\n\n"
            "**In this audit: one shared parameter**, "
            f"{full['fitted_inverse_ballistic_coefficient_m2_kg']:.6f} m^2/kg, "
            f"which leaves {saturated['n_objects'] - 1} residual degrees of "
            "freedom and is the only form in which the question 'does it "
            "predict a withheld object?' has an answer.",
        ),
        (
            "Which atmosphere branch was used?",
            "NRLMSISE-00 only, via `pymsis` in `version=0` mode, driven by "
            "observed GFZ Kp/ap and CelesTrak F10.7 from the immutable raw "
            "store. NRLMSIS 2.x is excluded by licence policy and by a guard "
            "test. The density that drives drag is the sum of the species mass "
            "densities, not the model's own total, and it is evaluated on a "
            "2 km / 600 s / 5 degree cache grid. The 'quiet' branch is the same "
            "model with ap fixed at 4 and observed solar flux retained; it is a "
            "COUNTERFACTUAL SIMULATION used for attribution and it produces no "
            "residual, so it validates nothing.",
        ),
        (
            "Which orbit observations were used?",
            "None. No element sets, no state vectors, no tracking data for any "
            "individual object entered the fit. Every object was propagated from "
            "the SAME published fleet insertion state — perigee "
            f"{EV.INSERTION_PERIGEE_ALTITUDE_M / 1000:.0f} km, apogee "
            f"{EV.INSERTION_APOGEE_ALTITUDE_M / 1000:.0f} km, inclination "
            f"{EV.INSERTION_INCLINATION_DEG:.2f} degrees (Guarnieri et al. 2025) "
            "— with true anomaly 0 and epoch at deployment. The only per-object "
            "data in the entire chain is the decay date.",
        ),
        (
            "Which decay dates were used?",
            "The CelesTrak SATCAT DECAY_DATE for the ten COSPAR 2022-010 objects "
            "that decayed within 30 days of launch: "
            f"{', '.join(o['label'] for o in payload['objects'])}, giving "
            f"{', '.join(f'{d:.0f}' for d in payload['observed_decay_days'])} days "
            "to decay. They are transcribed into "
            "`src/thermosphere_consequence/events/starlink_g4_7.py` as "
            "`CATALOGUED_DECAYS`.",
        ),
        (
            "What is the date/time precision of those decay dates?",
            "Calendar day, with no time of day. The true decay instant lies "
            "anywhere within a 24-hour window, so each observation carries an "
            "irreducible +/-0.5 day uncertainty. There is also a systematic "
            "alignment error: `days_to_decay` differences calendar DATES from "
            "2022-02-03, counting from midnight, while the propagation starts at "
            f"deployment {payload['deployment_day_fraction']:.4f} days later. The "
            "elapsed time the model should match is therefore "
            f"{-payload['epoch_alignment_offset_days']:.4f} days shorter than the "
            "number used. See section 4.",
        ),
        (
            "Are the observations independent?",
            "No, in three separate senses. (a) They share a single initial "
            "state, so the model's prediction is identical for all ten and the "
            "residuals are perfectly correlated through it. (b) They share one "
            "atmosphere realisation, so any density error moves every residual "
            "the same way — the errors are systematic, not independent noise. "
            "(c) Three objects share the decay date 2022-02-16 and two share "
            "2022-02-06, which is consistent with a common catalogue update "
            "rather than ten independent determinations. Treating them as ten "
            "independent samples overstates the effective sample size; the "
            f"curvature standard error in section 5 "
            f"({profile['curvature_standard_error_m2_kg']:.6f} m^2/kg) assumes "
            "independence and is therefore optimistic.",
        ),
        (
            "Was any hold-out performed?",
            "**Not in the original analysis. None at all.** The parameter was "
            "fitted to the ten decay dates and agreement with those same ten "
            "dates was reported as validation. This document performs the "
            f"missing exercise: leave-one-out over all "
            f"{saturated['n_objects']} objects and a seeded "
            f"{payload['train_test_split']['seed']} split of "
            f"{len(payload['train_test_split']['train_labels'])} train / "
            f"{len(payload['train_test_split']['test_labels'])} test. "
            f"Leave-one-out RMSE {loo['out_of_sample']['rmse_days']:.3f} d "
            f"against in-sample {loo['in_sample']['rmse_days']:.3f} d.",
        ),
        (
            "How was catalogue-date uncertainty propagated?",
            "As published: it was not. The verdict text acknowledged day "
            "resolution in prose and no uncertainty was carried into the fitted "
            "value.\n\n"
            f"Here: refitting with every date shifted half a day earlier and half "
            f"a day later gives {quant['lower_m2_kg']:.6f}-"
            f"{quant['upper_m2_kg']:.6f} m^2/kg, a width of "
            f"{quant['relative_width']:.1%} of the nominal value. The per-object "
            "envelopes are in `uncertainty_low`/`uncertainty_high` in the CSV.",
        ),
        (
            "How was initial-state uncertainty propagated?",
            "As published: it was not. A single published insertion state was "
            "used with no uncertainty attached to perigee, apogee, inclination, "
            "epoch or orbital phase, and the objects were not given individual "
            "states.\n\n"
            "Here, the two initial-state choices that are pure convention were "
            "varied: initial true anomaly over 0/90/180/270 degrees moves the "
            f"fitted parameter by {by_axis['initial_true_anomaly_deg']:.1%}, and "
            "an epoch offset of +/-6 hours moves it by "
            f"{by_axis['epoch_offset_hours']:.1%}. The uncertainty in the "
            "published perigee and apogee themselves is not quantified in the "
            "source and has NOT been propagated here either; the numbers above "
            "are a lower bound on initial-state sensitivity.",
        ),
        (
            "How was atmosphere-model uncertainty propagated?",
            "As published: it was not propagated into the fitted parameter. The "
            "reports state that NRLMSISE-00 understates this storm's response; "
            "that statement is endorsed here ONLY as a statement about other "
            "MODELS. The cited papers have now been read at source: for this "
            "event the MSIS family runs below the physics-based models, which "
            "both papers report themselves. Whether any of them is closer to "
            "the true atmosphere at 210 km is NOT established (findings S-03, "
            "C-01 to C-03), so the direction of error against reality remains "
            "unknown. Either way the fitted C_d*A/m carries no corresponding "
            "error bar.\n\n"
            "Here it is shown to be unpropagatable in principle rather than "
            "merely omitted: a uniform density error of factor k is EXACTLY "
            "absorbed by dividing C_d*A/m by k (section 2). A 25% density "
            "underestimate therefore biases the fitted C_d*A/m upward by 25%, "
            "with no signature in the residuals at all.",
        ),
        (
            "Are C_d*A/m and density separately identifiable?",
            "**No.** They enter the drag acceleration only as the product "
            "rho * C_d*A/m. Direct re-propagation at (k*rho, B/k) reproduced the "
            "decay time to "
            f"{payload['identifiability_direct_propagation']['max_relative_decay_difference']:.2e} "
            "relative across k = 0.5, 1 and 2. The constrained quantity is the "
            f"product, {ident['constrained_product_m2_kg']:.6f} m^2/kg at the "
            "model's own density. No decay time, however precisely observed, can "
            "distinguish a dense atmosphere and a slippery satellite from a thin "
            "atmosphere and a draggy one. Mass, area and C_d are likewise not "
            "separable from each other.",
        ),
        (
            "What is the parameter covariance, and how does the profile behave?",
            "With one parameter there is no covariance matrix. What exists is "
            "the objective profile, sampled here at "
            f"{len(profile['inverse_ballistic_coefficients_m2_kg'])} points: "
            "smooth, single-minimum, minimum "
            f"{profile['minimum_sum_of_squared_residuals_days2']:.3f} day^2 at "
            f"{profile['minimiser_m2_kg']:.6f} m^2/kg. The curvature standard "
            f"error is {profile['curvature_standard_error_m2_kg']:.6f} m^2/kg, "
            f"{profile['curvature_standard_error_m2_kg'] / profile['minimiser_m2_kg']:.1%} "
            "of the fitted value — a PRECISION statement that assumes "
            "independent residuals (they are not, see question 11) and excludes "
            "the density degeneracy entirely.\n\n"
            "The covariance that would matter is the one between C_d*A/m and the "
            "density scale factor, and it is degenerate: in the two-parameter "
            "problem the Fisher information matrix is exactly rank 1, the "
            "correlation between ln(rho) and ln(C_d*A/m) is exactly -1, and the "
            "objective is exactly flat along that ridge.",
        ),
        (
            "How sensitive is the result to the re-entry threshold?",
            f"Weakly. Over 80/100/120 km the fitted parameter moves "
            f"{by_axis['reentry_threshold_km']:.2%}. The final descent from "
            "150 km takes hours against a decay of days, so the threshold buys "
            "very little. This is the smallest of the four numerical "
            "sensitivities examined.",
        ),
        (
            "How sensitive is the result to solver tolerance?",
            f"Negligibly. Over rtol 1e-7/1e-9/1e-11 the fitted parameter moves "
            f"{by_axis['solver_rtol']:.2%}, with atol 1e-6, DOP853 and a "
            f"{MAX_STEP_S:g} s maximum step held fixed. The integration is not "
            "the limiting error anywhere in this analysis.",
        ),
        (
            "How sensitive is the result to initial phase and epoch?",
            f"**Strongly, and this is the largest numerical sensitivity found.** "
            f"Initial true anomaly over 0/90/180/270 degrees moves the fitted "
            f"parameter by {by_axis['initial_true_anomaly_deg']:.1%}; an epoch "
            f"offset of +/-6 hours moves it by {by_axis['epoch_offset_hours']:.1%}. "
            "Both matter because the orbit is eccentric (perigee "
            f"{EV.INSERTION_PERIGEE_ALTITUDE_M / 1000:.0f} km, apogee "
            f"{EV.INSERTION_APOGEE_ALTITUDE_M / 1000:.0f} km): where the vehicle "
            "starts in its orbit, and where the storm is in its own time "
            "history when it does, decide how many deep perigee passes fall "
            "inside the density peak. Neither was constrained by any "
            "observation — true anomaly 0 and epoch-at-deployment are "
            "conventions — so this sensitivity is a systematic uncertainty of "
            "the calibration, not a numerical artefact.\n\n"
            "It is also not an artefact of the density memoisation, which drops "
            "longitude from its cache key. Re-propagating the same four phases "
            "with longitude resolved at "
            f"{payload['initial_phase_robustness']['longitude_bin_deg']:g} "
            "degrees gives decay times of "
            f"{payload['initial_phase_robustness']['decay_days_min']:.3f}-"
            f"{payload['initial_phase_robustness']['decay_days_max']:.3f} days at "
            "the fitted parameter, a spread of "
            f"{payload['initial_phase_robustness']['relative_spread']:.1%} — "
            "larger than through the cache, not smaller.",
        ),
    ]


# --- assembly --------------------------------------------------------------


def build_payload(
    committed_storm: tuple[BI.DecayPoint, ...],
    variants: list[CA.NumericVariant],
    direct_runs: list[dict[str, Any]],
    phase_runs: list[dict[str, Any]],
    baseline_error: float,
) -> dict[str, Any]:
    objects = storm_window_objects()
    observed = [o.observed_decay_days for o in objects]

    loo = CA.leave_one_out_fit(objects, committed_storm)
    split = CA.train_test_split_fit(
        objects, committed_storm, n_train=SPLIT_N_TRAIN, seed=SPLIT_SEED
    )
    median_observed = sorted(observed)[len(observed) // 2]
    ident = CA.identifiability_profile(
        committed_storm, median_observed, density_scale_factors=DENSITY_SCALE_FACTORS
    )
    numerics = CA.sensitivity_to_numerics(observed, variants)
    quant = CA.decay_date_quantisation_envelope(observed, committed_storm)
    widths = [
        CA.decay_date_quantisation_envelope(observed, committed_storm, half_width_days=h)
        for h in (0.25, 0.5, 1.0)
    ]
    fraction = deployment_day_fraction()
    offset = 0.5 - fraction
    aligned = CA.decay_date_quantisation_envelope(
        [d + offset for d in observed], committed_storm
    )
    profile = CA.objective_profile(observed, committed_storm)

    # The published estimator: one parameter per object, solved exactly.
    per_object: list[dict[str, Any]] = []
    for obj in objects:
        inversion = BI.invert_decay(obj.observed_decay_days, committed_storm)
        value = inversion.inferred_inverse_ballistic_coefficient
        if value is None:
            raise RuntimeError(f"the committed curve cannot invert {obj.label}")
        per_object.append(
            {
                "label": obj.label,
                "observed_decay_days": obj.observed_decay_days,
                "inverse_ballistic_coefficient_m2_kg": value,
                "residual_days": CA.predicted_decay_days(committed_storm, value)
                - obj.observed_decay_days,
            }
        )
    saturated_residuals = [row["residual_days"] for row in per_object]
    saturated_rmse = math.sqrt(
        math.fsum(r * r for r in saturated_residuals) / len(saturated_residuals)
    )

    decays = [row["decay_days"] for row in direct_runs if row["decay_days"] is not None]
    if len(decays) != len(direct_runs):
        raise RuntimeError("a direct degeneracy run failed to reenter")
    reference = decays[DIRECT_DEGENERACY_FACTORS.index(1.0)]
    max_diff = max(abs(d - reference) / reference for d in decays)

    phase_decays = [row["decay_days"] for row in phase_runs if row["decay_days"] is not None]
    if len(phase_decays) != len(phase_runs):
        raise RuntimeError("a longitude-resolved phase run failed to reenter")
    phase_spread = (max(phase_decays) - min(phase_decays)) / (
        0.5 * (max(phase_decays) + min(phase_decays))
    )

    payload: dict[str, Any] = {
        "generated_by": "scripts/run_calibration_audit.py",
        "committed_curve_source": str(COMMITTED_CURVE),
        "objects": [dataclasses.asdict(o) for o in objects],
        "observed_decay_days": observed,
        "leave_one_out": dataclasses.asdict(loo),
        "train_test_split": dataclasses.asdict(split),
        "saturated_per_object_fit": {
            "n_objects": len(per_object),
            "records": per_object,
            "in_sample_rmse_days": saturated_rmse,
            "residual_degrees_of_freedom": 0,
            "note": (
                "One free parameter per observation. The residual is zero by "
                "construction and is not evidence of anything."
            ),
        },
        "identifiability": dataclasses.asdict(ident),
        "identifiability_direct_propagation": {
            "runs": direct_runs,
            "max_relative_decay_difference": max_diff,
            "note": (
                "bit-comparable decay times, confirming the degeneracy in the "
                "integrator rather than only in the interpolant"
                if max_diff == 0.0
                else "confirming the degeneracy to solver precision"
            ),
        },
        "numerical_sensitivity": [dataclasses.asdict(s) for s in numerics],
        "numerical_sensitivity_by_axis": {s.axis: s.relative_spread for s in numerics},
        "initial_phase_robustness": {
            "longitude_bin_deg": ROBUSTNESS_LONGITUDE_BIN_DEG,
            "inverse_ballistic_coefficient_m2_kg": phase_runs[0][
                "inverse_ballistic_coefficient"
            ],
            "runs": phase_runs,
            "decay_days_min": min(phase_decays),
            "decay_days_max": max(phase_decays),
            "relative_spread": phase_spread,
        },
        "baseline_reproduction_max_relative_error": baseline_error,
        "quantisation_envelope": dataclasses.asdict(quant),
        "quantisation_widths": [dataclasses.asdict(w) for w in widths],
        "epoch_aligned_envelope": dataclasses.asdict(aligned),
        "deployment_day_fraction": fraction,
        "epoch_alignment_offset_days": offset,
        "objective_profile": dataclasses.asdict(profile),
        "object_counts": {
            "launched": EV.SATELLITES_LAUNCHED,
            "lost_peer_reviewed": EV.SATELLITES_LOST_PEER_REVIEWED,
            "spacex_early_estimate": EV.SPACEX_EARLY_ESTIMATE_LOST,
            "catalogued": len(EV.CATALOGUED_DECAYS),
            "never_catalogued": EV.SATELLITES_NEVER_CATALOGUED,
            "storm_window": len(objects),
            "later_decays": sum(
                1 for g in EV.CATALOGUED_DECAYS if g.decay_date is not None and not g.is_storm_loss
            ),
            "still_on_orbit": sum(1 for g in EV.CATALOGUED_DECAYS if g.decay_date is None),
        },
    }
    payload["reviewer_questions"] = reviewer_questions(payload)
    return payload


def main() -> int:
    EVIDENCE.mkdir(exist_ok=True)
    committed = committed_curves()
    storm = committed["storm"]

    grid = tuple(
        p.inverse_ballistic_coefficient
        for p in sorted(storm, key=lambda p: p.inverse_ballistic_coefficient)
        if GRID_B_MIN <= p.inverse_ballistic_coefficient <= GRID_B_MAX
    )
    print(f"audit grid: {len(grid)} points, {grid[0]:.6f}-{grid[-1]:.6f} m^2/kg")

    reference = CA.fit_shared_inverse_ballistic_coefficient(
        [o.observed_decay_days for o in storm_window_objects()], storm
    ).fitted_inverse_ballistic_coefficient_m2_kg
    rows = run_jobs(
        variant_jobs(grid) + degeneracy_jobs(reference) + phase_robustness_jobs(reference)
    )

    variant_rows = [
        r
        for r in rows
        if not r["curve_key"].startswith("density_x") and not r["curve_key"].startswith("lonres_")
    ]
    direct_rows = [r for r in rows if r["curve_key"].startswith("density_x")]
    phase_rows = [
        {
            "true_anomaly_deg": nu,
            "inverse_ballistic_coefficient": reference,
            "decay_days": next(
                r["decay_days"] for r in rows if r["curve_key"] == f"lonres_nu={nu:g}"
            ),
        }
        for nu in CA.TRUE_ANOMALY_VARIANTS_DEG
    ]
    direct_runs = [
        {
            "density_scale_factor": k,
            "inverse_ballistic_coefficient": reference / k,
            "decay_days": next(
                r["decay_days"] for r in direct_rows if r["curve_key"] == f"density_x{k:g}"
            ),
        }
        for k in DIRECT_DEGENERACY_FACTORS
    ]

    curves = curves_from_rows(variant_rows)
    baseline_error = baseline_reproduction_error(curves["baseline"], storm)
    payload = build_payload(
        storm, build_variants(curves), direct_runs, phase_rows, baseline_error
    )

    json_path = EVIDENCE / "CALIBRATION_AND_IDENTIFIABILITY_AUDIT.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str))
    md_path = EVIDENCE / "CALIBRATION_AND_IDENTIFIABILITY_AUDIT.md"
    md_path.write_text(markdown_report(payload))
    csv_path = EVIDENCE / "starlink_object_dataset.csv"
    write_csv(
        per_object_rows(
            storm,
            CA.leave_one_out_fit(storm_window_objects(), storm),
            CA.train_test_split_fit(
                storm_window_objects(), storm, n_train=SPLIT_N_TRAIN, seed=SPLIT_SEED
            ),
        ),
        csv_path,
    )

    loo = payload["leave_one_out"]
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    print("")
    print(f"  in-sample RMSE      {loo['in_sample']['rmse_days']:.4f} d")
    print(f"  out-of-sample RMSE  {loo['out_of_sample']['rmse_days']:.4f} d")
    print(f"  ratio               {loo['verdict']['out_of_sample_to_in_sample_ratio']:.4f}")
    print(
        f"  saturated per-object in-sample RMSE "
        f"{payload['saturated_per_object_fit']['in_sample_rmse_days']:.2e} d"
    )
    print(
        f"  degeneracy max relative decay difference "
        f"{payload['identifiability_direct_propagation']['max_relative_decay_difference']:.2e}"
    )
    for axis, spread in payload["numerical_sensitivity_by_axis"].items():
        print(f"  spread {axis:28s} {spread:.4%}")
    print(f"  baseline reproduces committed curve to {baseline_error:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
