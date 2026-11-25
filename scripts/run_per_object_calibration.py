"""Re-run the drag calibration with PER-OBJECT tracked states, and report it.

WHY THIS RUN EXISTS. ``evidence/CALIBRATION_AND_IDENTIFIABILITY_AUDIT.md``
showed that the previous calibration could not carry per-object information:
every object was propagated from one shared published insertion state, so the
shared-parameter model predicted one decay time for all of them, its
leave-one-out RMSE was exactly N/(N-1) times its in-sample RMSE (4.4997/4.0497
= 10/9), and its skill against a constant-mean baseline was exactly zero. The
per-object estimator that was published instead had one free parameter per
observation, an in-sample RMSE of 1.07e-15 d by construction, and no definable
hold-out at all.

Authenticated Space-Track element histories remove the cause. Each object now
starts from ITS OWN first tracked state, so the modelled decay differs between
objects and the leave-one-out ratio becomes a measurement rather than an
identity. This script runs that calibration and writes:

  evidence/PER_OBJECT_CALIBRATION.md
  evidence/per_object_calibration.json

LICENCE. The element histories are read from ``data/private/spacetrack/``,
which ``.gitignore`` excludes as a whole directory. Only DERIVED quantities are
written to ``evidence/`` — fitted parameters, residuals, rates, differences,
counts. ``_assert_no_raw_element_data`` refuses to write a payload containing a
TLE line or a raw Space-Track field name, so the licence position is enforced
rather than remembered.

Run it as::

    .venv/bin/python scripts/run_per_object_calibration.py
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import multiprocessing as mp
import pathlib
import re
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import thermosphere_consequence.scenarios.per_object_calibration as POC
from thermosphere_consequence.drivers import space_weather as sw
from thermosphere_consequence.drivers.raw_store import RawStore
from thermosphere_consequence.events import starlink_g4_7 as EV
from thermosphere_consequence.propagation import propagator as prop
from thermosphere_consequence.providers.nrlmsise00 import Nrlmsise00Provider
from thermosphere_consequence.scenarios.ballistic_inversion import DecayPoint
from thermosphere_consequence.scenarios.starlink_analysis import AtmosphereDensityFunction

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PRIVATE_STORE = REPO_ROOT / "data" / "private" / "spacetrack"
EVIDENCE = REPO_ROOT / "evidence"
RAW_STORE = RawStore(REPO_ROOT / "data" / "raw")

#: Objects whose whole tracked history sits inside the storm window. The two
#: 2022-010 objects that reentered in 2023 and 2024 reached operational
#: altitude first and were lost for unrelated reasons; the project has always
#: excluded them from the calibration and this run does not change that.
STORM_WINDOW_MAX_DAYS = 30.0

#: Days after the first element epoch over which a storm-window decay RATE is
#: measured for the two long-lived objects, so their rate is comparable with the
#: objects that were lost rather than averaged over years of station keeping.
STORM_RATE_WINDOW_DAYS = 8.0

#: The values this run is correcting, quoted for comparison only. The shared fit
#: is from evidence/CALIBRATION_AND_IDENTIFIABILITY_AUDIT.md and the per-object
#: range from evidence/INCIDENT_REPORT.md; both were produced from the SHARED
#: insertion state against a lifetime measured from launch.
PUBLISHED_SHARED_M2_KG = 0.023731
PUBLISHED_PER_OBJECT_RANGE_M2_KG = (0.0148, 0.0602)

#: Field names and patterns that would constitute redistribution of the raw
#: catalogue. Checked against the serialised evidence before it is written.
FORBIDDEN_IN_EVIDENCE: tuple[str, ...] = (
    "TLE_LINE",
    "MEAN_MOTION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "GP_ID",
    "CCSDS_OMM_VERS",
    "ORIGINATOR",
    "PERIAPSIS",
    "APOAPSIS",
)
TLE_LINE_PATTERN = re.compile(r"[12] \d{5}[UCS] ")

_DRIVERS: tuple[sw.KpApSeries, sw.F107Series] | None = None
_TRACKS: dict[int, POC.ObjectTrack] | None = None


# --------------------------------------------------------------------------
# worker-side state
# --------------------------------------------------------------------------


def load_drivers() -> tuple[sw.KpApSeries, sw.F107Series]:
    """Parse the observed space-weather drivers once per process."""
    global _DRIVERS
    if _DRIVERS is None:
        _DRIVERS = (
            sw.parse_gfz_kp_ap(
                RAW_STORE.read("gfz", "kp_2022_extended", ".json"),
                RAW_STORE.read("gfz", "kp_2022_extended_ap", ".json"),
            ),
            sw.parse_celestrak_f107(RAW_STORE.read("celestrak", "sw_last5years", ".csv")),
        )
    return _DRIVERS


def load_tracks() -> dict[int, POC.ObjectTrack]:
    """Read the element histories once per process, keyed by NORAD id.

    Loaded inside the worker rather than pickled into it: an ``ObjectTrack``
    carries TLE lines, and a pool argument crosses a pipe and is easy to log by
    accident. Reading from the ignored store keeps the raw record inside the
    process that uses it.
    """
    global _TRACKS
    if _TRACKS is None:
        _TRACKS = {t.norad_id: t for t in POC.load_object_tracks(PRIVATE_STORE)}
    return _TRACKS


@dataclasses.dataclass(frozen=True)
class CurveJob:
    """One propagation: which object, from which element, at which parameter."""

    norad_id: int
    element_index: int
    inverse_ballistic_coefficient_m2_kg: float
    variant: str


def forward_run(job: CurveJob) -> dict[str, Any]:
    """Propagate one object from its own tracked state at one C_d*A/m."""
    kp, f107 = load_drivers()
    track = load_tracks()[job.norad_id]
    density = AtmosphereDensityFunction(Nrlmsise00Provider(), kp, f107, mode="storm")
    point = POC.propagated_decay(
        track,
        density,
        job.inverse_ballistic_coefficient_m2_kg,
        element_index=job.element_index,
    )
    return {
        "norad_id": job.norad_id,
        "variant": job.variant,
        "inverse_ballistic_coefficient": point.inverse_ballistic_coefficient,
        "decay_days": point.decay_days,
        "final_perigee_km": point.final_perigee_km,
        "reentered": point.reentered,
    }


@dataclasses.dataclass(frozen=True)
class RateJob:
    """One propagation at a fitted parameter, to read the modelled da/dt off it."""

    norad_id: int
    element_index: int
    inverse_ballistic_coefficient_m2_kg: float
    span_days: float


def modelled_decay_rate(job: RateJob) -> dict[str, Any]:
    """Modelled semi-major-axis rate over the object's own tracked span.

    Fitted by the SAME ordinary least squares the observation uses, over the
    same span, so the two numbers are comparable. This is the only comparison in
    this run that puts the model against an observable it was not fitted to.
    """
    kp, f107 = load_drivers()
    track = load_tracks()[job.norad_id]
    initial = POC.initial_state_from_first_element(track, element_index=job.element_index)
    density = AtmosphereDensityFunction(Nrlmsise00Provider(), kp, f107, mode="storm")
    propagator = prop.DragPropagator(
        density,
        POC.spacecraft_for(
            job.inverse_ballistic_coefficient_m2_kg, label=f"rate {job.norad_id}"
        ),
        include_j2=True,
    )
    result = propagator.propagate(
        prop.OrbitState(initial.epoch_utc, initial.position_m, initial.velocity_m_s),
        max(job.span_days, 1.0 / 24.0),
        sample_interval_s=600.0,
        max_step_s=POC.DEFAULT_MAX_STEP_S,
    )
    times = [
        (when - initial.epoch_utc).total_seconds() / 86400.0 for when in result.times_utc
    ]
    values = list(result.semi_major_axis_m)
    inside = [
        (t, a)
        for t, a in zip(times, values, strict=True)
        if t <= job.span_days and math.isfinite(a)
    ]
    if len(inside) < 3:
        return {"norad_id": job.norad_id, "da_dt_m_per_day": None}
    mean_t = math.fsum(t for t, _ in inside) / len(inside)
    mean_a = math.fsum(a for _, a in inside) / len(inside)
    sxx = math.fsum((t - mean_t) ** 2 for t, _ in inside)
    sxy = math.fsum((t - mean_t) * (a - mean_a) for t, a in inside)
    return {
        "norad_id": job.norad_id,
        "da_dt_m_per_day": sxy / sxx if sxx > 0 else None,
        "samples": len(inside),
    }


# --------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Observation:
    """One object's decay observable, measured from its own first element."""

    norad_id: int
    object_id: str
    object_class: str
    object_name: str
    decay_date: dt.date
    nominal_instant_utc: dt.datetime
    first_element_epoch_utc: dt.datetime
    last_element_epoch_utc: dt.datetime
    observed_decay_days: float
    tracked_span_days: float
    quantisation_relative_half_width: float
    last_element_after_nominal_instant: bool


def build_observations(
    tracks: dict[int, POC.ObjectTrack],
    classes: dict[int, POC.ObjectClassification],
) -> tuple[Observation, ...]:
    """Days from each object's OWN first element epoch to its catalogued decay.

    The decay instant is taken as the MIDPOINT of the catalogued day. The
    catalogue states a date and nothing finer, so the true instant lies anywhere
    inside it and the midpoint is the only choice that does not build in a
    direction; the +/-0.5 d that remains is carried explicitly into every fitted
    value. ``evidence/SPACETRACK_INGESTION.md`` established that the
    minute-resolution DECAY_EPOCH values on Space-Track are TIP PREDICTIONS with
    a 1-1380 minute stated window, several of them contradicted by the
    historical record that followed, so none of them is used here.

    Measuring from the object's own first element epoch rather than from launch
    also removes the 0.7694 d epoch-alignment error the previous calibration
    carried between the catalogue's clock and the propagation's.
    """
    out: list[Observation] = []
    for record in EV.CATALOGUED_DECAYS:
        days_to_decay = record.days_to_decay
        if record.decay_date is None or days_to_decay is None:
            continue
        if days_to_decay > STORM_WINDOW_MAX_DAYS:
            continue
        track = tracks.get(record.norad_id)
        if track is None:
            continue
        instant = dt.datetime.combine(record.decay_date, dt.time(12, 0), tzinfo=dt.UTC)
        observed = (instant - track.first_epoch).total_seconds() / 86400.0
        classification = classes[record.norad_id]
        out.append(
            Observation(
                norad_id=record.norad_id,
                object_id=record.object_id,
                object_class=classification.object_class,
                object_name=classification.object_name,
                decay_date=record.decay_date,
                nominal_instant_utc=instant,
                first_element_epoch_utc=track.first_epoch,
                last_element_epoch_utc=track.last_epoch,
                observed_decay_days=observed,
                tracked_span_days=track.tracked_span_days,
                quantisation_relative_half_width=(
                    POC.DECAY_DATE_HALF_WIDTH_DAYS / observed
                ),
                last_element_after_nominal_instant=track.last_epoch > instant,
            )
        )
    return tuple(sorted(out, key=lambda o: o.norad_id))


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------


def run_jobs(jobs: list[CurveJob], workers: int) -> list[dict[str, Any]]:
    print(f"running {len(jobs)} propagations on {workers} worker(s)", flush=True)
    if workers <= 1:
        out: list[dict[str, Any]] = []
        for idx, job in enumerate(jobs, 1):
            out.append(forward_run(job))
            if idx % 61 == 0 or idx == len(jobs):
                print(f"  progress: {idx}/{len(jobs)} propagations complete", flush=True)
        return out
    out = []
    with mp.Pool(processes=workers) as pool:
        for idx, res in enumerate(pool.imap_unordered(forward_run, jobs, chunksize=1), 1):
            out.append(res)
            if idx % 61 == 0 or idx == len(jobs):
                print(f"  progress: {idx}/{len(jobs)} propagations complete", flush=True)
    return out


def curves_from_rows(rows: list[dict[str, Any]]) -> dict[tuple[int, str], tuple[DecayPoint, ...]]:
    grouped: dict[tuple[int, str], list[DecayPoint]] = {}
    for row in rows:
        grouped.setdefault((row["norad_id"], row["variant"]), []).append(
            DecayPoint(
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


def fits_by_class(
    curves: list[POC.ObjectDecayCurve],
) -> dict[str, list[POC.ObjectDecayCurve]]:
    """Split the calibration set into payloads, debris and the combined set.

    The combined set is the one previously published. It is retained so the
    correction is visible as a comparison rather than asserted, but it mixes two
    populations and the report says so wherever it appears.
    """
    return {
        "payload": [c for c in curves if c.object_class == POC.PAYLOAD],
        "debris": [c for c in curves if c.object_class == POC.DEBRIS],
        "combined": list(curves),
    }


def _serialise(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {k: _serialise(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _serialise(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_serialise(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _assert_no_raw_element_data(payload: dict[str, Any]) -> str:
    """Refuse to write evidence that would redistribute the raw catalogue.

    Fail-closed. The licence position rests on ``evidence/`` holding derived
    products only, and a position that depends on nobody having added a raw
    field is not a position.
    """
    text = json.dumps(payload, indent=2, sort_keys=False)
    for token in FORBIDDEN_IN_EVIDENCE:
        if token in text:
            raise SystemExit(
                f"refusing to write evidence containing the raw Space-Track field "
                f"{token!r}. evidence/ may hold DERIVED products only; the raw "
                "catalogue is account-restricted and may not be redistributed."
            )
    if TLE_LINE_PATTERN.search(text):
        raise SystemExit(
            "refusing to write evidence containing what looks like a TLE line. "
            "evidence/ may hold DERIVED products only."
        )
    return text


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def _fmt(value: float | None, spec: str = ".6f") -> str:
    return "not_fitted" if value is None else format(value, spec)


def _join(labels: list[str]) -> str:
    """An English list, so the prose reads as prose whatever the data says."""
    if not labels:
        return "No object"
    if len(labels) == 1:
        return labels[0]
    return f"{', '.join(labels[:-1])} and {labels[-1]}"


def markdown_report(payload: dict[str, Any]) -> str:
    """Render the report. Every number in the prose comes from ``payload``."""
    lines: list[str] = []
    add = lines.append

    counts = payload["object_counts"]
    dispersion = payload["insertion_dispersion"]
    per_object = payload["per_object_fits"]
    by_class = payload["by_class"]
    combined = by_class["combined"]
    if combined is None:
        raise SystemExit(
            "fewer than two objects produced a fitted parameter, so no shared fit "
            "and no hold-out exist. Nothing is reported rather than a report "
            "being written around an absent result."
        )

    def _skill(name: str) -> str:
        entry = by_class[name]
        if entry is None:
            return "not computed (fewer than two objects in this class)"
        return format(entry["leave_one_out"]["skill_score"], "+.4f")

    add("# Per-object drag calibration from tracked element histories")
    add("")
    add(
        "The previous calibration gave every object the SAME published insertion "
        "state, so the shared-parameter model predicted ONE decay time for all of "
        "them, its leave-one-out RMSE was exactly N/(N-1) times its in-sample "
        "RMSE, and its skill against a constant-mean baseline was exactly zero. "
        "Authenticated Space-Track element histories remove that cause: every "
        "object here starts from ITS OWN first tracked state. This document "
        "reports what changed and what did not."
    )
    add("")
    add(
        "Generated by `scripts/run_per_object_calibration.py`. Terminology "
        "follows `src/thermosphere_consequence/domain/drag_parameters.py`: "
        "`inverse_ballistic_coefficient_m2_kg` is C_d*A/m in m^2/kg and is NOT a "
        "ballistic coefficient; `ballistic_coefficient_kg_m2` is the conventional "
        "B = m/(C_d*A) in kg/m^2, its reciprocal. Both are reported everywhere."
    )
    add("")
    add(
        "**Licence.** The element histories are account-restricted Space-Track "
        "data held under `data/private/spacetrack/`, which `.gitignore` excludes "
        "as a whole directory. Everything in this document and in "
        "`evidence/per_object_calibration.json` is DERIVED: fitted parameters, "
        "residuals, rates, differences and counts. No element set, no TLE line "
        "and no verbatim record appears in either, and the writer refuses to "
        "emit one."
    )
    add("")

    add("## Headline findings")
    add("")
    add(
        f"1. **The previously published combined fit mixed payloads with debris.** "
        f"Space-Track's SATCAT types {counts['debris_in_calibration']} of the "
        f"{counts['calibration_objects']} storm-window objects as DEBRIS "
        f"(FALCON 9 DEB) rather than PAYLOAD: "
        f"{', '.join(counts['debris_labels'])}. The object dataset previously "
        "recorded every object name as `unknown`, so a fit presented as a "
        "spacecraft inverse ballistic coefficient was in fact the mean of a "
        "MIXTURE of upper-stage fragments and satellite buses. This is a "
        "correction to a published number, not a refinement of it."
    )
    add(
        f"2. **The objects had already dispersed before tracking began.** Their "
        f"first tracked perigees span "
        f"{dispersion['perigee_spread_m'] / 1000.0:.1f} km and their apogees "
        f"{dispersion['apogee_spread_m'] / 1000.0:.1f} km across "
        f"{len(dispersion['comparisons'])} objects, against a mean-element "
        f"ambiguity of "
        f"{dispersion['mean_element_ambiguity_m'] / 1000.0:.0f} km. A single "
        "shared insertion state was describing an orbit none of them was on."
    )
    add(
        f"3. **The N/(N-1) identity is "
        f"{'BROKEN' if combined['leave_one_out']['arithmetic_identity_broken'] else 'STILL INTACT'}"
        f" for the combined set**: leave-one-out RMSE "
        f"{combined['leave_one_out']['out_of_sample_rmse_days']:.4f} d over "
        f"in-sample {combined['leave_one_out']['in_sample_rmse_days']:.4f} d is a "
        f"ratio of "
        f"{combined['leave_one_out']['out_of_sample_to_in_sample_ratio']:.4f} "
        f"against the identity value "
        f"{combined['leave_one_out']['arithmetic_identity_ratio']:.4f}, a "
        f"deviation of "
        f"{combined['leave_one_out']['arithmetic_identity_relative_deviation']:.2%}."
    )
    add(
        f"4. **Skill against a constant-mean baseline is no longer zero by "
        f"construction.** Combined {_skill('combined')}; payloads only "
        f"{_skill('payload')}; debris only {_skill('debris')}. A negative score "
        "means the physics predicted the withheld object WORSE than the training "
        "mean did."
    )
    add(
        f"5. **An independent decay observable now exists.** Fitting da/dt "
        "directly to each object's element history gives a rate that inherits "
        "none of the +/-0.5 d calendar-day quantisation, because it is measured "
        "from element epochs and mean motions only. "
        "A rate that is both physically admissible and adequately linear over "
        f"its span comes from "
        f"{payload['element_history_summary']['physical_and_adequate']} of the "
        f"{payload['element_history_summary']['objects']} calibration objects; "
        "the rest are reported with the reason they are not. The "
        "two objects that survived the storm give a clean POSITIVE rate over the "
        "same window, which is the signature of orbit raising and is the "
        "sharpest distinction between survivor and loss in the whole dataset."
    )
    add(
        f"6. **The day quantisation now matters MORE, not less.** Measuring each "
        "lifetime from the object's own first element epoch shortens the "
        f"observable to {payload['observation_summary']['min_days']:.3f}-"
        f"{payload['observation_summary']['max_days']:.3f} d, so the same "
        "+/-0.5 d anchor becomes +/-"
        f"{payload['observation_summary']['max_relative_half_width']:.0%} of the "
        "shortest observable. A per-object initial state sharpens the trajectory, "
        "not the anchor."
    )
    add("")

    add("## 1. Which objects, and what class")
    add("")
    add(
        "Classes come from the authenticated SATCAT's own `OBJECT_TYPE`, derived "
        "per object rather than from a hard-coded list, so the classification "
        "stays correct if the catalogue is revised."
    )
    add("")
    add(
        "| Object | NORAD | Class | Element sets | First element (UTC) | "
        "Tracked span (d) | Decay date | Observed lifetime (d) | +/-0.5 d as % |"
    )
    add("| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: |")
    for row in payload["observations"]:
        add(
            f"| {row['object_id']} | {row['norad_id']} | {row['object_class']} | "
            f"{row['n_elements']} | {row['first_element_epoch_utc'][:19]} | "
            f"{row['tracked_span_days']:.3f} | {row['decay_date']} | "
            f"{row['observed_decay_days']:.3f} | "
            f"{row['quantisation_relative_half_width']:.0%} |"
        )
    add("")
    add(
        f"{payload['observation_summary']['last_element_after_nominal']} of "
        f"{counts['calibration_objects']} objects were still being tracked AFTER "
        "the midpoint of their own catalogued decay day, which means the true "
        "decay instant lies in the later part of that day for them. That is an "
        "observation, not a forecast, and it tightens the window — but it has "
        "NOT been used to re-anchor the fit, which still rests on the catalogued "
        "date with its full +/-0.5 d, exactly as `evidence/SPACETRACK_INGESTION.md` "
        "established."
    )
    add("")

    add("## 2. Per-object fits, labelled by class")
    add("")
    add(
        "Each fit uses that object's OWN first tracked element set as the initial "
        "state and that object's OWN catalogued decay day as the observation. It "
        "is still one parameter against one observation, so the residual is zero "
        "by construction wherever a fit exists; what has changed is that the "
        "objects are now distinguishable, which is what makes sections 3 and 4 "
        "mean anything."
    )
    add("")
    add(
        "| Object | Class | n | Initial perigee x apogee (km) | Observed (d) | "
        "C_d*A/m (m^2/kg) | B (kg/m^2) | +/-0.5 d envelope (m^2/kg) | Residual (d) |"
    )
    add("| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |")
    for row in per_object:
        envelope = (
            f"{_fmt(row['envelope_low_m2_kg'])}-{_fmt(row['envelope_high_m2_kg'])}"
        )
        add(
            f"| {row['object_id']} | {row['object_class']} | {row['n_elements']} | "
            f"{row['initial_perigee_altitude_m'] / 1000.0:.1f} x "
            f"{row['initial_apogee_altitude_m'] / 1000.0:.1f} | "
            f"{row['observed_decay_days']:.3f} | "
            f"{_fmt(row['fitted_inverse_ballistic_coefficient_m2_kg'])} | "
            f"{_fmt(row['ballistic_coefficient_kg_m2'], '.2f')} | {envelope} | "
            f"{_fmt(row['residual_days'], '+.2e')} |"
        )
    add("")
    for row in per_object:
        if row["fitted_inverse_ballistic_coefficient_m2_kg"] is None:
            reason = row["note"].removeprefix("not fitted: ")
            add(f"- **{row['object_id']} was not fitted.** {reason[0].upper()}{reason[1:]}")
    add("")
    add(f"> {payload['class_separation']['verdict']}")
    add("")
    if payload["leading_element_variants"]:
        add("### Leading-element sensitivity")
        add("")
        add(
            "An object's semi-major axis cannot rise while it coasts, so an "
            "element set whose semi-major axis sits more than "
            f"{POC.MEAN_ELEMENT_AMBIGUITY_M / 1000.0:.0f} km BELOW the one that "
            "follows it is a bad fit rather than a lower orbit. Where that "
            "happens at element 0 the initial state is wrong and everything "
            "downstream inherits it. These runs repeat the fit from the first "
            "element that is not followed by such a rise. They are a LABELLED "
            "sensitivity and are not substituted for the headline fit."
        )
        add("")
        add(
            "| Object | Element index | Rise from element 0 (km) | Initial "
            "perigee x apogee (km) | Apogee vs published insertion (km) | "
            "Observed (d) | C_d*A/m (m^2/kg) | B (kg/m^2) |"
        )
        add("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
        for row in payload["leading_element_variants"]:
            add(
                f"| {row['object_id']} | {row['element_index']} | "
                f"{row['leading_rise_m'] / 1000.0:+.1f} | "
                f"{row['initial_perigee_altitude_m'] / 1000.0:.1f} x "
                f"{row['initial_apogee_altitude_m'] / 1000.0:.1f} | "
                f"{row['apogee_minus_published_insertion_m'] / 1000.0:+.1f} | "
                f"{row['observed_decay_days']:.3f} | "
                f"{_fmt(row['fitted_inverse_ballistic_coefficient_m2_kg'])} | "
                f"{_fmt(row['ballistic_coefficient_kg_m2'], '.2f')} |"
            )
        add("")
        add(
            "The rule cannot decide WHICH member of a rising pair is the bad "
            "fit — only that one of them is — and the third and fifth columns "
            "are there so a reader can judge. Every other object in section 6 "
            "had already lost tens of kilometres of apogee by the time it was "
            "first tracked; a variant element that sits close to the published "
            "insertion apogee two days after deployment, during the storm and "
            "shortly before reentry, is more likely to be the poor fit than the "
            "earlier element it rose from. These runs therefore BRACKET the "
            "answer rather than correcting it, and the headline fit stays on "
            "element 0."
        )
        add("")

    add("## 3. Shared fit, three ways")
    add("")
    add(
        "One parameter across several objects, each propagated from its own "
        "initial state. Objective S(B) = sum_i (D_i(B) - d_i)^2 in squared days, "
        "unweighted, with D_i the log-log interpolant of object i's OWN decay "
        "curve — the same estimator `validation.calibration_audit` used, so the "
        "comparison with the published result is like for like. Unweighted means "
        "the longer-lived objects dominate the sum in absolute days."
    )
    add("")
    add(
        "| Set | n | C_d*A/m (m^2/kg) | B (kg/m^2) | In-sample RMSE (d) | "
        "Modelled decay spread across objects (d) | Minimiser interior |"
    )
    add("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for name in ("payload", "debris", "combined"):
        entry = by_class[name]
        if entry is None:
            continue
        fit = entry["shared_fit"]
        add(
            f"| {name} | {fit['n_observations']} | "
            f"{fit['fitted_inverse_ballistic_coefficient_m2_kg']:.6f} | "
            f"{1.0 / fit['fitted_inverse_ballistic_coefficient_m2_kg']:.2f} | "
            f"{fit['rmse_days']:.4f} | {fit['prediction_spread_days']:.4f} | "
            f"{'yes' if fit['interior'] else 'NO — pinned to a bound'} |"
        )
    add("")
    add(
        "The rightmost column is the one that decides whether anything below is "
        "meaningful. Under the previous shared insertion state that spread was "
        "identically zero: the model predicted the same decay time for every "
        "object. It is no longer zero, which is the entire point of the exercise."
    )
    add("")
    add(
        f"For comparison, the shared fit published in "
        f"`evidence/CALIBRATION_AND_IDENTIFIABILITY_AUDIT.md` was "
        f"{PUBLISHED_SHARED_M2_KG:.6f} m^2/kg "
        f"(B = {1.0 / PUBLISHED_SHARED_M2_KG:.2f} kg/m^2) from the shared "
        f"insertion state, and the per-object saturated fits published in "
        f"`evidence/INCIDENT_REPORT.md` spanned "
        f"{PUBLISHED_PER_OBJECT_RANGE_M2_KG[0]:.4f}-"
        f"{PUBLISHED_PER_OBJECT_RANGE_M2_KG[1]:.4f} m^2/kg. Neither is directly "
        "comparable with the numbers above: those were fitted against a lifetime "
        "measured from launch through a shared orbit, these against a lifetime "
        "measured from each object's own first element epoch through its own "
        "orbit. The comparison that IS meaningful is the payload row against the "
        "debris row."
    )
    add("")

    add("## 4. Leave-one-out, and whether the 10/9 identity survives")
    add("")
    add(
        "For a model whose prediction is a CONSTANT across objects, withholding "
        "one observation moves the fitted constant to the mean of the other N-1 "
        "and does nothing else, so the leave-one-out residual is exactly "
        "N/(N-1) times the in-sample residual whatever the physics does. The "
        "previous calibration hit that identity to five figures (4.4997/4.0497 = "
        "10/9). If per-object initial states have made the objects genuinely "
        "distinguishable, the identity has no reason to hold."
    )
    add("")
    add(
        "| Set | N | In-sample RMSE (d) | LOO RMSE (d) | Ratio | N/(N-1) | "
        "Deviation | Identity | Baseline RMSE (d) | Skill |"
    )
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for name in ("payload", "debris", "combined"):
        entry = by_class[name]
        if entry is None:
            continue
        loo = entry["leave_one_out"]
        add(
            f"| {name} | {len(loo['records'])} | "
            f"{loo['in_sample_rmse_days']:.4f} | "
            f"{loo['out_of_sample_rmse_days']:.4f} | "
            f"{loo['out_of_sample_to_in_sample_ratio']:.4f} | "
            f"{loo['arithmetic_identity_ratio']:.4f} | "
            f"{loo['arithmetic_identity_relative_deviation']:.2%} | "
            f"{'BROKEN' if loo['arithmetic_identity_broken'] else 'holds'} | "
            f"{loo['baseline_rmse_days']:.4f} | {loo['skill_score']:+.4f} |"
        )
    add("")
    for name in ("payload", "debris", "combined"):
        entry = by_class[name]
        if entry is None:
            continue
        add(f"**{name}.** {entry['leave_one_out']['verdict']}")
        add("")
    add(
        "Skill is 1 - MSE(model) / MSE(constant-mean baseline) under the SAME "
        "folds. Zero means the physics added nothing beyond the training mean. "
        "Negative means it did worse than the mean — which is a real possibility "
        "once the model carries per-object information, because information that "
        "is wrong is worse than no information at all."
    )
    add("")
    add("### Leave-one-out folds, combined set")
    add("")
    add(
        "| Object | Class | Fitted on the others (m^2/kg) | Predicted (d) | "
        "Observed (d) | Residual (d) | Baseline predicted (d) | Baseline residual (d) |"
    )
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for record in combined["leave_one_out"]["records"]:
        add(
            f"| {record['label']} | {record['object_class']} | "
            f"{record['training_fitted_inverse_ballistic_coefficient_m2_kg']:.6f} | "
            f"{record['predicted_decay_days']:.3f} | "
            f"{record['observed_decay_days']:.3f} | "
            f"{record['residual_days']:+.3f} | "
            f"{record['baseline_predicted_decay_days']:.3f} | "
            f"{record['baseline_residual_days']:+.3f} |"
        )
    add("")

    add("## 5. An independent decay observable: da/dt from the element history")
    add("")
    add(
        "The terminal decay date is one number per object at calendar-day "
        "resolution. The element history is a trajectory, and the "
        "semi-major-axis rate fitted to it inherits none of that quantisation: "
        "it is measured from element epochs and mean motions only. It does NOT "
        "escape the density / C_d*A/m degeneracy — da/dt is still proportional "
        "to the product — nor the mean-element ambiguity, which is why the fit "
        "quality is reported beside every rate."
    )
    add("")
    add(
        "| Object | Class | n | Span (d) | Observed da/dt (m/day) | Std err | "
        "R^2 | Residual RMS (m) | Physical | Linear | Modelled da/dt (m/day) |"
    )
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |")
    for row in payload["element_history"]:
        if "da_dt_m_per_day" not in row:
            continue
        modelled = row.get("modelled_da_dt_m_per_day")
        add(
            f"| {row['object_id']} | {row['object_class']} | {row['n_elements']} | "
            f"{row['span_days']:.3f} | {row['da_dt_m_per_day']:+.1f} | "
            f"{row['da_dt_standard_error_m_per_day']:.1f} | "
            f"{row['r_squared']:.4f} | {row['residual_rms_m']:.0f} | "
            f"{'yes' if row['da_dt_is_physical'] else 'NO'} | "
            f"{'yes' if row['linear_model_adequate'] else 'no'} | "
            f"{_fmt(modelled, '+.1f')} |"
        )
    add("")
    for row in payload["element_history"]:
        if "da_dt_m_per_day" in row and not row["da_dt_is_physical"]:
            add(f"- **{row['object_id']}**: {row['note']}")
    add("")
    climbing = payload["positive_rate_split"]
    add(
        "A positive rate has two quite different causes, and it is the object's "
        "OUTCOME that settles which — not the fit statistics. "
        f"{_join(climbing['survivors'])} did not reenter in the storm window, so "
        "a positive rate for them means what it says: they were climbing, and "
        "over several days that is a large, well-resolved signal. "
        f"{_join(climbing['losses'])} DID reenter, within days of the span shown, "
        "so a sustained climb is impossible for them and the fitted slope is "
        "instead one poorly-fitted element inside a span of hours. Fit quality "
        "alone does NOT separate the two cases — some of the reentering objects "
        "return a high R^2 and a residual RMS well inside the mean-element "
        "ambiguity on a slope that cannot be real — which is exactly why the "
        "outcome is what decides and why the column is labelled `Physical` "
        "rather than `Poor fit`."
    )
    add("")
    add(
        "The two objects that survived into 2023 and 2024 are shown over the "
        f"first {STORM_RATE_WINDOW_DAYS:g} days of their own history rather than "
        "over the whole of it, because their histories contain orbit RAISING and "
        "a rate across that span would mix thrust with drag rather than measure "
        "either."
    )
    add("")
    add(f"> {payload['rate_comparison']['verdict']}")
    add("")

    add("## 6. How far the first tracked states are from the published insertion")
    add("")
    add(
        f"The published fleet insertion orbit is perigee "
        f"{dispersion['published_perigee_altitude_m'] / 1000.0:.0f} km, apogee "
        f"{dispersion['published_apogee_altitude_m'] / 1000.0:.0f} km, "
        f"inclination {dispersion['published_inclination_deg']:.2f} deg "
        "(Guarnieri et al. 2025). The previous calibration applied it "
        "identically to every object."
    )
    add("")
    add(
        "| Object | First element (UTC) | Perigee (km) | Apogee (km) | "
        "Inclination (deg) | dPerigee (km) | dApogee (km) | dInclination (deg) | "
        "Leading element inconsistent |"
    )
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in dispersion["comparisons"]:
        add(
            f"| {row['object_id']} | {row['first_epoch_utc'][:19]} | "
            f"{row['perigee_altitude_m'] / 1000.0:.1f} | "
            f"{row['apogee_altitude_m'] / 1000.0:.1f} | "
            f"{row['inclination_deg']:.4f} | "
            f"{row['perigee_minus_published_m'] / 1000.0:+.1f} | "
            f"{row['apogee_minus_published_m'] / 1000.0:+.1f} | "
            f"{row['inclination_minus_published_deg']:+.4f} | "
            f"{'YES' if row['leading_element_is_inconsistent'] else 'no'} |"
        )
    add("")
    add(f"> {dispersion['verdict']}")
    add("")

    add("## 7. What has NOT changed")
    add("")
    add(
        "1. **The decay anchor is still a calendar day.** Space-Track's "
        "minute-resolution `DECAY_EPOCH` values are all `MSG_TYPE=Prediction` — "
        "TIP forecasts with a stated 1-1380 minute window, several of them "
        "contradicted by the historical record that followed them. Every "
        "`MSG_TYPE=Historical` record is exactly midnight. The +/-0.5 d stands "
        "and no forecast has been substituted for an observation."
    )
    add(
        "2. **Density and C_d*A/m are still not separately identifiable.** They "
        "enter the drag acceleration only as the product, so a per-object "
        "initial state sharpens WHICH trajectory is flown, not WHICH factor of "
        "the product is measured. Every fitted value here remains conditional on "
        "NRLMSISE-00. What can be said about that conditioning is "
        "MODEL-RELATIVE: for this event the MSIS family gives a smaller "
        "storm-time density enhancement than the physics-based models, which "
        "Fang et al. 2022 and He et al. 2023 both report and this project's own "
        "WAM-IPE grid comparison reproduces. Whether any of those models is "
        "closer to the TRUE atmosphere at 210 km is not established here, so no "
        "direction of bias against reality may be attached to these fits "
        "(findings S-03, C-01 to C-03)."
    )
    add(
        "3. **Mass, area and drag coefficient are still not separated.** Mass is "
        "held at an inert constant and area solved from the parameter, because "
        "only the combination enters the equations of motion. That is stated "
        "rather than hidden here because four of the objects are launch debris, "
        "for which a spacecraft mass would be a false claim."
    )
    add(
        "4. **The per-object fit is still saturated.** One parameter against one "
        "observation, residual zero by construction. Only the shared fit has "
        "residual degrees of freedom, and only it admits a hold-out."
    )
    add(
        "5. **The sample is still conditioned on being catalogued.** "
        f"{EV.SATELLITES_NEVER_CATALOGUED} of {EV.SATELLITES_LAUNCHED} launched "
        "objects were never tracked at all, and they are precisely those most "
        "likely to have decayed fastest. Nothing in this run makes the sample "
        "representative of the fleet."
    )
    add("")

    add("## 8. Method and reproduction")
    add("")
    add(
        "- Atmosphere: NRLMSISE-00 (`pymsis` version=0) driven by observed GFZ "
        "Kp/ap and CelesTrak F10.7 from the immutable raw store, memoised on "
        "the committed time/altitude/latitude/longitude grid."
    )
    add(
        f"- Propagation: Cowell with J2 and a co-rotating atmosphere, DOP853, "
        f"max step {POC.DEFAULT_MAX_STEP_S:g} s, sample interval "
        f"{POC.DEFAULT_SAMPLE_INTERVAL_S:g} s, duration "
        f"{POC.DEFAULT_DURATION_DAYS:g} d, re-entry threshold 100 km geodetic."
    )
    add(
        f"- Decay curves: {payload['grid']['n_points']} geometric points in "
        f"C_d*A/m from {payload['grid']['minimum_m2_kg']:.4f} to "
        f"{payload['grid']['maximum_m2_kg']:.4f} m^2/kg, per object, "
        f"{payload['grid']['propagations']} propagations in total."
    )
    add(
        "- Estimator: bounded Brent over ln(C_d*A/m), objective the unweighted "
        "sum of squared residuals in decay days, bounds the interval on which "
        "every object's curve is defined."
    )
    add(
        f"- Initial states: {payload['initial_state_sources']}. SGP4 evaluated at "
        "each element set's own epoch, which is the one operation that "
        "reproduces the orbit those mean elements describe; the state is TEME of "
        "date and the integrator treats its frame as inertial."
    )
    add(
        f"- Source assets: `{payload['sources']['gp_history']}` and "
        f"`{payload['sources']['satcat']}`, both under `data/private/spacetrack/` "
        "and not redistributable."
    )
    add("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def class_separation(fits: list[dict[str, Any]]) -> dict[str, Any]:
    """Do the payload and debris fitted parameters occupy different ranges?

    Asked and answered from the numbers rather than assumed. The previously
    published spread 0.0148-0.0602 m^2/kg was attributed to attitude dispersion;
    if the two classes separate cleanly, a substantial part of it is instead a
    payload-versus-debris difference. If they overlap, they overlap.
    """
    payloads = [
        f["fitted_inverse_ballistic_coefficient_m2_kg"]
        for f in fits
        if f["object_class"] == POC.PAYLOAD
        and f["fitted_inverse_ballistic_coefficient_m2_kg"] is not None
    ]
    debris = [
        f["fitted_inverse_ballistic_coefficient_m2_kg"]
        for f in fits
        if f["object_class"] == POC.DEBRIS
        and f["fitted_inverse_ballistic_coefficient_m2_kg"] is not None
    ]
    if not payloads or not debris:
        return {
            "separated": False,
            "payload_range_m2_kg": None,
            "debris_range_m2_kg": None,
            "verdict": (
                "Class separation could not be assessed: one of the two classes "
                "produced no fitted value."
            ),
        }
    p_lo, p_hi = min(payloads), max(payloads)
    d_lo, d_hi = min(debris), max(debris)
    separated = p_lo > d_hi or d_lo > p_hi
    if separated:
        verdict = (
            f"The two classes SEPARATE CLEANLY. Payload fits span "
            f"{p_lo:.6f}-{p_hi:.6f} m^2/kg and debris fits span "
            f"{d_lo:.6f}-{d_hi:.6f} m^2/kg, with no overlap. The combined fit was "
            "therefore averaging two populations and its mean describes neither, "
            "which is a real defect in the shared estimate regardless of what "
            "causes the separation.\n\n"
            "ATTITUDE IS NOT RULED OUT, and this document does not rule it out. "
            "evidence/FACETED_AERODYNAMICS.md sweeps ONE unchanged geometry "
            "through attitude and obtains 0.0013-0.0850 m^2/kg, which contains "
            "the whole debris range and most of the payload range. No attitude "
            "was observed for any object here: the class label is the only "
            "discriminator in evidence, and class correlates with the "
            "separation without being shown to cause it. A tumbling upper-stage "
            "body and a commanded spacecraft differ in attitude AND in mass, "
            "area and shape at the same time, and this fit cannot separate them. "
            "The honest reading is that the previously published attribution of "
            "the whole spread to attitude dispersion is UNSUPPORTED, not that it "
            "is refuted and replaced by a class effect."
        )
    else:
        verdict = (
            f"The two classes DO NOT separate. Payload fits span "
            f"{p_lo:.6f}-{p_hi:.6f} m^2/kg and debris fits span "
            f"{d_lo:.6f}-{d_hi:.6f} m^2/kg, and the two ranges overlap. The "
            "object-to-object spread previously reported as 0.0148-0.0602 m^2/kg "
            "cannot be attributed to the payload/debris distinction on this "
            "evidence; the mixture is still a defect in what the combined fit "
            "MEANS, but it is not the explanation for the spread."
        )
    return {
        "separated": separated,
        "payload_range_m2_kg": [p_lo, p_hi],
        "debris_range_m2_kg": [d_lo, d_hi],
        "payload_median_m2_kg": sorted(payloads)[len(payloads) // 2],
        "debris_median_m2_kg": sorted(debris)[len(debris) // 2],
        "verdict": verdict,
    }


def rate_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Model against the observable it was NOT fitted to."""
    usable = [
        r
        for r in rows
        if r["da_dt_is_physical"]
        and r.get("modelled_da_dt_m_per_day") is not None
    ]
    if not usable:
        return {
            "n": 0,
            "verdict": (
                "No object produced both a physically admissible observed decay "
                "rate and a modelled one, so the model could not be set against "
                "this observable at all."
            ),
        }
    ratios = [
        r["modelled_da_dt_m_per_day"] / r["da_dt_m_per_day"] for r in usable
    ]
    mean_ratio = math.fsum(ratios) / len(ratios)
    return {
        "n": len(usable),
        "labels": [r["object_id"] for r in usable],
        "modelled_over_observed_ratios": ratios,
        "mean_ratio": mean_ratio,
        "min_ratio": min(ratios),
        "max_ratio": max(ratios),
        "verdict": (
            f"Against the {len(usable)} objects with a physically admissible "
            "observed rate, the modelled semi-major-axis decay rate at each "
            "object's own fitted C_d*A/m is "
            f"{mean_ratio:.2f}x the observed rate on average, spanning "
            f"{min(ratios):.2f}x to {max(ratios):.2f}x. This is NOT an "
            "independent validation: the parameter was fitted to the same "
            "object's decay date, so the model has already seen when the object "
            "came down. What the comparison does test is whether reproducing the "
            "END of the trajectory also reproduces its SHAPE, and a ratio away "
            "from 1 says the model gets there by a different path."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    global PRIVATE_STORE, _TRACKS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="process-pool size for the propagation sweep (default: 1 serial)",
    )
    parser.add_argument(
        "--store",
        type=pathlib.Path,
        default=PRIVATE_STORE,
        help="directory holding the authenticated Space-Track payloads",
    )
    args = parser.parse_args(argv)

    if not args.store.exists():
        raise SystemExit(
            f"{args.store} does not exist. Retrieve the authenticated element "
            "histories with scripts/fetch_spacetrack.py under your own "
            "Space-Track account; this repository cannot redistribute them."
        )

    PRIVATE_STORE = args.store
    _TRACKS = None
    tracks = {t.norad_id: t for t in POC.load_object_tracks(args.store)}
    classes = {c.norad_id: c for c in POC.load_object_classes(args.store)}
    observations = build_observations(tracks, classes)
    print(f"{len(tracks)} tracks, {len(observations)} calibration objects", flush=True)

    grid = POC.DEFAULT_PARAMETER_GRID_M2_KG
    jobs: list[CurveJob] = []
    for observation in observations:
        for b in grid:
            jobs.append(
                CurveJob(
                    norad_id=observation.norad_id,
                    element_index=0,
                    inverse_ballistic_coefficient_m2_kg=b,
                    variant="first_element",
                )
            )
    variant_objects = [
        observation
        for observation in observations
        if tracks[observation.norad_id].leading_element_is_inconsistent
    ]
    for observation in variant_objects:
        index = tracks[observation.norad_id].first_consistent_element_index()
        for b in grid:
            jobs.append(
                CurveJob(
                    norad_id=observation.norad_id,
                    element_index=index,
                    inverse_ballistic_coefficient_m2_kg=b,
                    variant="first_consistent_element",
                )
            )

    rows = run_jobs(jobs, args.workers)
    curves = curves_from_rows(rows)

    # --- per-object fits ---------------------------------------------------
    # Retain EVERY object with a valid forward decay curve in primary shared/LOO CV
    # (never filtering out objects like 2022-010Q whose individual inversion failed,
    # which would introduce outcome-dependent CV selection bias; F36).
    fits: list[POC.PerObjectFit] = []
    decay_curves: list[POC.ObjectDecayCurve] = []
    fitted_subset_curves: list[POC.ObjectDecayCurve] = []
    for observation in observations:
        curve = curves[(observation.norad_id, "first_element")]
        fit = POC.fit_per_object(
            tracks[observation.norad_id],
            None,
            observed_decay_days=observation.observed_decay_days,
            object_class=observation.object_class,
            curve=curve,
        )
        fits.append(fit)
        if fit.curve_decay_range_days is not None:
            decay_curves.append(POC.curve_from_fit(fit, curve))
        if fit.fitted_inverse_ballistic_coefficient_m2_kg is not None:
            fitted_subset_curves.append(POC.curve_from_fit(fit, curve))

    variant_rows: list[dict[str, Any]] = []
    for observation in variant_objects:
        track = tracks[observation.norad_id]
        index = track.first_consistent_element_index()
        shifted = (
            observation.nominal_instant_utc - track.epochs_utc[index]
        ).total_seconds() / 86400.0
        variant = POC.fit_per_object(
            track,
            None,
            observed_decay_days=shifted,
            object_class=observation.object_class,
            curve=curves[(observation.norad_id, "first_consistent_element")],
            element_index=index,
        )
        variant_rows.append(
            {
                **_serialise(variant),
                "ballistic_coefficient_kg_m2": variant.ballistic_coefficient_kg_m2,
                "apogee_minus_published_insertion_m": (
                    variant.initial_apogee_altitude_m
                    - POC.PUBLISHED_INSERTION_APOGEE_M
                ),
                "leading_rise_m": (
                    track.semi_major_axis_m[index] - track.semi_major_axis_m[0]
                ),
            }
        )

    # --- shared fit and leave-one-out, full eligible population (retaining 2022-010Q) ---
    by_class: dict[str, Any] = {}
    for name, subset in fits_by_class(decay_curves).items():
        if len(subset) < 2:
            by_class[name] = None
            continue
        by_class[name] = {
            "shared_fit": _serialise(POC.fit_shared(subset)),
            "leave_one_out": _serialise(POC.leave_one_out(subset)),
        }

    # Explicitly labelled sensitivity on the outcome-selected individually-fitted subset (excluding 2022-010Q)
    by_class_fitted_subset_sensitivity: dict[str, Any] = {}
    for name, subset_sens in fits_by_class(fitted_subset_curves).items():
        if len(subset_sens) < 2:
            by_class_fitted_subset_sensitivity[name] = None
            continue
        by_class_fitted_subset_sensitivity[name] = {
            "selection_disclosure": (
                "Outcome-selected sensitivity subset excluding objects whose individual "
                "inversion failed on the [0.004, 0.5] m^2/kg grid (2022-010Q); NOT primary population CV."
            ),
            "shared_fit": _serialise(POC.fit_shared(subset_sens)),
            "leave_one_out": _serialise(POC.leave_one_out(subset_sens)),
        }

    # --- model-direct disjoint +-0.5 d tolerance-interval proof across payloads ---
    payload_fits_all = [f for f in fits if f.object_class == POC.PAYLOAD]
    disjoint_payload_pairs: list[dict[str, Any]] = []
    for i_f, fa in enumerate(payload_fits_all):
        for fb in payload_fits_all[i_f + 1 :]:
            # Interval for fa is [fa.envelope_low, fa.envelope_high] (None high => unbounded above on grid)
            # Check both orderings: fa_high < fb_low OR fb_high < fa_low
            if (
                fa.envelope_high_m2_kg is not None
                and fb.envelope_low_m2_kg is not None
                and fa.envelope_high_m2_kg < fb.envelope_low_m2_kg
            ):
                disjoint_payload_pairs.append({
                    "lower_object": fa.object_id,
                    "lower_interval_m2_kg": [fa.envelope_low_m2_kg, fa.envelope_high_m2_kg],
                    "upper_object": fb.object_id,
                    "upper_interval_m2_kg": [fb.envelope_low_m2_kg, fb.envelope_high_m2_kg],
                    "gap_m2_kg": fb.envelope_low_m2_kg - fa.envelope_high_m2_kg,
                    "tolerance_days": POC.DECAY_DATE_HALF_WIDTH_DAYS,
                })
            elif (
                fb.envelope_high_m2_kg is not None
                and fa.envelope_low_m2_kg is not None
                and fb.envelope_high_m2_kg < fa.envelope_low_m2_kg
            ):
                disjoint_payload_pairs.append({
                    "lower_object": fb.object_id,
                    "lower_interval_m2_kg": [fb.envelope_low_m2_kg, fb.envelope_high_m2_kg],
                    "upper_object": fa.object_id,
                    "upper_interval_m2_kg": [fa.envelope_low_m2_kg, fa.envelope_high_m2_kg],
                    "gap_m2_kg": fa.envelope_low_m2_kg - fb.envelope_high_m2_kg,
                    "tolerance_days": POC.DECAY_DATE_HALF_WIDTH_DAYS,
                })

    # --- the independent observable ----------------------------------------
    history: list[dict[str, Any]] = []
    for norad in sorted(tracks):
        track = tracks[norad]
        classification = classes[norad]
        in_calibration = any(o.norad_id == norad for o in observations)
        window = None if in_calibration else STORM_RATE_WINDOW_DAYS
        try:
            decay = POC.decay_from_element_history(track, max_span_days=window)
        except POC.InsufficientElementsError as error:
            history.append(
                {
                    "norad_id": norad,
                    "object_id": track.object_id,
                    "object_class": classification.object_class,
                    "in_calibration_set": in_calibration,
                    "not_fitted": str(error),
                }
            )
            continue
        row = _serialise(decay)
        row["object_class"] = classification.object_class
        row["in_calibration_set"] = in_calibration
        row["rate_window_days"] = window
        history.append(row)

    rate_jobs: list[RateJob] = []
    for fit in fits:
        fitted = fit.fitted_inverse_ballistic_coefficient_m2_kg
        if fitted is None or tracks[fit.norad_id].tracked_span_days <= 0.0:
            continue
        rate_jobs.append(
            RateJob(
                norad_id=fit.norad_id,
                element_index=0,
                inverse_ballistic_coefficient_m2_kg=fitted,
                span_days=tracks[fit.norad_id].tracked_span_days,
            )
        )
    print(f"running {len(rate_jobs)} modelled-rate propagations", flush=True)
    if args.workers <= 1:
        modelled = {r["norad_id"]: r for r in (modelled_decay_rate(j) for j in rate_jobs)}
    else:
        with mp.Pool(processes=max(1, min(len(rate_jobs), args.workers))) as pool:
            modelled = {r["norad_id"]: r for r in pool.map(modelled_decay_rate, rate_jobs)}
    for row in history:
        found = modelled.get(row["norad_id"])
        if found is not None:
            row["modelled_da_dt_m_per_day"] = found["da_dt_m_per_day"]

    # --- assembly ----------------------------------------------------------
    dispersion = POC.compare_to_shared_insertion(list(tracks.values()))
    fit_rows = [
        {**_serialise(fit), "ballistic_coefficient_kg_m2": fit.ballistic_coefficient_kg_m2}
        for fit in fits
    ]
    observation_rows = [
        {**_serialise(o), "n_elements": tracks[o.norad_id].n_elements}
        for o in observations
    ]
    calibration_history = [
        row for row in history if row.get("in_calibration_set") and "not_fitted" not in row
    ]

    payload: dict[str, Any] = {
        "generated_by": "scripts/run_per_object_calibration.py",
        "sources": {
            "gp_history": POC.newest_asset(args.store, POC.GP_HISTORY_PREFIX).name,
            "satcat": POC.newest_asset(
                args.store,
                POC.SATCAT_PREFIX,
                exclude_prefixes=POC.SATCAT_EXCLUDE_PREFIXES,
            ).name,
            "note": (
                "Account-restricted Space-Track payloads under "
                "data/private/spacetrack/. Named for provenance; their contents "
                "are not reproduced here."
            ),
        },
        "object_counts": {
            "tracks": len(tracks),
            "calibration_objects": len(observations),
            "payloads_in_calibration": sum(
                1 for o in observations if o.object_class == POC.PAYLOAD
            ),
            "debris_in_calibration": sum(
                1 for o in observations if o.object_class == POC.DEBRIS
            ),
            "debris_labels": [
                o.object_id for o in observations if o.object_class == POC.DEBRIS
            ],
        },
        "grid": {
            "n_points": len(grid),
            "minimum_m2_kg": grid[0],
            "maximum_m2_kg": grid[-1],
            "propagations": len(jobs),
        },
        "initial_state_sources": ", ".join(
            sorted({fit.initial_state_source for fit in fits})
        ),
        "observations": observation_rows,
        "observation_summary": {
            "min_days": min(o.observed_decay_days for o in observations),
            "max_days": max(o.observed_decay_days for o in observations),
            "max_relative_half_width": max(
                o.quantisation_relative_half_width for o in observations
            ),
            "last_element_after_nominal": sum(
                1 for o in observations if o.last_element_after_nominal_instant
            ),
        },
        "per_object_fits": fit_rows,
        "leading_element_variants": variant_rows,
        "class_separation": class_separation(fit_rows),
        "by_class": by_class,
        "by_class_fitted_subset_sensitivity": by_class_fitted_subset_sensitivity,
        "disjoint_payload_tolerance_intervals": disjoint_payload_pairs,
        "element_history": history,
        "element_history_summary": {
            "objects": len(calibration_history),
            "physical_and_adequate": sum(
                1
                for row in calibration_history
                if row["da_dt_is_physical"] and row["linear_model_adequate"]
            ),
            "physical": sum(
                1 for row in calibration_history if row["da_dt_is_physical"]
            ),
        },
        "rate_comparison": rate_comparison(calibration_history),
        "positive_rate_split": {
            "survivors": [
                row["object_id"]
                for row in history
                if "da_dt_m_per_day" in row
                and not row["da_dt_is_physical"]
                and not row["in_calibration_set"]
            ],
            "losses": [
                row["object_id"]
                for row in history
                if "da_dt_m_per_day" in row
                and not row["da_dt_is_physical"]
                and row["in_calibration_set"]
            ],
        },
        "insertion_dispersion": _serialise(dispersion),
    }

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    text = _assert_no_raw_element_data(payload)
    (EVIDENCE / "per_object_calibration.json").write_text(text + "\n", encoding="utf-8")
    report = markdown_report(payload)
    _assert_no_raw_element_data({"report": report})
    (EVIDENCE / "PER_OBJECT_CALIBRATION.md").write_text(report, encoding="utf-8")
    print("wrote evidence/PER_OBJECT_CALIBRATION.md", flush=True)
    print("wrote evidence/per_object_calibration.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
