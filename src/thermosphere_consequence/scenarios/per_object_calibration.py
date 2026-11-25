"""Per-object drag calibration from authenticated Space-Track element histories.

WHAT THIS MODULE EXISTS TO CORRECT.

``validation.calibration_audit`` established that the previous calibration
could not, even in principle, carry per-object information. Every object was
propagated from ONE shared published insertion state (perigee 210 km, apogee
338 km, inclination 53.22 deg) through ONE atmosphere, so the shared-parameter
model predicted the SAME decay time for all of them. When a model's prediction
is a constant, its leave-one-out residual is exactly N/(N-1) times its
in-sample residual whatever the physics does, and its skill against a
constant-mean baseline is exactly zero. Both were observed: 4.4997/4.0497 =
10/9. The per-object estimator that was published instead was worse in a
different way — one free parameter per object, ten parameters for ten
observations, a residual identically zero by construction and no definable
hold-out at all.

That was a consequence of having no per-object data. An authenticated
Space-Track account supplies element-set HISTORIES for the objects that
reentered, so each object now has ITS OWN first tracked state, ITS OWN
trajectory and ITS OWN observed semi-major-axis decay. The model's prediction
therefore varies with the object, the arithmetic identity is no longer forced,
and the leave-one-out ratio becomes a measurement of predictive skill rather
than an artefact of the estimator's shape.

WHAT HAS NOT CHANGED, AND MUST NOT BE QUIETLY UNDONE.

  * The decay ANCHOR is still the catalogued decay DATE at calendar-day
    resolution, so it still carries +/-0.5 d. ``evidence/SPACETRACK_INGESTION.md``
    established that every minute-resolution ``DECAY_EPOCH`` on Space-Track is
    ``MSG_TYPE=Prediction`` — a TIP forecast with a stated 1-1380 minute
    uncertainty window — while every ``MSG_TYPE=Historical`` record is exactly
    midnight. Several of those forecasts were contradicted by the historical
    record that followed them. A forecast is not an observation and is not
    substituted for one here.
  * Density and C_d*A/m remain degenerate. Drag acceleration contains them only
    as the product ``B_inv * rho``, so a per-object initial state sharpens WHICH
    trajectory is flown, not WHICH factor of that product is measured.
  * Mass, area and drag coefficient remain unseparated. ``spacecraft_for``
    holds mass fixed and solves area from the parameter precisely because only
    the combination enters the equations of motion; the mass number it uses is
    inert and is NOT a claim about any object, which matters here because four
    of the ten storm-window objects are launch DEBRIS rather than spacecraft.

TERMINOLOGY, used strictly and never interchanged.
``inverse_ballistic_coefficient_m2_kg`` is C_d*A/m in m^2/kg. It is NOT a
ballistic coefficient. The conventional ``ballistic_coefficient_kg_m2`` is
B = m/(C_d*A) in kg/m^2, its reciprocal. See ``domain.drag_parameters``.

LICENCE. The element histories this module reads are retrieved under a
per-user Space-Track account whose agreement restricts redistribution of the
raw catalogue. Every value this module RETURNS is derived — a fitted
parameter, a residual, a rate, a difference, a count. No raw element set, TLE
line or verbatim record is emitted, and callers writing to ``evidence/`` must
keep it that way.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

from scipy.optimize import minimize_scalar

from ..domain.constants import MU_EARTH, R_EARTH_EQUATORIAL
from ..domain.temporal import ensure_utc, format_utc
from ..propagation.propagator import (
    DensityFunction,
    DragPropagator,
    OrbitState,
    SpacecraftProperties,
    state_from_perigee_apogee,
)
from ..propagation.sgp4_validation import propagate_tle
from ..scenarios.ballistic_inversion import DecayPoint
from ..validation.calibration_audit import (
    CurveCoverageError,
    predicted_decay_days,
)

__all__ = [
    "DEFAULT_DRAG_COEFFICIENT",
    "DEFAULT_DURATION_DAYS",
    "DEFAULT_INERT_MASS_KG",
    "DEFAULT_MAX_STEP_S",
    "DEFAULT_PARAMETER_GRID_M2_KG",
    "DEFAULT_SAMPLE_INTERVAL_S",
    "DECAY_DATE_HALF_WIDTH_DAYS",
    "ElementHistoryDecay",
    "IDENTITY_RELATIVE_TOLERANCE",
    "InitialState",
    "DEBRIS",
    "InsufficientElementsError",
    "InsertionComparison",
    "InsertionDispersion",
    "PerObjectLeaveOneOutRecord",
    "MEAN_ELEMENT_AMBIGUITY_M",
    "OTHER",
    "PAYLOAD",
    "ObjectClassification",
    "ObjectDecayCurve",
    "ObjectTrack",
    "PUBLISHED_INSERTION_APOGEE_M",
    "PUBLISHED_INSERTION_INCLINATION_DEG",
    "PUBLISHED_INSERTION_PERIGEE_M",
    "PerObjectFit",
    "PerObjectLeaveOneOut",
    "SharedObjectFit",
    "compare_to_shared_insertion",
    "curve_from_fit",
    "decay_curve_for_object",
    "decay_from_element_history",
    "fit_per_object",
    "fit_shared",
    "initial_state_from_first_element",
    "leave_one_out",
    "load_object_classes",
    "newest_asset",
    "load_object_tracks",
    "parameter_grid",
    "propagated_decay",
    "spacecraft_for",
]

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

#: An object with one element set states a position and nothing about how that
#: position changed, so there is no trajectory to fit and no initial state whose
#: consequences can be checked against anything.
MIN_ELEMENTS_FOR_A_TRACK = 2

#: SGP4 mean elements are not osculating elements: the same physical orbit
#: expressed as Brouwer mean elements and as instantaneous elements differs at
#: the kilometre level. Five kilometres is a deliberately conservative multiple,
#: used as the threshold above which a change between two element sets cannot be
#: explained by that ambiguity and must be either real or a bad fit.
MEAN_ELEMENT_AMBIGUITY_M = 5_000.0

#: Catalogued decay dates carry calendar-day resolution, so the decay instant
#: lies anywhere inside the recorded day: +/- half a day about its midpoint.
DECAY_DATE_HALF_WIDTH_DAYS = 0.5

#: The fleet-level insertion orbit the previous calibration applied identically
#: to every object (Guarnieri et al. 2025, doi:10.5194/npg-32-75-2025). Restated
#: here so ``compare_to_shared_insertion`` can measure against it without
#: importing the event layer, which would tie this module to one launch.
PUBLISHED_INSERTION_PERIGEE_M = 210_000.0
PUBLISHED_INSERTION_APOGEE_M = 338_000.0
PUBLISHED_INSERTION_INCLINATION_DEG = 53.22

#: Propagation settings, matched to the committed calibration sweep so a decay
#: time computed here is comparable to one computed there rather than merely
#: similar.
DEFAULT_DURATION_DAYS = 45.0
DEFAULT_SAMPLE_INTERVAL_S = 3600.0
DEFAULT_MAX_STEP_S = 90.0
DEFAULT_DRAG_COEFFICIENT = 2.4

#: Mass is INERT. Area is solved from the fitted parameter at this mass and this
#: drag coefficient, so the trajectory depends only on C_d*A/m and the value
#: below cancels exactly. It is named "inert" rather than "nominal" because four
#: of the storm-window objects are launch debris, for which a spacecraft mass
#: would be a false claim rather than an approximation.
DEFAULT_INERT_MASS_KG = 297.0

#: Fractional deviation from N/(N-1) beyond which the leave-one-out ratio is no
#: longer the arithmetic identity of a constant-prediction model. Set well above
#: optimiser noise (the fit converges to ~1e-7 relative in the parameter) and
#: far below any difference a real per-object model would produce.
IDENTITY_RELATIVE_TOLERANCE = 1.0e-3

#: Absolute tolerance on ln(B_inv) for the bounded scalar minimisation, matching
#: ``validation.calibration_audit`` so both estimators converge identically.
DEFAULT_LOG_XATOL = 1.0e-10

#: Asset-name prefixes written by ``scripts/fetch_spacetrack.py``.
GP_HISTORY_PREFIX = "gp_history_decayed_"
SATCAT_PREFIX = "satcat_"

#: ``satcat_debut`` is a DIFFERENT query class — first-observation records — and
#: its asset name begins with ``satcat_``. Excluded explicitly so the catalogue
#: is never silently read from the debut query.
SATCAT_EXCLUDE_PREFIXES: tuple[str, ...] = ("satcat_debut_",)

_GOLDEN_SECTION_FRACTION = 0.3819660112501051


class InsufficientElementsError(ValueError):
    """Raised when an object has too few element sets to form a track."""


def parameter_grid(
    minimum_m2_kg: float = 0.004, maximum_m2_kg: float = 0.5, n_points: int = 61
) -> tuple[float, ...]:
    """A geometric grid of C_d*A/m in m^2/kg.

    Geometric rather than linear because decay time is close to a power law in
    C_d*A/m, so equal ratios give equal resolution in the fitted value across
    the whole range instead of crowding it at the fast end.
    """
    if minimum_m2_kg <= 0 or maximum_m2_kg <= minimum_m2_kg:
        raise ValueError(
            f"grid needs 0 < minimum < maximum, got {minimum_m2_kg} and {maximum_m2_kg}"
        )
    if n_points < 2:
        raise ValueError(f"grid needs at least two points, got {n_points}")
    step = (math.log(maximum_m2_kg) - math.log(minimum_m2_kg)) / (n_points - 1)
    return tuple(math.exp(math.log(minimum_m2_kg) + i * step) for i in range(n_points))


DEFAULT_PARAMETER_GRID_M2_KG = parameter_grid()


# --------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ObjectTrack:
    """One object's element-set history, as per-epoch parallel sequences.

    Every sequence is indexed by element set and ordered by epoch. Perigee and
    apogee are DERIVED here from mean motion and eccentricity rather than read
    from the catalogue's own ``PERIAPSIS``/``APOAPSIS`` fields, so they carry
    this project's Earth radius and this project's gravitational parameter and
    are directly comparable with everything else it computes.

    The semi-major axis obtained by inverting Kepler's third law on an SGP4
    MEAN motion is a mean (Brouwer/Kozai) semi-major axis, not an osculating
    one. Its absolute value therefore differs from an instantaneous semi-major
    axis at the kilometre level; its DERIVATIVE over many revolutions is
    dominated by real energy loss, which is why ``decay_from_element_history``
    reports a rate rather than a value.

    ``first_tle_lines`` is held only so the first state can be produced through
    SGP4, which is the theory those mean elements belong to. It is never
    serialised: TLE lines are raw catalogue records and may not be
    redistributed.
    """

    norad_id: int
    object_id: str
    epochs_utc: tuple[_dt.datetime, ...]
    mean_motion_rev_per_day: tuple[float, ...]
    eccentricity: tuple[float, ...]
    inclination_deg: tuple[float, ...]
    raan_deg: tuple[float, ...]
    argument_of_perigee_deg: tuple[float, ...]
    mean_anomaly_deg: tuple[float, ...]
    bstar_per_earth_radius: tuple[float, ...]
    semi_major_axis_m: tuple[float, ...]
    perigee_altitude_m: tuple[float, ...]
    apogee_altitude_m: tuple[float, ...]
    tle_lines: tuple[tuple[str, str] | None, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.epochs_utc)
        if n < MIN_ELEMENTS_FOR_A_TRACK:
            raise InsufficientElementsError(
                f"object {self.object_id} (NORAD {self.norad_id}) has {n} element "
                f"set(s); at least {MIN_ELEMENTS_FOR_A_TRACK} are needed to form a "
                "track, because one element set states a position and nothing "
                "about how it changed, so there is nothing to fit"
            )
        lengths = {
            len(self.mean_motion_rev_per_day),
            len(self.eccentricity),
            len(self.inclination_deg),
            len(self.raan_deg),
            len(self.argument_of_perigee_deg),
            len(self.mean_anomaly_deg),
            len(self.bstar_per_earth_radius),
            len(self.semi_major_axis_m),
            len(self.perigee_altitude_m),
            len(self.apogee_altitude_m),
        }
        if lengths != {n}:
            raise ValueError(
                f"object {self.object_id}: per-epoch sequences have lengths "
                f"{sorted(lengths | {n})}; they must all match the {n} epochs"
            )
        if self.tle_lines and len(self.tle_lines) != n:
            raise ValueError(
                f"object {self.object_id}: {len(self.tle_lines)} TLE entries for "
                f"{n} epochs"
            )
        for i in range(1, n):
            if self.epochs_utc[i] <= self.epochs_utc[i - 1]:
                raise ValueError(
                    f"object {self.object_id}: element epochs are not strictly "
                    f"increasing at index {i} "
                    f"({format_utc(self.epochs_utc[i - 1])} then "
                    f"{format_utc(self.epochs_utc[i])}); sort and de-duplicate "
                    "before constructing a track"
                )

    @property
    def n_elements(self) -> int:
        return len(self.epochs_utc)

    @property
    def first_epoch(self) -> _dt.datetime:
        return self.epochs_utc[0]

    @property
    def last_epoch(self) -> _dt.datetime:
        return self.epochs_utc[-1]

    @property
    def tracked_span_days(self) -> float:
        return (self.last_epoch - self.first_epoch).total_seconds() / 86400.0

    @property
    def semi_major_axis_rises_m(self) -> tuple[tuple[int, float], ...]:
        """Consecutive element pairs whose semi-major axis went UP, with the rise.

        A coasting object under drag loses energy monotonically over a
        revolution-averaged mean element, so a rise larger than the
        mean-element ambiguity is not physics: it is one of the two element
        sets being a poor fit. Reported as a diagnostic rather than corrected,
        because which of the pair is wrong is not decidable from the pair.
        """
        out: list[tuple[int, float]] = []
        for i in range(1, self.n_elements):
            rise = self.semi_major_axis_m[i] - self.semi_major_axis_m[i - 1]
            if rise > MEAN_ELEMENT_AMBIGUITY_M:
                out.append((i - 1, rise))
        return tuple(out)

    @property
    def leading_element_is_inconsistent(self) -> bool:
        """True when element 0 sits non-physically BELOW element 1.

        This matters to the calibration specifically: the initial state comes
        from element 0, so a bad element 0 puts the whole propagation on an
        orbit the object was never in, and every downstream number inherits it.
        """
        return any(index == 0 for index, _ in self.semi_major_axis_rises_m)

    def first_consistent_element_index(self) -> int:
        """Index of the first element not immediately followed by a rise.

        Used only for a LABELLED sensitivity: the headline calibration uses
        element 0 as specified, and a run from a later element is reported as a
        separate, named variant, never silently substituted.
        """
        rising = {index for index, _ in self.semi_major_axis_rises_m}
        for index in range(self.n_elements - 1):
            if index not in rising:
                return index
        return self.n_elements - 1


def _semi_major_axis_m(mean_motion_rev_per_day: float) -> float:
    """Kepler's third law on an SGP4 MEAN motion, in metres."""
    if mean_motion_rev_per_day <= 0:
        raise ValueError(f"mean motion must be positive, got {mean_motion_rev_per_day} rev/day")
    n_rad_s = mean_motion_rev_per_day * 2.0 * math.pi / 86400.0
    return float((MU_EARTH.value / (n_rad_s * n_rad_s)) ** (1.0 / 3.0))


def newest_asset(
    store_path: pathlib.Path, prefix: str, *, exclude_prefixes: Sequence[str] = ()
) -> pathlib.Path:
    """The most recent stamped payload with a given prefix.

    ``fetch_spacetrack.py`` stamps every asset id with its retrieval time
    precisely so a re-fetch never overwrites an earlier observation, which
    leaves several generations on disk. Sorting by name orders them by that
    stamp, so the newest is the last.

    ``exclude_prefixes`` exists because one query class's name is a prefix of
    another's: ``satcat_debut_2022-010`` starts with ``satcat_``, and sorts
    AFTER ``satcat_2022-010``, so a plain prefix match would silently select the
    debut records instead of the catalogue.
    """
    if store_path.is_file():
        return store_path
    if not store_path.is_dir():
        raise FileNotFoundError(
            f"{store_path} is neither a stored payload nor a directory holding "
            "one; authenticated Space-Track assets live under data/private/spacetrack"
        )
    candidates = sorted(
        path
        for path in store_path.glob(f"{prefix}*.json")
        if not path.name.endswith(".meta.json")
        and not any(path.name.startswith(other) for other in exclude_prefixes)
    )
    if not candidates:
        raise FileNotFoundError(
            f"no {prefix}*.json asset under {store_path}. Retrieve it with "
            "scripts/fetch_spacetrack.py under your own Space-Track account; "
            "this repository cannot redistribute it."
        )
    return candidates[-1]


def load_object_tracks(store_path: pathlib.Path | str) -> tuple[ObjectTrack, ...]:
    """Read the authenticated GP history into one track per object.

    ``store_path`` is either the private store directory, in which case the
    most recently stamped ``gp_history_decayed_*`` payload is used, or one such
    payload directly.

    Records are grouped by NORAD id and sorted by epoch. Duplicate epochs are
    real and common — the same element set is re-issued under a new ``GP_ID``
    when the catalogue file is rebuilt — so the highest ``GP_ID`` at each epoch
    wins, which keeps the latest statement and leaves the epoch sequence
    strictly increasing.

    An object with fewer than two element sets is REFUSED by name rather than
    silently dropped: a caller expecting a fleet of tracks must find out that
    one is missing, and a caller expecting to fit that object must find out why
    it cannot be fitted.
    """
    payload_path = newest_asset(pathlib.Path(store_path), GP_HISTORY_PREFIX)
    records = json.loads(payload_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(
            f"{payload_path} does not hold a list of element sets; Space-Track "
            f"returned {type(records).__name__}"
        )

    grouped: dict[int, dict[_dt.datetime, dict[str, object]]] = {}
    designators: dict[int, str] = {}
    for record in records:
        norad = int(str(record["NORAD_CAT_ID"]))
        epoch = ensure_utc(
            _dt.datetime.fromisoformat(str(record["EPOCH"])).replace(tzinfo=_dt.UTC),
            "EPOCH",
        )
        designators[norad] = str(record["OBJECT_ID"])
        existing = grouped.setdefault(norad, {}).get(epoch)
        if existing is None or int(str(record["GP_ID"])) > int(str(existing["GP_ID"])):
            grouped[norad][epoch] = record

    tracks: list[ObjectTrack] = []
    for norad in sorted(grouped):
        ordered = [grouped[norad][epoch] for epoch in sorted(grouped[norad])]
        if len(ordered) < MIN_ELEMENTS_FOR_A_TRACK:
            raise InsufficientElementsError(
                f"object {designators[norad]} (NORAD {norad}) has "
                f"{len(ordered)} element set(s) in {payload_path.name}; at least "
                f"{MIN_ELEMENTS_FOR_A_TRACK} are needed to form a track"
            )
        mean_motion = tuple(float(str(r["MEAN_MOTION"])) for r in ordered)
        eccentricity = tuple(float(str(r["ECCENTRICITY"])) for r in ordered)
        sma = tuple(_semi_major_axis_m(n) for n in mean_motion)
        re = R_EARTH_EQUATORIAL.value
        tracks.append(
            ObjectTrack(
                norad_id=norad,
                object_id=designators[norad],
                epochs_utc=tuple(sorted(grouped[norad])),
                mean_motion_rev_per_day=mean_motion,
                eccentricity=eccentricity,
                inclination_deg=tuple(float(str(r["INCLINATION"])) for r in ordered),
                raan_deg=tuple(float(str(r["RA_OF_ASC_NODE"])) for r in ordered),
                argument_of_perigee_deg=tuple(
                    float(str(r["ARG_OF_PERICENTER"])) for r in ordered
                ),
                mean_anomaly_deg=tuple(float(str(r["MEAN_ANOMALY"])) for r in ordered),
                bstar_per_earth_radius=tuple(float(str(r["BSTAR"])) for r in ordered),
                semi_major_axis_m=sma,
                perigee_altitude_m=tuple(
                    a * (1.0 - e) - re for a, e in zip(sma, eccentricity, strict=True)
                ),
                apogee_altitude_m=tuple(
                    a * (1.0 + e) - re for a, e in zip(sma, eccentricity, strict=True)
                ),
                tle_lines=tuple(
                    (str(r["TLE_LINE1"]), str(r["TLE_LINE2"]))
                    if r.get("TLE_LINE1") and r.get("TLE_LINE2")
                    else None
                    for r in ordered
                ),
            )
        )
    return tuple(tracks)


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

PAYLOAD = "PAYLOAD"
DEBRIS = "DEBRIS"
OTHER = "OTHER"


@dataclass(frozen=True, slots=True)
class ObjectClassification:
    """What kind of object the catalogue says this is.

    Carried because the shared-parameter fit presumes one population. A launch
    debris fragment and a satellite bus do not share a mass, a projected area
    or an attitude behaviour, so a fit across both is fitting a MIXTURE and
    reporting its mean. The class is derived from the catalogue's own
    ``OBJECT_TYPE`` rather than from a hard-coded list of identifiers, so it
    stays correct if the catalogue is revised; ``object_name`` is retained as
    corroboration and is never the deciding field.
    """

    norad_id: int
    object_id: str
    object_name: str
    object_type: str
    object_class: str
    decay_date: _dt.date | None
    classification_source: str

    @property
    def is_payload(self) -> bool:
        return self.object_class == PAYLOAD

    @property
    def is_debris(self) -> bool:
        return self.object_class == DEBRIS


def load_object_classes(
    store_path: pathlib.Path | str,
) -> tuple[ObjectClassification, ...]:
    """Read PAYLOAD / DEBRIS classes out of the authenticated SATCAT."""
    payload_path = newest_asset(
        pathlib.Path(store_path),
        SATCAT_PREFIX,
        exclude_prefixes=SATCAT_EXCLUDE_PREFIXES,
    )
    records = json.loads(payload_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(
            f"{payload_path} does not hold a list of catalogue records; "
            f"Space-Track returned {type(records).__name__}"
        )
    out: list[ObjectClassification] = []
    for record in sorted(records, key=lambda r: int(str(r["NORAD_CAT_ID"]))):
        raw_type = str(record.get("OBJECT_TYPE") or "").strip().upper()
        if raw_type == PAYLOAD:
            object_class = PAYLOAD
        elif raw_type == DEBRIS:
            object_class = DEBRIS
        else:
            object_class = OTHER
        decay_text = record.get("DECAY")
        out.append(
            ObjectClassification(
                norad_id=int(str(record["NORAD_CAT_ID"])),
                object_id=str(record["OBJECT_ID"]),
                object_name=str(record.get("OBJECT_NAME") or "").strip(),
                object_type=raw_type or "unknown",
                object_class=object_class,
                decay_date=(
                    _dt.date.fromisoformat(str(decay_text)) if decay_text else None
                ),
                classification_source=(
                    f"Space-Track SATCAT OBJECT_TYPE, asset {payload_path.name}"
                ),
            )
        )
    return tuple(out)


# --------------------------------------------------------------------------
# Initial state
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InitialState:
    """A per-object Cartesian state, and how it was obtained."""

    norad_id: int
    object_id: str
    element_index: int
    epoch_utc: _dt.datetime
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    source: str
    perigee_altitude_m: float
    apogee_altitude_m: float
    inclination_deg: float
    note: str


def _true_anomaly_from_mean(mean_anomaly_rad: float, eccentricity: float) -> float:
    """Solve Kepler's equation, then convert eccentric to true anomaly."""
    m = math.remainder(mean_anomaly_rad, 2.0 * math.pi)
    e = eccentricity
    eccentric = m if e < 0.8 else math.pi
    for _ in range(60):
        f = eccentric - e * math.sin(eccentric) - m
        df = 1.0 - e * math.cos(eccentric)
        step = f / df
        eccentric -= step
        if abs(step) < 1.0e-14:
            break
    else:  # pragma: no cover - Newton on Kepler converges well below e = 0.1
        raise RuntimeError(
            f"Kepler's equation did not converge for M={mean_anomaly_rad} rad, e={e}"
        )
    return 2.0 * math.atan2(
        math.sqrt(1.0 + e) * math.sin(0.5 * eccentric),
        math.sqrt(1.0 - e) * math.cos(0.5 * eccentric),
    )


def initial_state_from_first_element(
    track: ObjectTrack, *, element_index: int = 0
) -> InitialState:
    """A per-object Cartesian state from that object's OWN tracked element set.

    This replaces the shared published insertion orbit that every object was
    previously given. WHICH ROUTE WAS USED IS RECORDED ON THE RESULT and must
    be read, because the two are not equivalent:

      * ``sgp4_tle`` — the element set carried TLE lines, so the state is
        produced by SGP4 at the element's own epoch. This is the correct route:
        SGP4 mean elements are only meaningful inside the theory that defines
        them, and evaluating that theory at its own epoch is the one operation
        guaranteed to reproduce the orbit the catalogue is describing. The
        state is TEME of date; the Cowell integrator treats its frame as
        inertial and omits precession and nutation, which over days is far
        below the differences being measured.

      * ``mean_elements`` — no TLE lines were present, so the state is built
        from the mean elements as though they were osculating (Kepler's third
        law for the semi-major axis, Kepler's equation for the anomaly). THIS
        IS OSCULATING-INCONSISTENT AT THE ~KM LEVEL: a Brouwer mean element set
        and the instantaneous orbit it summarises differ by the short-period
        terms SGP4 would have added back, of order one to several kilometres in
        radius. It is a fallback, not an equivalent.

    ``element_index`` defaults to 0, the first tracked element, which is what
    the calibration uses. A non-zero index exists only so a caller can run a
    LABELLED sensitivity for an object whose leading element is inconsistent
    with its own subsequent history; it must never be substituted silently.
    """
    if not 0 <= element_index < track.n_elements:
        raise IndexError(
            f"object {track.object_id} has {track.n_elements} element sets; "
            f"index {element_index} is out of range"
        )

    epoch = track.epochs_utc[element_index]
    lines = track.tle_lines[element_index] if track.tle_lines else None
    if lines is not None:
        _, position, velocity = propagate_tle(lines[0], lines[1], [epoch])[0]
        source = "sgp4_tle"
        note = (
            "SGP4 evaluated at the element set's own epoch, which is the only "
            "operation that reproduces the orbit these mean elements describe. "
            "State is TEME of date; the integrator treats its frame as inertial."
        )
    else:
        a = track.semi_major_axis_m[element_index]
        e = track.eccentricity[element_index]
        re = R_EARTH_EQUATORIAL.value
        nu = _true_anomaly_from_mean(
            math.radians(track.mean_anomaly_deg[element_index]), e
        )
        r_vec, v_vec = state_from_perigee_apogee(
            a * (1.0 - e) - re,
            a * (1.0 + e) - re,
            math.radians(track.inclination_deg[element_index]),
            raan_rad=math.radians(track.raan_deg[element_index]),
            argument_of_perigee_rad=math.radians(
                track.argument_of_perigee_deg[element_index]
            ),
            true_anomaly_rad=nu,
        )
        position = (float(r_vec[0]), float(r_vec[1]), float(r_vec[2]))
        velocity = (float(v_vec[0]), float(v_vec[1]), float(v_vec[2]))
        source = "mean_elements"
        note = (
            "No TLE lines were present, so the state was built from the MEAN "
            "elements treated as osculating. That is OSCULATING-INCONSISTENT at "
            "the ~km level: the short-period terms SGP4 would restore are "
            "absent. Treat this state as approximate."
        )

    return InitialState(
        norad_id=track.norad_id,
        object_id=track.object_id,
        element_index=element_index,
        epoch_utc=epoch,
        position_m=position,
        velocity_m_s=velocity,
        source=source,
        perigee_altitude_m=track.perigee_altitude_m[element_index],
        apogee_altitude_m=track.apogee_altitude_m[element_index],
        inclination_deg=track.inclination_deg[element_index],
        note=note,
    )


# --------------------------------------------------------------------------
# Forward runs
# --------------------------------------------------------------------------


def spacecraft_for(
    inverse_ballistic_coefficient_m2_kg: float, *, label: str
) -> SpacecraftProperties:
    """Spacecraft properties carrying one C_d*A/m and nothing else.

    Mass is held at an inert constant and area is solved from it, because the
    equations of motion contain only the combination. Any mass would give the
    same trajectory; naming one is a bookkeeping convenience and NOT a
    statement about the object, which is the only defensible position for the
    debris fragments in this set.
    """
    if inverse_ballistic_coefficient_m2_kg <= 0:
        raise ValueError(
            "inverse ballistic coefficient must be positive, got "
            f"{inverse_ballistic_coefficient_m2_kg} m^2/kg"
        )
    return SpacecraftProperties(
        mass_kg=DEFAULT_INERT_MASS_KG,
        reference_area_m2=(
            inverse_ballistic_coefficient_m2_kg
            * DEFAULT_INERT_MASS_KG
            / DEFAULT_DRAG_COEFFICIENT
        ),
        drag_coefficient=DEFAULT_DRAG_COEFFICIENT,
        name=label,
    )


def propagated_decay(
    track: ObjectTrack,
    density_function: DensityFunction,
    inverse_ballistic_coefficient_m2_kg: float,
    *,
    element_index: int = 0,
    duration_days: float = DEFAULT_DURATION_DAYS,
    sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S,
    max_step_s: float = DEFAULT_MAX_STEP_S,
) -> DecayPoint:
    """Propagate ONE object from ITS OWN initial state at one C_d*A/m."""
    initial = initial_state_from_first_element(track, element_index=element_index)
    propagator = DragPropagator(
        density_function,
        spacecraft_for(
            inverse_ballistic_coefficient_m2_kg,
            label=f"{track.object_id} B_inv={inverse_ballistic_coefficient_m2_kg:.6f}",
        ),
        include_j2=True,
    )
    result = propagator.propagate(
        OrbitState(initial.epoch_utc, initial.position_m, initial.velocity_m_s),
        duration_days,
        sample_interval_s=sample_interval_s,
        max_step_s=max_step_s,
    )
    return DecayPoint(
        inverse_ballistic_coefficient=inverse_ballistic_coefficient_m2_kg,
        decay_days=result.decay_days,
        final_perigee_km=result.perigee_altitude_m[-1] / 1000.0,
        reentered=result.reentered,
    )


def decay_curve_for_object(
    track: ObjectTrack,
    density_function: DensityFunction,
    *,
    grid_m2_kg: Sequence[float] = DEFAULT_PARAMETER_GRID_M2_KG,
    element_index: int = 0,
    duration_days: float = DEFAULT_DURATION_DAYS,
    sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S,
    max_step_s: float = DEFAULT_MAX_STEP_S,
) -> tuple[DecayPoint, ...]:
    """This object's own decay-versus-parameter curve.

    Sequential by design. Producing one curve costs tens of propagations, and
    the parallelism belongs in the caller, which can spread every
    (object, parameter) pair across a pool at once rather than one object at a
    time.
    """
    if not grid_m2_kg:
        raise ValueError("decay curve needs at least one parameter value")
    return tuple(
        propagated_decay(
            track,
            density_function,
            b,
            element_index=element_index,
            duration_days=duration_days,
            sample_interval_s=sample_interval_s,
            max_step_s=max_step_s,
        )
        for b in grid_m2_kg
    )


# --------------------------------------------------------------------------
# Per-object fit
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PerObjectFit:
    """C_d*A/m fitted to ONE object's decay, from ITS OWN initial state.

    Still one free parameter against one observation, so ``residual_days`` is
    zero whenever the observation falls inside the object's computed decay
    range: this fit is SATURATED exactly as the published one was. What has
    changed is not this number's degrees of freedom but the fact that the
    objects are now distinguishable, which is what makes ``fit_shared`` and
    ``leave_one_out`` mean something. A non-zero residual here is therefore not
    noise — it means the fit sat on a bound and the note says so.
    """

    norad_id: int
    object_id: str
    object_class: str
    n_elements: int
    element_index: int
    initial_state_source: str
    initial_perigee_altitude_m: float
    initial_apogee_altitude_m: float
    observed_decay_days: float
    fitted_inverse_ballistic_coefficient_m2_kg: float | None
    predicted_decay_days: float | None
    residual_days: float | None
    envelope_low_m2_kg: float | None
    envelope_high_m2_kg: float | None
    curve_decay_range_days: tuple[float, float] | None
    note: str

    @property
    def ballistic_coefficient_kg_m2(self) -> float | None:
        """The conventional B = m/(C_d*A) in kg/m^2, for readers expecting it."""
        value = self.fitted_inverse_ballistic_coefficient_m2_kg
        return None if value is None else 1.0 / value


def _curve_decay_range(curve: Sequence[DecayPoint]) -> tuple[float, float]:
    """Shortest and longest decay time among the reentering points, in days."""
    decays = [p.decay_days for p in curve if p.reentered and p.decay_days is not None]
    if len(decays) < 2:
        raise CurveCoverageError(
            f"decay curve has {len(decays)} reentering point(s); at least two are "
            "needed to bracket an observation"
        )
    return (min(decays), max(decays))


def _invert_on_curve(
    track: ObjectTrack, curve: Sequence[DecayPoint], observed_days: float
) -> float:
    """The C_d*A/m whose modelled decay equals ``observed_days``.

    Root-found through the same bounded-Brent-over-ln(B) minimisation of a
    squared residual that ``validation.calibration_audit`` uses, so a
    single-object fit here and a shared fit there are the SAME estimator
    evaluated on different data rather than two estimators being compared.
    """
    return fit_shared(
        (
            ObjectDecayCurve(
                norad_id=track.norad_id,
                object_id=track.object_id,
                object_class="unclassified",
                n_elements=track.n_elements,
                observed_decay_days=observed_days,
                curve=tuple(curve),
            ),
        )
    ).fitted_inverse_ballistic_coefficient_m2_kg


def fit_per_object(
    track: ObjectTrack,
    density_function: DensityFunction | None,
    *,
    observed_decay_days: float,
    object_class: str = "unclassified",
    curve: Sequence[DecayPoint] | None = None,
    grid_m2_kg: Sequence[float] = DEFAULT_PARAMETER_GRID_M2_KG,
    element_index: int = 0,
    quantisation_half_width_days: float = DECAY_DATE_HALF_WIDTH_DAYS,
    duration_days: float = DEFAULT_DURATION_DAYS,
    sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S,
    max_step_s: float = DEFAULT_MAX_STEP_S,
) -> PerObjectFit:
    """Fit C_d*A/m for ONE object against ITS OWN observed decay.

    ``observed_decay_days`` is measured from the epoch of the element set the
    initial state came from, NOT from launch and NOT from deployment. That
    removes the epoch-alignment error the previous calibration carried, in
    which a lifetime measured from midnight on the launch date was compared
    against a propagation started 0.7694 d later.

    ``curve`` may be supplied when the caller has already produced this
    object's decay-versus-parameter curve in a process pool; otherwise it is
    computed here, which costs one propagation per grid point.

    The envelope is the refit at ``observed_decay_days`` plus and minus the
    calendar-day half width. For an object whose tracked lifetime is under a
    day that envelope is enormous in relative terms, and reporting it is the
    point: a per-object initial state SHORTENS the observable without
    sharpening the anchor, so the day quantisation matters more here than it
    did against a lifetime measured from launch.
    """
    if observed_decay_days <= 0:
        raise ValueError(
            f"object {track.object_id}: observed decay must be positive, got "
            f"{observed_decay_days} days"
        )
    if curve is None:
        if density_function is None:
            raise ValueError(
                f"object {track.object_id}: fit_per_object needs either a density "
                "function to propagate with or a precomputed decay curve"
            )
        curve = decay_curve_for_object(
            track,
            density_function,
            grid_m2_kg=grid_m2_kg,
            element_index=element_index,
            duration_days=duration_days,
            sample_interval_s=sample_interval_s,
            max_step_s=max_step_s,
        )

    initial = initial_state_from_first_element(track, element_index=element_index)

    def _result(
        *,
        fitted: float | None,
        predicted: float | None,
        residual: float | None,
        envelope_low: float | None,
        envelope_high: float | None,
        decay_range: tuple[float, float] | None,
        note: str,
    ) -> PerObjectFit:
        return PerObjectFit(
            norad_id=track.norad_id,
            object_id=track.object_id,
            object_class=object_class,
            n_elements=track.n_elements,
            element_index=element_index,
            initial_state_source=initial.source,
            initial_perigee_altitude_m=initial.perigee_altitude_m,
            initial_apogee_altitude_m=initial.apogee_altitude_m,
            observed_decay_days=observed_decay_days,
            fitted_inverse_ballistic_coefficient_m2_kg=fitted,
            predicted_decay_days=predicted,
            residual_days=residual,
            envelope_low_m2_kg=envelope_low,
            envelope_high_m2_kg=envelope_high,
            curve_decay_range_days=decay_range,
            note=note,
        )

    try:
        shortest, longest = _curve_decay_range(curve)
    except CurveCoverageError as error:
        return _result(
            fitted=None,
            predicted=None,
            residual=None,
            envelope_low=None,
            envelope_high=None,
            decay_range=None,
            note=f"not fitted: {error}",
        )

    if not shortest < observed_decay_days < longest:
        return _result(
            fitted=None,
            predicted=None,
            residual=None,
            envelope_low=None,
            envelope_high=None,
            decay_range=(shortest, longest),
            note=(
                f"not fitted: observed {observed_decay_days:.4f} d lies outside "
                f"the computed decay range {shortest:.4f}-{longest:.4f} d from "
                f"this object's own element-{element_index} state (perigee "
                f"{initial.perigee_altitude_m / 1000.0:.1f} km, apogee "
                f"{initial.apogee_altitude_m / 1000.0:.1f} km). No parameter in "
                "the grid reproduces this lifetime from this orbit."
            ),
        )

    fitted = _invert_on_curve(track, curve, observed_decay_days)
    predicted = predicted_decay_days(curve, fitted)

    def _envelope(days: float) -> float | None:
        if days <= 0 or not shortest < days < longest:
            return None
        return _invert_on_curve(track, curve, days)

    low = _envelope(observed_decay_days + quantisation_half_width_days)
    high = _envelope(observed_decay_days - quantisation_half_width_days)

    return _result(
        fitted=fitted,
        predicted=predicted,
        residual=predicted - observed_decay_days,
        envelope_low=low,
        envelope_high=high,
        decay_range=(shortest, longest),
        note=(
            "one parameter against one observation, constrained by "
            f"{track.n_elements} element sets defining the initial state and the "
            "catalogued decay day; residual is zero by construction"
        ),
    )


# --------------------------------------------------------------------------
# Shared fit and leave-one-out
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ObjectDecayCurve:
    """One object reduced to what a shared fit needs: its curve and its datum.

    The curve is THIS OBJECT'S, produced by propagating THIS OBJECT'S first
    tracked state. That is the whole difference from the previous calibration,
    where one curve served every object and the shared fit therefore had no
    per-object information to reconcile.
    """

    norad_id: int
    object_id: str
    object_class: str
    n_elements: int
    observed_decay_days: float
    curve: tuple[DecayPoint, ...]

    def __post_init__(self) -> None:
        if self.observed_decay_days <= 0:
            raise ValueError(
                f"object {self.object_id}: observed decay must be positive, got "
                f"{self.observed_decay_days} days"
            )
        if len(self.curve) < 2:
            raise ValueError(
                f"object {self.object_id}: a decay curve needs at least two "
                f"points, got {len(self.curve)}"
            )


def curve_from_fit(
    fit: PerObjectFit, curve: Sequence[DecayPoint]
) -> ObjectDecayCurve:
    """Pair a per-object fit with the curve it was fitted on."""
    return ObjectDecayCurve(
        norad_id=fit.norad_id,
        object_id=fit.object_id,
        object_class=fit.object_class,
        n_elements=fit.n_elements,
        observed_decay_days=fit.observed_decay_days,
        curve=tuple(curve),
    )


@dataclass(frozen=True, slots=True)
class SharedObjectFit:
    """ONE C_d*A/m fitted across several objects with DIFFERENT initial states.

    This is the estimator the previous audit could only evaluate degenerately.
    There, every object shared an initial state, so the modelled decay
    ``D_i(B)`` did not depend on ``i`` at all and the least-squares solution was
    arithmetically the training mean. Here each object carries its own curve, so
    ``D_i(B)`` differs between objects and the fit has to reconcile them.

    ``predicted_decay_days_by_label`` therefore contains DIFFERENT values, and
    the fact that it does is what makes the leave-one-out exercise informative.
    """

    fitted_inverse_ballistic_coefficient_m2_kg: float
    n_observations: int
    labels: tuple[str, ...]
    predicted_decay_days_by_label: tuple[tuple[str, float], ...]
    residual_days_by_label: tuple[tuple[str, float], ...]
    sum_of_squared_residuals_days2: float
    rmse_days: float
    prediction_spread_days: float
    objective: str
    method: str
    parameter_bounds_m2_kg: tuple[float, float]
    initial_probe_m2_kg: float
    convergence_tolerance_log_b: float
    iterations: int
    converged: bool
    interior: bool
    note: str

    @property
    def ballistic_coefficient_kg_m2(self) -> float:
        return 1.0 / self.fitted_inverse_ballistic_coefficient_m2_kg


def _shared_bounds(objects: Sequence[ObjectDecayCurve]) -> tuple[float, float]:
    """The parameter interval on which EVERY object's curve is defined."""
    lows: list[float] = []
    highs: list[float] = []
    for item in objects:
        usable = sorted(
            p.inverse_ballistic_coefficient
            for p in item.curve
            if p.reentered and p.decay_days is not None
        )
        if len(usable) < 2:
            raise CurveCoverageError(
                f"object {item.object_id} has {len(usable)} reentering point(s) on "
                "its curve; a shared fit cannot use it"
            )
        lows.append(usable[0])
        highs.append(usable[-1])
    lo, hi = max(lows), min(highs)
    if not lo < hi:
        raise CurveCoverageError(
            f"the objects' decay curves do not overlap in C_d*A/m: the tightest "
            f"lower bound is {lo:.6f} m^2/kg and the tightest upper bound is "
            f"{hi:.6f} m^2/kg, so no single shared parameter is defined for all "
            "of them"
        )
    return lo, hi


def fit_shared(
    objects: Sequence[ObjectDecayCurve],
    *,
    xatol: float = DEFAULT_LOG_XATOL,
) -> SharedObjectFit:
    """Fit ONE C_d*A/m across several objects, each from its own initial state.

    Objective: S(B) = sum_i ( D_i(B) - d_i )^2 in squared days, unweighted, no
    prior, no regularisation, with ``D_i`` the log-log interpolant of object
    i's OWN decay curve. Unweighted is a deliberate carry-over from the
    published estimator so the comparison is like for like; it does mean the
    long-lived objects dominate the sum in absolute days.

    Method: bounded Brent over ln B, on the interval where every object's curve
    is defined. If the minimiser lands on a bound, ``interior`` is False and the
    note says so — a value pinned to a bound is not a fit and must not be read
    as one.
    """
    if not objects:
        raise ValueError("cannot fit a shared parameter to zero objects")
    if xatol <= 0:
        raise ValueError(f"convergence tolerance must be positive, got {xatol}")

    b_lo, b_hi = _shared_bounds(objects)

    def objective(log_b: float) -> float:
        b = min(max(math.exp(log_b), b_lo), b_hi)
        return math.fsum(
            (predicted_decay_days(item.curve, b) - item.observed_decay_days) ** 2
            for item in objects
        )

    lo, hi = math.log(b_lo), math.log(b_hi)
    result = minimize_scalar(
        objective, bounds=(lo, hi), method="bounded", options={"xatol": xatol}
    )
    fitted = min(max(math.exp(float(result.x)), b_lo), b_hi)
    predictions = tuple(
        (item.object_id, predicted_decay_days(item.curve, fitted)) for item in objects
    )
    residuals = tuple(
        (item.object_id, predicted - item.observed_decay_days)
        for item, (_, predicted) in zip(objects, predictions, strict=True)
    )
    sse = math.fsum(r * r for _, r in residuals)
    values = [value for _, value in predictions]
    interior = (
        abs(float(result.x) - lo) > 10.0 * xatol
        and abs(float(result.x) - hi) > 10.0 * xatol
    )
    spread = max(values) - min(values)
    return SharedObjectFit(
        fitted_inverse_ballistic_coefficient_m2_kg=fitted,
        n_observations=len(objects),
        labels=tuple(item.object_id for item in objects),
        predicted_decay_days_by_label=predictions,
        residual_days_by_label=residuals,
        sum_of_squared_residuals_days2=sse,
        rmse_days=math.sqrt(sse / len(objects)),
        prediction_spread_days=spread,
        objective="sum of squared residuals in decay days, unweighted",
        method="scipy minimize_scalar, bounded Brent, over ln(B_inv)",
        parameter_bounds_m2_kg=(b_lo, b_hi),
        initial_probe_m2_kg=math.exp(lo + _GOLDEN_SECTION_FRACTION * (hi - lo)),
        convergence_tolerance_log_b=xatol,
        iterations=int(result.nit),
        converged=bool(result.success),
        interior=interior,
        note=(
            f"one shared parameter across {len(objects)} objects with "
            f"DIFFERENT initial states; modelled decay spans {spread:.4f} d "
            "across the objects at the fitted value"
            + ("" if interior else ", MINIMISER PINNED TO A BOUND — not a fit")
        ),
    )


@dataclass(frozen=True, slots=True)
class PerObjectLeaveOneOutRecord:
    """One fold: fitted on the other N-1, scored on the object withheld.

    Named distinctly from validation.calibration_audit.LeaveOneOutRecord, which
    is the SHARED-insertion-state fold and carries three fewer fields. The two
    calibrations are the substance of this work -- one is saturated and has
    exactly zero skill by construction, the other measures real and negative
    skill -- and two identically named records for them is precisely the
    confusion that would let a reader take a number from one as if it came from
    the other.
    """

    label: str
    object_class: str
    training_fitted_inverse_ballistic_coefficient_m2_kg: float
    predicted_decay_days: float
    observed_decay_days: float
    residual_days: float
    relative_residual: float
    baseline_predicted_decay_days: float
    baseline_residual_days: float


@dataclass(frozen=True, slots=True)
class PerObjectLeaveOneOut:
    """Leave-one-out over objects that now carry per-object information.

    The number this exists to produce is ``arithmetic_identity_broken``. If the
    model's prediction is a constant across objects, the leave-one-out residual
    is EXACTLY N/(N-1) times the in-sample residual regardless of the physics,
    because withholding one observation moves the fitted constant to the mean of
    the other N-1 and nothing else. The previous calibration hit that identity
    to five figures. With genuinely different initial states the identity has no
    reason to hold, and the ratio becomes a measurement instead of an artefact.

    ``skill_score`` is 1 - MSE(model) / MSE(constant-mean baseline) under the
    SAME folds. Zero means the physics added nothing beyond the training mean;
    negative means it did worse than the mean.
    """

    records: tuple[PerObjectLeaveOneOutRecord, ...]
    full_sample_fit: SharedObjectFit
    in_sample_rmse_days: float
    out_of_sample_rmse_days: float
    out_of_sample_to_in_sample_ratio: float
    arithmetic_identity_ratio: float
    arithmetic_identity_relative_deviation: float
    arithmetic_identity_broken: bool
    baseline_rmse_days: float
    skill_score: float
    fitted_spread_m2_kg: tuple[float, float]
    prediction_spread_days: float
    verdict: str


def leave_one_out(
    objects: Sequence[ObjectDecayCurve],
    *,
    xatol: float = DEFAULT_LOG_XATOL,
    identity_tolerance: float = IDENTITY_RELATIVE_TOLERANCE,
) -> PerObjectLeaveOneOut:
    """Withhold each object in turn, fit on the rest, predict the one withheld.

    The prediction for the withheld object uses THAT OBJECT'S OWN curve at the
    parameter fitted from the others, which is what makes the exercise a test of
    transferable physics rather than a restatement of the sample mean.
    """
    if len(objects) < 2:
        raise ValueError(
            f"leave-one-out needs at least two objects, got {len(objects)}; "
            "with one object the training set is empty"
        )
    seen: set[str] = set()
    for item in objects:
        if item.object_id in seen:
            raise ValueError(
                f"duplicate object label {item.object_id!r}; labels must be unique"
            )
        seen.add(item.object_id)

    full = fit_shared(objects, xatol=xatol)
    in_sample = math.sqrt(
        math.fsum(r * r for _, r in full.residual_days_by_label) / len(objects)
    )

    records: list[PerObjectLeaveOneOutRecord] = []
    for index, held_out in enumerate(objects):
        training = [item for i, item in enumerate(objects) if i != index]
        fit = fit_shared(training, xatol=xatol)
        predicted = predicted_decay_days(
            held_out.curve, fit.fitted_inverse_ballistic_coefficient_m2_kg
        )
        residual = predicted - held_out.observed_decay_days
        baseline = math.fsum(item.observed_decay_days for item in training) / len(training)
        records.append(
            PerObjectLeaveOneOutRecord(
                label=held_out.object_id,
                object_class=held_out.object_class,
                training_fitted_inverse_ballistic_coefficient_m2_kg=(
                    fit.fitted_inverse_ballistic_coefficient_m2_kg
                ),
                predicted_decay_days=predicted,
                observed_decay_days=held_out.observed_decay_days,
                residual_days=residual,
                relative_residual=residual / held_out.observed_decay_days,
                baseline_predicted_decay_days=baseline,
                baseline_residual_days=baseline - held_out.observed_decay_days,
            )
        )

    n = len(records)
    out_of_sample = math.sqrt(math.fsum(r.residual_days**2 for r in records) / n)
    baseline_rmse = math.sqrt(
        math.fsum(r.baseline_residual_days**2 for r in records) / n
    )
    ratio = out_of_sample / in_sample if in_sample > 0 else math.inf
    identity = n / (n - 1)
    deviation = abs(ratio - identity) / identity if math.isfinite(ratio) else math.inf
    broken = deviation > identity_tolerance
    skill = (
        1.0 - (out_of_sample**2) / (baseline_rmse**2) if baseline_rmse > 0 else math.nan
    )
    fitted_values = [r.training_fitted_inverse_ballistic_coefficient_m2_kg for r in records]

    if broken:
        verdict = (
            f"The N/(N-1) arithmetic identity is BROKEN: leave-one-out RMSE "
            f"{out_of_sample:.4f} d over in-sample {in_sample:.4f} d is a ratio of "
            f"{ratio:.4f} against the identity value {identity:.4f}, a deviation of "
            f"{deviation:.2%}. The model's prediction is no longer a constant "
            f"across objects — it spans {full.prediction_spread_days:.4f} d at the "
            "fitted parameter — so the ratio now measures predictive skill rather "
            "than restating the estimator's shape. Skill against a constant-mean "
            f"baseline is {skill:+.4f} (baseline RMSE {baseline_rmse:.4f} d)."
        )
    else:
        verdict = (
            f"The N/(N-1) arithmetic identity STILL HOLDS: the ratio is "
            f"{ratio:.4f} against {identity:.4f}, a deviation of {deviation:.2%}, "
            f"within the {identity_tolerance:.1e} tolerance. The model's "
            "prediction is effectively constant across objects "
            f"({full.prediction_spread_days:.4f} d of spread), so leave-one-out is "
            "measuring the spread of the observations and not the physics. Skill "
            f"against a constant-mean baseline is {skill:+.4f}."
        )

    return PerObjectLeaveOneOut(
        records=tuple(records),
        full_sample_fit=full,
        in_sample_rmse_days=in_sample,
        out_of_sample_rmse_days=out_of_sample,
        out_of_sample_to_in_sample_ratio=ratio,
        arithmetic_identity_ratio=identity,
        arithmetic_identity_relative_deviation=deviation,
        arithmetic_identity_broken=broken,
        baseline_rmse_days=baseline_rmse,
        skill_score=skill,
        fitted_spread_m2_kg=(min(fitted_values), max(fitted_values)),
        prediction_spread_days=full.prediction_spread_days,
        verdict=verdict,
    )


# --------------------------------------------------------------------------
# The independent decay observable
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ElementHistoryDecay:
    """Semi-major-axis decay rate fitted to the element history itself.

    This is a DIFFERENT observable from the catalogued decay date and it is
    independent of it in the way that matters: it is measured entirely from
    epochs and mean motions inside the tracked span, so it inherits none of the
    +/-0.5 d calendar-day quantisation. One day-resolution number per object
    becomes a trajectory sampled at every element set.

    What it does NOT do is escape the density/C_d*A/m degeneracy — da/dt is
    still proportional to the product — nor does it escape the mean-element
    ambiguity, which is why the fit quality is reported alongside the rate
    rather than the rate alone.
    """

    norad_id: int
    object_id: str
    n_elements: int
    span_days: float
    first_epoch_utc: str
    last_epoch_utc: str
    initial_semi_major_axis_m: float
    final_semi_major_axis_m: float
    da_dt_m_per_day: float
    da_dt_standard_error_m_per_day: float
    intercept_m: float
    r_squared: float
    residual_rms_m: float
    max_absolute_residual_m: float
    non_physical_rises: int
    linear_model_adequate: bool
    da_dt_is_physical: bool
    note: str


def decay_from_element_history(
    track: ObjectTrack, *, max_span_days: float | None = None
) -> ElementHistoryDecay:
    """Fit the observed semi-major-axis decay rate from the element history.

    Ordinary least squares of ``a(t) = a0 + (da/dt) * t`` in metres against days
    since the first element epoch, with the standard error from the usual
    residual-variance expression on N-2 degrees of freedom.

    Two ways this fit can fail to be a decay rate, both reported rather than
    hidden:

      * ``linear_model_adequate`` is False when the residual RMS exceeds the
        mean-element ambiguity. A straight line is the right model over a span
        short compared with the remaining lifetime and the wrong model over a
        span comparable with it, because drag accelerates as the orbit lowers.
      * ``da_dt_is_physical`` is False when the fitted slope is POSITIVE. A
        coasting object cannot gain revolution-averaged energy, so a positive
        slope is not a slow decay: it is evidence that the element sets in this
        span disagree with each other by more than the decay moved them, or
        that the object manoeuvred. Either way the number is not a decay rate.

    ``max_span_days`` truncates the history to element sets within that many
    days of the first epoch. Its purpose is the two objects that survived to
    2023 and 2024: their histories contain orbit RAISING, so a rate over the
    whole span mixes thrust with drag, and a rate over the storm window alone is
    the only quantity comparable with the objects that were lost.
    """
    if max_span_days is not None and max_span_days <= 0:
        raise ValueError(f"max_span_days must be positive, got {max_span_days}")

    t0 = track.first_epoch
    all_times = [(epoch - t0).total_seconds() / 86400.0 for epoch in track.epochs_utc]
    if max_span_days is None:
        kept = list(range(track.n_elements))
    else:
        kept = [i for i, t in enumerate(all_times) if t <= max_span_days]
    n = len(kept)
    if n < 3:
        raise InsufficientElementsError(
            f"object {track.object_id} (NORAD {track.norad_id}) has {n} element "
            "set(s) in the requested span; a decay RATE with a standard error "
            "needs at least three, so that at least one degree of freedom "
            "remains after fitting a line"
        )

    times = [all_times[i] for i in kept]
    values = [track.semi_major_axis_m[i] for i in kept]
    mean_t = math.fsum(times) / n
    mean_a = math.fsum(values) / n
    sxx = math.fsum((t - mean_t) ** 2 for t in times)
    if sxx <= 0:  # pragma: no cover - epochs are strictly increasing
        raise ValueError(f"object {track.object_id}: element epochs carry no time span")
    sxy = math.fsum((t - mean_t) * (a - mean_a) for t, a in zip(times, values, strict=True))
    slope = sxy / sxx
    intercept = mean_a - slope * mean_t

    residuals = [a - (intercept + slope * t) for t, a in zip(times, values, strict=True)]
    ss_res = math.fsum(r * r for r in residuals)
    ss_tot = math.fsum((a - mean_a) ** 2 for a in values)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else math.nan
    residual_rms = math.sqrt(ss_res / n)
    standard_error = math.sqrt(ss_res / (n - 2) / sxx) if n > 2 else math.nan

    # The line is adequate when its residuals stay inside the mean-element
    # ambiguity: below that the deviation from a straight line is not
    # distinguishable from the ambiguity in the elements themselves.
    adequate = residual_rms <= MEAN_ELEMENT_AMBIGUITY_M

    span = times[-1] - times[0]
    physical = slope < 0.0
    return ElementHistoryDecay(
        norad_id=track.norad_id,
        object_id=track.object_id,
        n_elements=n,
        span_days=span,
        first_epoch_utc=format_utc(track.epochs_utc[kept[0]]),
        last_epoch_utc=format_utc(track.epochs_utc[kept[-1]]),
        initial_semi_major_axis_m=values[0],
        final_semi_major_axis_m=values[-1],
        da_dt_m_per_day=slope,
        da_dt_standard_error_m_per_day=standard_error,
        intercept_m=intercept,
        r_squared=r_squared,
        residual_rms_m=residual_rms,
        max_absolute_residual_m=max(abs(r) for r in residuals),
        non_physical_rises=len(track.semi_major_axis_rises_m),
        linear_model_adequate=adequate,
        da_dt_is_physical=physical,
        note=(
            f"OLS over {n} element sets spanning {span:.3f} d. "
            + (
                "Residual RMS is within the mean-element ambiguity, so a straight "
                "line describes this span. "
                if adequate
                else "Residual RMS EXCEEDS the mean-element ambiguity, so the "
                "decay is visibly non-linear over this span and the rate is a "
                "span-average, not an instantaneous rate. "
            )
            + (
                ""
                if physical
                else "THE FITTED SLOPE IS POSITIVE, which a coasting object cannot "
                "produce: this span's element sets disagree with each other by "
                "more than the decay moved them, or the object manoeuvred. It is "
                "not a decay rate. "
            )
            + "Carries no calendar-day quantisation: it is measured from element "
            "epochs and mean motions only."
        ),
    )


# --------------------------------------------------------------------------
# Against the shared insertion state
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InsertionComparison:
    """How far one object's first tracked state is from the published orbit."""

    norad_id: int
    object_id: str
    first_epoch_utc: str
    perigee_altitude_m: float
    apogee_altitude_m: float
    inclination_deg: float
    semi_major_axis_m: float
    perigee_minus_published_m: float
    apogee_minus_published_m: float
    inclination_minus_published_deg: float
    leading_element_is_inconsistent: bool


@dataclass(frozen=True, slots=True)
class InsertionDispersion:
    """Whether the objects had already dispersed by the time tracking began.

    The question this answers is not decorative. The previous calibration gave
    every object the SAME initial state, and that is defensible only if the
    objects were still on that state when the clock the fit uses starts. If
    their first tracked states already differ from each other by far more than
    the mean-element ambiguity, then a shared initial state was describing an
    orbit none of them was on.
    """

    published_perigee_altitude_m: float
    published_apogee_altitude_m: float
    published_inclination_deg: float
    comparisons: tuple[InsertionComparison, ...]
    perigee_spread_m: float
    apogee_spread_m: float
    inclination_spread_deg: float
    mean_perigee_minus_published_m: float
    mean_apogee_minus_published_m: float
    mean_element_ambiguity_m: float
    already_dispersed: bool
    verdict: str


def compare_to_shared_insertion(
    tracks: Sequence[ObjectTrack],
    *,
    published_perigee_altitude_m: float = PUBLISHED_INSERTION_PERIGEE_M,
    published_apogee_altitude_m: float = PUBLISHED_INSERTION_APOGEE_M,
    published_inclination_deg: float = PUBLISHED_INSERTION_INCLINATION_DEG,
) -> InsertionDispersion:
    """Measure each object's first tracked state against the published insertion.

    ``already_dispersed`` is decided from the spread ACROSS objects, not from
    the offset from the published orbit. The offset alone would be ambiguous —
    every object decays, so every object is lower than its insertion state by
    the time it is tracked — whereas a spread between objects at their own first
    epochs cannot be explained by a common decay and cannot be explained by the
    mean-element ambiguity once it exceeds it.
    """
    if not tracks:
        raise ValueError("insertion comparison needs at least one track")

    comparisons = tuple(
        InsertionComparison(
            norad_id=track.norad_id,
            object_id=track.object_id,
            first_epoch_utc=format_utc(track.first_epoch),
            perigee_altitude_m=track.perigee_altitude_m[0],
            apogee_altitude_m=track.apogee_altitude_m[0],
            inclination_deg=track.inclination_deg[0],
            semi_major_axis_m=track.semi_major_axis_m[0],
            perigee_minus_published_m=(
                track.perigee_altitude_m[0] - published_perigee_altitude_m
            ),
            apogee_minus_published_m=(
                track.apogee_altitude_m[0] - published_apogee_altitude_m
            ),
            inclination_minus_published_deg=(
                track.inclination_deg[0] - published_inclination_deg
            ),
            leading_element_is_inconsistent=track.leading_element_is_inconsistent,
        )
        for track in sorted(tracks, key=lambda t: t.norad_id)
    )

    perigees = [c.perigee_altitude_m for c in comparisons]
    apogees = [c.apogee_altitude_m for c in comparisons]
    inclinations = [c.inclination_deg for c in comparisons]
    perigee_spread = max(perigees) - min(perigees)
    apogee_spread = max(apogees) - min(apogees)
    dispersed = (
        perigee_spread > MEAN_ELEMENT_AMBIGUITY_M
        or apogee_spread > MEAN_ELEMENT_AMBIGUITY_M
    )
    mean_perigee_offset = math.fsum(
        c.perigee_minus_published_m for c in comparisons
    ) / len(comparisons)
    mean_apogee_offset = math.fsum(
        c.apogee_minus_published_m for c in comparisons
    ) / len(comparisons)

    if dispersed:
        verdict = (
            f"The objects HAD already dispersed by the time tracking began. Their "
            f"first tracked perigees span {perigee_spread / 1000.0:.1f} km and "
            f"their first tracked apogees span {apogee_spread / 1000.0:.1f} km "
            f"across {len(comparisons)} objects, both far beyond the "
            f"{MEAN_ELEMENT_AMBIGUITY_M / 1000.0:.0f} km mean-element ambiguity, "
            "so the difference is real and not an artefact of comparing mean "
            "elements. On average they sat "
            f"{mean_perigee_offset / 1000.0:+.1f} km in perigee and "
            f"{mean_apogee_offset / 1000.0:+.1f} km in apogee relative to the "
            "published insertion orbit. A single shared insertion state was "
            "therefore describing an orbit that none of them was on."
        )
    else:
        verdict = (
            f"The objects had NOT measurably dispersed by the time tracking began: "
            f"first tracked perigees span {perigee_spread / 1000.0:.1f} km and "
            f"apogees {apogee_spread / 1000.0:.1f} km, within the "
            f"{MEAN_ELEMENT_AMBIGUITY_M / 1000.0:.0f} km mean-element ambiguity, "
            "so a shared initial state remains defensible on this evidence."
        )

    return InsertionDispersion(
        published_perigee_altitude_m=published_perigee_altitude_m,
        published_apogee_altitude_m=published_apogee_altitude_m,
        published_inclination_deg=published_inclination_deg,
        comparisons=comparisons,
        perigee_spread_m=perigee_spread,
        apogee_spread_m=apogee_spread,
        inclination_spread_deg=max(inclinations) - min(inclinations),
        mean_perigee_minus_published_m=mean_perigee_offset,
        mean_apogee_minus_published_m=mean_apogee_offset,
        mean_element_ambiguity_m=MEAN_ELEMENT_AMBIGUITY_M,
        already_dispersed=dispersed,
        verdict=verdict,
    )
