"""Held-out trajectory testing against tracked element histories.

Every calibration in this project so far has been scored against DECAY DATES:
one scalar per object, quantised to the calendar day, and — until the per-object
work — fitted with as many free parameters as there were observations. A model
can reproduce ten scalars and still be wrong about the trajectory that produced
them, because the decay date is an integral over the whole history and a great
many wrong histories integrate to the same day.

This module asks the harder question. Given an EARLY tracked state, does the
atmosphere-and-drag model predict LATER tracked states better than a simple
baseline does? The observations are the element sets themselves, not the decay
date, and the intervals used to fit and to score are disjoint.

FOUR THINGS THAT WOULD MAKE THIS TEST DISHONEST, AND WHAT IS DONE ABOUT THEM.

1. MEAN VERSUS OSCULATING ELEMENTS. An SGP4 element set carries Brouwer-Kozai
   MEAN elements; a Cowell integration carries osculating ones. Converting both
   to a Cartesian state and taking instantaneous classical elements does NOT
   make them comparable, and an earlier version of this module wrongly assumed
   it did. Measured on 2022-010A at negligible drag, the Cowell osculating
   semi-major axis swings about +/-30 km within a single revolution under J2,
   while the SGP4-derived state does not carry the same signature, because the
   two theories realise short-period motion differently. That 60 km
   peak-to-peak difference is larger than the 50 km of real decay across the
   whole calibration interval, so the residual was dominated by a definitional
   artefact and every fit ran to a search bound.

   Both sides are therefore REVOLUTION-AVERAGED by the same operator: the
   semi-major axis is averaged over one full orbital period centred on the
   comparison epoch, for the model and for SGP4 alike. Averaging over exactly
   one period annihilates the short-period terms of either theory and leaves
   the mean element, which is the quantity that actually decays. What survives
   is energy loss, which is what is being tested.

2. FITTING AND SCORING ON THE SAME DATA. The element sets are split
   chronologically into a calibration interval and a validation interval with
   no overlap. The drag parameter is fitted on the first and never sees the
   second. This is the property the decay-date calibration could not have: with
   one observation per object there was nothing to hold back.

3. TREATING TLE ERROR AS NEGLIGIBLE. It is not, and at this altitude during a
   storm it is not small compared with what is being tested. Rather than quote
   a literature figure, :func:`element_consistency_floor` measures it from the
   data: each element set is propagated by SGP4 to the epoch of the NEXT one
   and compared against that one's own state. That disagreement is the
   catalogue disagreeing with itself over a single cadence step, with no model
   involved. A model residual at or below that floor has not been resolved by
   these observations, and the report says so rather than claiming a win.

4. MANOEUVRES. A satellite that raises its orbit is not obeying a drag-only
   model, and fitting one to it recovers an area, not a physical parameter.
   Semi-major-axis rises are detected per object and reported; contaminated
   objects are scored but excluded from the headline, and never silently mixed
   in with clean ones.

WHAT A NEGATIVE RESULT MEANS HERE. The baseline is a straight line fitted to
the calibration interval and extrapolated. That is a deliberately weak
competitor and beating it is a low bar; failing to beat it is therefore a
strong statement, not a marginal one. Over a few days at nearly constant
density a straight line is close to right, so this test is most informative
where the density is CHANGING — which is the storm — and least informative in
the quiet tail.

Canonical tickets: P06_08_T022, P09_10_T012.
"""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..domain.constants import MU_EARTH, R_EARTH_EQUATORIAL
from ..propagation.propagator import (
    DragPropagator,
    OrbitState,
    PropagationResult,
    classical_elements,
)
from ..propagation.sgp4_validation import Sgp4PropagationError, propagate_tle
from ..scenarios.per_object_calibration import (
    ObjectTrack,
    spacecraft_for,
)

#: Below this many element sets a chronological split leaves too few points on
#: one side to fit a rate and too few on the other to score one. Four in each
#: half is already thin; fewer is not a test, and the object is reported as
#: unfittable rather than given a number nobody should read.
MINIMUM_ELEMENTS_FOR_A_SPLIT = 8

#: Fraction of the element sets used for calibration. A half-and-half split
#: keeps the validation interval long enough to accumulate a real difference:
#: a short holdout at the end of a decaying orbit is where every model looks
#: alike, because the trajectory is dominated by the state it inherited.
CALIBRATION_FRACTION = 0.5

#: Search bounds for the fitted drag parameter, m^2/kg. Wide enough to contain
#: both the payload and debris populations found by the per-object calibration
#: (0.0150 to 0.2110) with room either side, so a fit that runs to a bound is
#: reporting a real failure to match rather than an artefact of the range.
FIT_LOW_M2_KG = 1.0e-3
FIT_HIGH_M2_KG = 1.0

#: Integration cadence for the held-out propagation. Finer than the element
#: cadence by a wide margin, so the comparison epochs are interpolation rather
#: than extrapolation between samples.
SAMPLE_INTERVAL_S = 120.0
MAX_STEP_S = 60.0

DensityFunction = Callable[[_dt.datetime, float, float, float], float]


class TrajectoryValidationError(RuntimeError):
    """Raised when a track cannot support a held-out trajectory test."""


@dataclass(frozen=True, slots=True)
class ObservedState:
    """One element set, as the state and the revolution-averaged elements it implies.

    ``semi_major_axis_m`` is averaged over ONE full orbital period centred on
    the epoch, so it is a mean element rather than an instantaneous one. The
    model side is averaged by the identical operator. ``position_m`` and
    ``velocity_m_s`` remain the instantaneous state at the epoch, because the
    RSW residual is a statement about where the object actually was.
    """

    index: int
    epoch_utc: _dt.datetime
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    semi_major_axis_m: float
    eccentricity: float
    perigee_altitude_m: float
    apogee_altitude_m: float
    osculating_semi_major_axis_m: float


@dataclass(frozen=True, slots=True)
class ResidualRecord:
    """Model minus observation at one held-out epoch."""

    index: int
    epoch_utc: _dt.datetime
    hours_from_initial_state: float
    semi_major_axis_residual_m: float
    perigee_residual_m: float
    apogee_residual_m: float
    eccentricity_residual: float
    radial_residual_m: float
    along_track_residual_m: float
    cross_track_residual_m: float
    position_residual_m: float
    baseline_semi_major_axis_residual_m: float


@dataclass(frozen=True, slots=True)
class TrackValidation:
    """The held-out result for one object."""

    norad_id: int
    object_id: str
    object_class: str
    n_elements: int
    median_cadence_hours: float
    n_calibration: int
    n_validation: int
    calibration_span_hours: float
    validation_span_hours: float
    fitted_inverse_ballistic_coefficient_m2_kg: float | None
    fit_at_bound: bool
    manoeuvre_suspected: bool
    semi_major_axis_rises: int
    residuals: tuple[ResidualRecord, ...]
    model_rmse_semi_major_axis_m: float | None
    baseline_rmse_semi_major_axis_m: float | None
    skill_vs_baseline: float | None
    observation_floor_m: float | None
    resolved_against_floor: bool
    note: str


#: Samples per revolution used when averaging out short-period terms. One
#: sample every ~2 minutes over an ~88 minute orbit. The average only has to
#: kill a smooth once-per-revolution signal, so this is comfortably enough.
_SAMPLES_PER_REVOLUTION = 45


def orbital_period_s(semi_major_axis_m: float) -> float:
    """Keplerian period, used only to set the averaging window."""
    return 2.0 * math.pi * math.sqrt(semi_major_axis_m**3 / MU_EARTH.value)


def observed_states(track: ObjectTrack) -> tuple[ObservedState, ...]:
    """Each element set as the state, and the MEAN elements, SGP4 implies.

    The instantaneous state comes from propagating the element set to its own
    epoch. The mean semi-major axis comes from propagating it across one full
    period centred on that epoch and averaging the osculating value — the same
    operator that is applied to the model, so the two are comparable.
    """
    states: list[ObservedState] = []
    for index, epoch in enumerate(track.epochs_utc):
        lines = track.tle_lines[index] if track.tle_lines else None
        if lines is None:
            continue
        try:
            ((_, position_tuple, velocity_tuple),) = propagate_tle(
                lines[0], lines[1], [epoch]
            )
        except (Sgp4PropagationError, ValueError):
            # A decayed or diverged element set yields no usable state. It is
            # dropped rather than substituted: SGP4 returns a position beside
            # its error code and that position is not a prediction.
            continue
        position = np.asarray(position_tuple, dtype=np.float64)
        velocity = np.asarray(velocity_tuple, dtype=np.float64)
        try:
            a_osc, e_osc, _ = classical_elements(position, velocity)
        except ValueError:
            continue

        period = orbital_period_s(a_osc)
        offsets = np.linspace(-0.5, 0.5, _SAMPLES_PER_REVOLUTION) * period
        window = [epoch + _dt.timedelta(seconds=float(o)) for o in offsets]
        try:
            sampled = propagate_tle(lines[0], lines[1], window)
        except (Sgp4PropagationError, ValueError):
            continue
        axes: list[float] = []
        eccentricities: list[float] = []
        for _, p_tuple, v_tuple in sampled:
            try:
                a_s, e_s, _ = classical_elements(
                    np.asarray(p_tuple, dtype=np.float64),
                    np.asarray(v_tuple, dtype=np.float64),
                )
            except ValueError:
                continue
            axes.append(a_s)
            eccentricities.append(e_s)
        if not axes:
            continue
        a_mean = float(np.mean(axes))
        e_mean = float(np.mean(eccentricities))

        radius_earth = earth_radius_m()
        states.append(
            ObservedState(
                index=index,
                epoch_utc=epoch,
                position_m=(float(position[0]), float(position[1]), float(position[2])),
                velocity_m_s=(
                    float(velocity[0]),
                    float(velocity[1]),
                    float(velocity[2]),
                ),
                semi_major_axis_m=a_mean,
                eccentricity=e_mean,
                perigee_altitude_m=a_mean * (1.0 - e_mean) - radius_earth,
                apogee_altitude_m=a_mean * (1.0 + e_mean) - radius_earth,
                osculating_semi_major_axis_m=a_osc,
            )
        )
    return tuple(states)


def earth_radius_m() -> float:
    """Equatorial radius, taken from the same registry the propagator uses.

    Equatorial rather than mean, to match how perigee and apogee ALTITUDES are
    formed everywhere else in this package. Mixing the two would put a 21 km
    step into a residual measured in hundreds of metres.
    """
    return float(R_EARTH_EQUATORIAL.value)


def element_consistency_floor(track: ObjectTrack) -> float | None:
    """How far the catalogue disagrees with itself over one cadence step.

    Element set *i* is propagated by SGP4 to the epoch of element set *i+1* and
    compared with the state *i+1* itself declares. No atmosphere model and no
    numerical integrator is involved, so the difference is a property of the
    observations: element-set noise, the operator's own fit, and whatever real
    dynamics SGP4's drag term fails to carry between the two epochs.

    Returned as the MEDIAN position difference in metres. It is the floor
    against which a model residual has to be read: a model that agrees with the
    observations more closely than the observations agree with each other has
    not been shown to be better, only to be inside the noise.
    """
    if not track.tle_lines:
        return None
    differences: list[float] = []
    for i in range(track.n_elements - 1):
        first = track.tle_lines[i]
        second = track.tle_lines[i + 1]
        if first is None or second is None:
            continue
        target = track.epochs_utc[i + 1]
        try:
            ((_, carried_position, _carried_velocity),) = propagate_tle(
                first[0], first[1], [target]
            )
            ((_, declared_position, _declared_velocity),) = propagate_tle(
                second[0], second[1], [target]
            )
        except (Sgp4PropagationError, ValueError):
            continue
        difference = np.asarray(carried_position, dtype=np.float64) - np.asarray(
            declared_position, dtype=np.float64
        )
        differences.append(float(np.linalg.norm(difference)))
    if not differences:
        return None
    return float(np.median(differences))


def split_indices(n_states: int) -> tuple[int, int]:
    """Chronological calibration/validation boundary, as ``(n_cal, n_val)``."""
    if n_states < MINIMUM_ELEMENTS_FOR_A_SPLIT:
        raise TrajectoryValidationError(
            f"{n_states} usable element set(s); at least "
            f"{MINIMUM_ELEMENTS_FOR_A_SPLIT} are needed to fit on one interval and "
            "score on a disjoint one. Reported as unfittable rather than fitted on "
            "a split too thin to mean anything"
        )
    n_cal = max(3, int(round(n_states * CALIBRATION_FRACTION)))
    n_val = n_states - n_cal
    if n_val < 3:
        raise TrajectoryValidationError(
            f"a {CALIBRATION_FRACTION:.0%} split of {n_states} element sets leaves "
            f"{n_val} for validation; at least 3 are needed to distinguish a trend "
            "from a single disagreement"
        )
    return n_cal, n_val


def rsw_residual(
    position_pred_m: np.ndarray,
    position_obs_m: np.ndarray,
    velocity_obs_m_s: np.ndarray,
) -> tuple[float, float, float]:
    """Predicted-minus-observed offset in the observed orbit's RSW frame.

    Radial, along-track and cross-track. The along-track component is the one
    that matters for a decaying orbit: energy loss shows up first as a phase
    error, and quoting only a total position difference hides which direction
    the model is wrong in.
    """
    r_hat = position_obs_m / np.linalg.norm(position_obs_m)
    h_vec = np.cross(position_obs_m, velocity_obs_m_s)
    w_hat = h_vec / np.linalg.norm(h_vec)
    s_hat = np.cross(w_hat, r_hat)
    delta = position_pred_m - position_obs_m
    return (
        float(np.dot(delta, r_hat)),
        float(np.dot(delta, s_hat)),
        float(np.dot(delta, w_hat)),
    )


def propagate_for_targets(
    initial: ObservedState,
    inverse_ballistic_coefficient_m2_kg: float,
    density: DensityFunction,
    targets: Sequence[_dt.datetime],
    *,
    label: str,
) -> PropagationResult | None:
    """Propagate past the last target by half a period, or None if it reenters.

    The extra half period exists so the revolution-averaging window around the
    LAST comparison epoch is fully covered. Without it that epoch would be
    averaged over a truncated window and would carry the short-period bias the
    averaging exists to remove — quietly, and only at the end of the interval,
    which is exactly where the held-out score is most sensitive.

    Returning None when the object reenters inside the window is deliberate: a
    trajectory that ended is not a prediction to be scored against a clamped
    final sample.
    """
    if not targets:
        return None
    last = max(targets)
    if last <= initial.epoch_utc:
        raise TrajectoryValidationError("every target epoch precedes the initial state")

    margin_s = orbital_period_s(initial.semi_major_axis_m)
    horizon_days = (
        (last - initial.epoch_utc).total_seconds() + margin_s
    ) / 86400.0

    propagator = DragPropagator(
        density,
        spacecraft_for(inverse_ballistic_coefficient_m2_kg, label=label),
        include_j2=True,
    )
    result = propagator.propagate(
        OrbitState(initial.epoch_utc, initial.position_m, initial.velocity_m_s),
        horizon_days,
        sample_interval_s=SAMPLE_INTERVAL_S,
        max_step_s=MAX_STEP_S,
    )
    if not result.times_utc or result.times_utc[-1] < last:
        return None
    return result


def _interpolate_state(
    result: PropagationResult, times: list[_dt.datetime], target: _dt.datetime
) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation between the two samples bracketing ``target``.

    The sample interval is two minutes against an element cadence of hours, so
    the interpolation spans a small fraction of a revolution and the curvature
    it discards is far below the residuals being measured.
    """
    positions = result.positions_m
    velocities = result.velocities_m_s
    index = int(np.searchsorted([t.timestamp() for t in times], target.timestamp()))
    index = max(1, min(index, len(times) - 1))
    t0, t1 = times[index - 1], times[index]
    span = (t1 - t0).total_seconds()
    weight = 0.0 if span == 0 else (target - t0).total_seconds() / span
    p0 = np.asarray(positions[index - 1], dtype=np.float64)
    p1 = np.asarray(positions[index], dtype=np.float64)
    v0 = np.asarray(velocities[index - 1], dtype=np.float64)
    v1 = np.asarray(velocities[index], dtype=np.float64)
    return p0 + weight * (p1 - p0), v0 + weight * (v1 - v0)


def model_state_at(
    result: PropagationResult, epoch: _dt.datetime
) -> tuple[np.ndarray, np.ndarray] | None:
    """Instantaneous model state at ``epoch``, for the RSW residual.

    Unlike the semi-major axis, the position residual is a statement about
    where the object actually was at an instant, so it is NOT averaged. The
    sample interval is two minutes against an element cadence of hours, so the
    linear interpolation below spans a small fraction of a revolution.
    """
    times = result.times_utc
    if len(times) < 2 or epoch < times[0] or epoch > times[-1]:
        return None
    return _interpolate_state(result, list(times), epoch)


def model_mean_elements(
    result: PropagationResult, epoch: _dt.datetime
) -> tuple[float, float] | None:
    """Revolution-averaged ``(a, e)`` from a propagation, centred on ``epoch``.

    The same operator applied to the observed side in :func:`observed_states`.
    Averaging over one full period removes the J2 short-period terms, which on
    this orbit reach +/-30 km in osculating semi-major axis and would otherwise
    dominate a residual measuring a 50 km decay.

    Returns None when the window is not fully covered by the propagation, so a
    half-window average — which would carry exactly the short-period bias the
    averaging exists to remove — is never silently returned.
    """
    times = result.times_utc
    if len(times) < 3:
        return None
    positions = result.positions_m
    velocities = result.velocities_m_s

    index = int(
        np.searchsorted([t.timestamp() for t in times], epoch.timestamp())
    )
    index = max(0, min(index, len(times) - 1))
    try:
        a_here, _, _ = classical_elements(
            np.asarray(positions[index], dtype=np.float64),
            np.asarray(velocities[index], dtype=np.float64),
        )
    except ValueError:
        return None
    half = 0.5 * orbital_period_s(a_here)
    start = epoch - _dt.timedelta(seconds=half)
    end = epoch + _dt.timedelta(seconds=half)
    if start < times[0] or end > times[-1]:
        return None

    axes: list[float] = []
    eccentricities: list[float] = []
    for when, position, velocity in zip(times, positions, velocities, strict=True):
        if when < start or when > end:
            continue
        try:
            a_s, e_s, _ = classical_elements(
                np.asarray(position, dtype=np.float64),
                np.asarray(velocity, dtype=np.float64),
            )
        except ValueError:
            continue
        axes.append(a_s)
        eccentricities.append(e_s)
    if len(axes) < 3:
        return None
    return float(np.mean(axes)), float(np.mean(eccentricities))


def fit_on_calibration(
    initial: ObservedState,
    calibration: Sequence[ObservedState],
    density: DensityFunction,
    *,
    label: str,
    iterations: int = 40,
) -> tuple[float, bool]:
    """Drag parameter minimising semi-major-axis error on the FIT interval only.

    Golden-section search over log(C_d*A/m), because the decay response is
    close to a power law in the parameter and a linear search wastes its
    resolution at the wrong end. Returns the parameter and whether it ran to a
    bound — a fit at a bound has not converged on a preferred value and its
    number must not be read as an estimate.
    """
    targets = [state.epoch_utc for state in calibration if state.index != initial.index]
    if not targets:
        raise TrajectoryValidationError("calibration interval holds no epoch to fit on")
    observed = {
        state.epoch_utc: state.semi_major_axis_m
        for state in calibration
        if state.index != initial.index
    }

    def cost(log_b: float) -> float:
        b = math.exp(log_b)
        result = propagate_for_targets(initial, b, density, targets, label=label)
        if result is None:
            # Reentered before the calibration interval ended: infinitely bad,
            # which pushes the search away rather than crashing it.
            return float("inf")
        total = 0.0
        for epoch in targets:
            mean = model_mean_elements(result, epoch)
            if mean is None:
                return float("inf")
            total += (mean[0] - observed[epoch]) ** 2
        return total

    lo, hi = math.log(FIT_LOW_M2_KG), math.log(FIT_HIGH_M2_KG)
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - invphi * (hi - lo), lo + invphi * (hi - lo)
    fc, fd = cost(c), cost(d)

    # Golden-section compares two costs and discards a bracket. When BOTH are
    # infinite the comparison is meaningless, and the loop below would take the
    # same branch every time and walk quietly to a search bound — returning a
    # number that looks like a fit and is actually the edge of the box. That is
    # how an earlier run reported 0.999967 m^2/kg for three objects. If nothing
    # in the interval is feasible, say so instead.
    feasible_seen = math.isfinite(fc) or math.isfinite(fd)

    for _ in range(iterations):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - invphi * (hi - lo)
            fc = cost(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + invphi * (hi - lo)
            fd = cost(d)
        feasible_seen = feasible_seen or math.isfinite(fc) or math.isfinite(fd)
        if hi - lo < 1.0e-4:
            break

    if not feasible_seen:
        raise TrajectoryValidationError(
            "no drag parameter in "
            f"[{FIT_LOW_M2_KG:g}, {FIT_HIGH_M2_KG:g}] m^2/kg kept this object in "
            "orbit to the end of its own calibration interval. The object was "
            "still being tracked over that interval, so the model reenters it "
            "while the catalogue was still seeing it. That is a failure of the "
            "model against this object, not a fit at a bound"
        )

    best = math.exp(0.5 * (lo + hi))
    at_bound = best <= FIT_LOW_M2_KG * 1.01 or best >= FIT_HIGH_M2_KG * 0.99
    if at_bound:
        raise TrajectoryValidationError(
            f"the fit ran to a search bound ({best:.6f} m^2/kg). A parameter at "
            "the edge of the interval has not converged on a preferred value and "
            "must not be reported as an estimate"
        )
    return best, at_bound


def linear_baseline(
    calibration: Sequence[ObservedState],
) -> Callable[[_dt.datetime], float]:
    """Least-squares straight line through the calibration semi-major axes.

    The competitor the physics has to beat. It knows nothing about the
    atmosphere, the storm, or the spacecraft; it knows only that the orbit was
    coming down at some rate over the interval it was shown.
    """
    t0 = calibration[0].epoch_utc
    xs = np.array(
        [(s.epoch_utc - t0).total_seconds() for s in calibration], dtype=float
    )
    ys = np.array([s.semi_major_axis_m for s in calibration], dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)

    def predict(when: _dt.datetime) -> float:
        return float(intercept + slope * (when - t0).total_seconds())

    return predict
