#!/usr/bin/env python3
"""Independent standalone verification runner for waynestark-leo-drag-identifiability (Paper II, v1.0.0)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from thermosphere_consequence.propagation.propagator import state_from_perigee_apogee  # noqa: E402


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    # 1. Manifest SHA-256 integrity
    checked = 0
    for line in (REPO / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, rel = line.split(None, 1)
        fp = REPO / rel.strip()
        assert fp.is_file() and _sha256(fp) == exp.lower(), f"Manifest mismatch: {rel}"
        checked += 1

    # 2. Proposition 2 (PRESS N/(N-1) exact algebra on 10-object legacy vector)
    t_obs = [3.0, 3.0, 4.0, 5.0, 6.0, 9.0, 11.0, 13.0, 13.0, 13.0]
    n = len(t_obs)
    mean_t = sum(t_obs) / n
    rmse_in = math.sqrt(sum((t - mean_t) ** 2 for t in t_obs) / n)
    rmse_loo = math.sqrt(sum((t - (sum(t_obs) - t) / (n - 1)) ** 2 for t in t_obs) / n)
    assert math.isclose(rmse_loo / rmse_in, n / (n - 1), rel_tol=1e-14)

    # 3. Full-population CV retaining 2022-010Q (6 payloads / 10 combined) + 5 pairs of disjoint intervals
    poc = json.loads((REPO / "evidence/per_object_calibration.json").read_text(encoding="utf-8"))
    pay_cv = poc["by_class"]["payload"]["leave_one_out"]
    comb_cv = poc["by_class"]["combined"]["leave_one_out"]
    assert len(pay_cv["records"]) == 6 and len(comb_cv["records"]) == 10
    # Recompute exact LOO RMSE & skill directly from per-fold records
    def _recompute_skill(recs: list[dict]) -> float:
        obs = [float(r["observed_decay_days"]) for r in recs]
        pred = [float(r["predicted_decay_days"]) for r in recs]
        m = len(obs)
        sse_m = sum((p - o) ** 2 for o, p in zip(obs, pred))
        sse_b = sum(((sum(obs) - o) / (m - 1) - o) ** 2 for o in obs)
        return 1.0 - sse_m / sse_b
    pay_skill = _recompute_skill(pay_cv["records"])
    comb_skill = _recompute_skill(comb_cv["records"])
    assert abs(pay_skill - (-0.88334086)) < 1e-6, f"pay_skill={pay_skill}"
    assert abs(comb_skill - (-0.39123430)) < 1e-6, f"comb_skill={comb_skill}"

    pairs = poc["disjoint_payload_tolerance_intervals"]
    assert len(pairs) == 5, f"Expected 5 pairs of disjoint payload intervals, got {len(pairs)}"
    bc = next(p for p in pairs if p["lower_object"] == "2022-010B" and p["upper_object"] == "2022-010C")
    assert float(bc["gap_m2_kg"]) > 0.074

    # 4. Paper II J2 phase diagnostics + 652-case ensemble statistics
    diag = json.loads((REPO / "evidence/referee_revision_diagnostics.json").read_text(encoding="utf-8"))
    p2 = diag["paper2"]
    assert abs(float(p2["osculating_nu_uncached_midpoint_spread_pct"]) - 44.29) < 0.05
    assert abs(float(p2["j2_energy_matched_nu_midpoint_spread_pct"]) - 15.85) < 0.05
    assert abs(float(p2["same_orbit_j2_phase_midpoint_spread_pct"]) - 0.232) < 0.01
    for r in p2["same_orbit_j2_phase_fit_residuals"]:
        assert abs(float(r["abs_residual_s"])) <= 10.0

    # Live state_from_perigee_apogee smoke check
    r0, v0 = state_from_perigee_apogee(210e3, 338e3, math.radians(53.22), true_anomaly_rad=0.0)
    assert math.isfinite(float(r0[0])) and math.isfinite(float(v0[1]))

    print(f"[PASS] manifest={checked} files | PRESS=10/9 | pay_skill={pay_skill:.8f} | comb_skill={comb_skill:.8f} | 5 disjoint pairs | J2 44.29->15.85->0.232%")
    print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
