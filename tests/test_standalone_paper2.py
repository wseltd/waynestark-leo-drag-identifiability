"""Standalone unit & verification tests for waynestark-leo-drag-identifiability (Paper II)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from thermosphere_consequence.propagation.propagator import state_from_perigee_apogee

REPO = Path(__file__).resolve().parents[1]


def test_scaling_symmetry_and_press_identity() -> None:
    t_obs = [3.0, 3.0, 4.0, 5.0, 6.0, 9.0, 11.0, 13.0, 13.0, 13.0]
    n = len(t_obs)
    mu = sum(t_obs) / n
    rmse_in = math.sqrt(sum((t - mu) ** 2 for t in t_obs) / n)
    rmse_loo = math.sqrt(sum((t - (sum(t_obs) - t) / (n - 1)) ** 2 for t in t_obs) / n)
    assert math.isclose(rmse_loo / rmse_in, 10.0 / 9.0, rel_tol=1e-14)
    r0, v0 = state_from_perigee_apogee(210e3, 338e3, math.radians(53.22))
    assert math.hypot(*r0) > 6.5e6 and math.hypot(*v0) > 7.5e3


def test_full_population_cv_retains_2022_010q_and_five_disjoint_pairs() -> None:
    poc = json.loads((REPO / "evidence/per_object_calibration.json").read_text(encoding="utf-8"))
    pay_ids = {r["label"] for r in poc["by_class"]["payload"]["leave_one_out"]["records"]}
    assert "2022-010Q" in pay_ids and len(pay_ids) == 6
    assert len(poc["disjoint_payload_tolerance_intervals"]) == 5


def test_verify_all_claims_passes() -> None:
    cp = subprocess.run([sys.executable, str(REPO / "verify_all_claims.py")], cwd=str(REPO), capture_output=True, text=True, check=True)
    assert "OVERALL: PASS" in cp.stdout
