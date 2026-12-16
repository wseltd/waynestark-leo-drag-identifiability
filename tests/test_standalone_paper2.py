"""Standalone unit & verification tests for waynestark-leo-drag-identifiability (Paper II)."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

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


def test_bibliography_verification_receipt_and_staleness_guard(tmp_path: Path) -> None:
    """Verify Paper II's hash-bound bibliography receipt covers all 13/13 entries and
    that ANY post-verification bibliography edit immediately invalidates the standalone check.
    """
    spec = importlib.util.spec_from_file_location("verify_all_claims_p2_mod", REPO / "verify_all_claims.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Live repository passes with 13/13 entries (11 DOI/arXiv + 2 substantiated non-DOI)
    summary = mod.verify_bibliography_binding(REPO)
    assert summary["total_entries"] == 13
    assert summary["verified_entries"] == 13
    assert summary["verified_doi_arxiv_entries"] == 11
    assert summary["verified_non_doi_entries"] == 2
    assert summary["unresolved_entries"] == 0

    # 2. Mutating the bibliography after verification MUST fail even on a standalone copy
    (tmp_path / "paper").mkdir()
    (tmp_path / "evidence").mkdir()
    orig_tex = (REPO / "paper/main.tex").read_text(encoding="utf-8")
    orig_rec = (REPO / "evidence/BIBLIOGRAPHY_VERIFICATION.json").read_text(encoding="utf-8")
    (tmp_path / "evidence/BIBLIOGRAPHY_VERIFICATION.json").write_text(orig_rec, encoding="utf-8")

    for label, mutated in (
        ("wrong_author_name", orig_tex.replace("O.~Bronkalla", "O.~Wrongname")),
        (
            "copied_emmert2022",
            orig_tex.replace(
                "D.~E. Siskind, D.~P. Drob, J.~M. Picone, M.~H.\n  Stevens",
                "D.~P. Drob, J.~M. Picone, D.~E. Siskind, M.~G.\n  Mlynczak",
            ),
        ),
        ("hijacked_title", orig_tex.replace("On structural identifiability.", "Invented Study on Lunar Concrete.")),
    ):
        assert mutated != orig_tex, f"mutation {label} did not alter text"
        (tmp_path / "paper/main.tex").write_text(mutated, encoding="utf-8")
        with pytest.raises(AssertionError, match="STALE_BIBLIOGRAPHY_RECEIPT"):
            mod.verify_bibliography_binding(tmp_path)


def test_verify_all_claims_passes() -> None:
    cp = subprocess.run([sys.executable, str(REPO / "verify_all_claims.py")], cwd=str(REPO), capture_output=True, text=True, check=True)
    assert "OVERALL: PASS" in cp.stdout
