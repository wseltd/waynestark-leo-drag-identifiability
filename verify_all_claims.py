#!/usr/bin/env python3
"""Independent standalone verification runner for waynestark-leo-drag-identifiability (Paper II, v1.3.2)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from thermosphere_consequence.propagation.propagator import state_from_perigee_apogee  # noqa: E402


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_bibliography_binding(repo_root: Path) -> dict:
    """Verify paper/main.tex's printed bibliography against evidence/BIBLIOGRAPHY_VERIFICATION.json.

    Any post-verification edit to paper/main.tex or its \\begin{thebibliography} block
    immediately invalidates the receipt, and all 13/13 cited and printed entries must
    match their verified canonical/substantiated records (identity check only; semantic
    claim support remains separate).
    """
    tex_p = repo_root / "paper/main.tex"
    rec_p = repo_root / "evidence/BIBLIOGRAPHY_VERIFICATION.json"
    assert tex_p.is_file(), "Missing paper/main.tex"
    assert rec_p.is_file(), "Missing evidence/BIBLIOGRAPHY_VERIFICATION.json"
    tex_bytes = tex_p.read_bytes()
    tex_text = tex_bytes.decode("utf-8")
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec.get("schema") == "ai-science-bibliography-receipt/1", "Unexpected bibliography receipt schema"
    assert rec.get("status") == "PASS", f"Bibliography receipt status is {rec.get('status')!r}"

    fp = rec.get("input_fingerprints") or {}
    rec_files = fp.get("files") or {}
    live_tex_sha = hashlib.sha256(tex_bytes).hexdigest()
    assert rec_files.get("main.tex") == live_tex_sha, (
        "STALE_BIBLIOGRAPHY_RECEIPT: paper/main.tex changed after evidence/BIBLIOGRAPHY_VERIFICATION.json was generated"
    )
    bib_m = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", tex_text, re.DOTALL)
    assert bib_m is not None, "UNSUPPORTED_OR_UNPARSEABLE_BIBLIOGRAPHY: missing \\begin{thebibliography}"
    live_bib_sha = hashlib.sha256(bib_m.group(0).encode("utf-8")).hexdigest()
    assert fp.get("bibliography_block_sha256") == live_bib_sha, (
        "STALE_BIBLIOGRAPHY_RECEIPT: \\begin{thebibliography} block changed after receipt generation"
    )

    bib_block = bib_m.group(0)
    parsed_keys = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bib_block)
    assert parsed_keys, "UNSUPPORTED_OR_UNPARSEABLE_BIBLIOGRAPHY: zero \\bibitem entries parsed"
    body_no_bib = tex_text[:bib_m.start()] + tex_text[bib_m.end():]
    cite_re = re.compile(
        r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|citeyearpar)\*?"
        r"\s*(?:\[[^\]]*\]\s*){0,2}\{([^{}]+)\}",
        re.IGNORECASE,
    )
    cited_keys = {k.strip() for m in cite_re.finditer(body_no_bib) for k in m.group(1).split(",") if k.strip()}
    missing_cites = sorted(cited_keys - set(parsed_keys))
    uncited_entries = sorted(set(parsed_keys) - cited_keys)
    assert not missing_cites, f"UNDEFINED_CITATION_KEY: {missing_cites}"
    assert not uncited_entries, f"UNCITED_BIBLIOGRAPHY_ENTRY: {uncited_entries}"

    entries = rec.get("entries") or []
    rec_keys = [e.get("key") for e in entries]
    assert set(rec_keys) == set(parsed_keys) and len(entries) == len(parsed_keys), (
        f"Bibliography key set mismatch: parsed={len(parsed_keys)} vs receipt={len(entries)}"
    )
    summary = rec.get("summary") or {}
    assert summary.get("total_entries") == len(parsed_keys) == 13
    assert summary.get("verified_entries") == 13
    assert summary.get("verified_doi_arxiv_entries") == 11
    assert summary.get("verified_non_doi_entries") == 2
    assert summary.get("unresolved_entries") == 0
    assert summary.get("failed_entries") == 0
    assert not rec.get("findings"), f"Bibliography receipt contains error findings: {rec.get('findings')}"
    for ent in entries:
        assert ent.get("status") in ("VERIFIED", "VERIFIED_NON_DOI_RECORD"), (
            f"Entry {ent.get('key')!r} has non-verified status {ent.get('status')!r}"
        )
        assert ent.get("canonical_provider") and ent.get("source_url") and ent.get("retrieved_utc"), (
            f"Entry {ent.get('key')!r} missing required provider provenance"
        )
    return summary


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
    # Independently recompute all 10 pairwise overlap relationships among the 5 converged payload intervals.
    # Distinguish unresolved grid-exceeding upper endpoints (envelope_high_m2_kg is None -> beyond grid_max=0.5)
    # from +infinity: verify object C is upper-truncated at grid_max and all 4 resolved highs lie strictly below grid_max,
    # making all 10 pair classifications invariant to any upper endpoint >= grid_max.
    grid_max = float(poc["grid"]["maximum_m2_kg"])
    assert abs(grid_max - 0.5) < 1e-9
    fitted_pay = [
        o for o in poc["per_object_fits"]
        if o.get("object_class") == "PAYLOAD" and o.get("fitted_inverse_ballistic_coefficient_m2_kg") is not None
    ]
    assert len(fitted_pay) == 5
    unresolved_high_objs = [o for o in fitted_pay if o["envelope_high_m2_kg"] is None]
    assert [o["object_id"] for o in unresolved_high_objs] == ["2022-010C"]
    obj_c = unresolved_high_objs[0]
    assert float(obj_c["observed_decay_days"]) - 0.5 < float(obj_c["curve_decay_range_days"][0]), (
        "2022-010C lower date-tolerance target must lie below shortest sampled grid decay time"
    )
    resolved_highs = [float(o["envelope_high_m2_kg"]) for o in fitted_pay if o["envelope_high_m2_kg"] is not None]
    assert all(h < grid_max for h in resolved_highs)

    non_ov_pairs: list[tuple[str, str]] = []
    ov_pairs: list[tuple[str, str]] = []
    for i in range(len(fitted_pay)):
        for j in range(i + 1, len(fitted_pay)):
            li, lj = str(fitted_pay[i]["object_id"]), str(fitted_pay[j]["object_id"])
            alo = float(fitted_pay[i]["envelope_low_m2_kg"])
            ahi = grid_max if fitted_pay[i]["envelope_high_m2_kg"] is None else float(fitted_pay[i]["envelope_high_m2_kg"])
            blo = float(fitted_pay[j]["envelope_low_m2_kg"])
            bhi = grid_max if fitted_pay[j]["envelope_high_m2_kg"] is None else float(fitted_pay[j]["envelope_high_m2_kg"])
            if ahi < blo or bhi < alo:
                non_ov_pairs.append((li, lj))
            else:
                ov_pairs.append((li, lj))
    assert len(non_ov_pairs) == 5 and len(ov_pairs) == 5, (
        f"Expected 5 non-overlapping and 5 overlapping pairs within [0.004, {grid_max}], "
        f"got {len(non_ov_pairs)}/{len(ov_pairs)}"
    )
    # Guard prose against misreporting unresolved upper endpoint as infinity
    main_tex_str = (REPO / "paper/main.tex").read_text(encoding="utf-8")
    assert "[0.1314, \\infty)" not in main_tex_str and "[0.1314,\\infty)" not in main_tex_str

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

    # 5. Reconcile Table 2 (tab:phase-j2), Table 4 (tab:per-object), and Supplementary Table S1 (tab:supp-cv)
    ctrl = p2["drag_free_j2_control_summaries"]
    osc = [r["fitted_gamma_m2_kg_target_8d"] for r in p2["osculating_nu_uncached"]]
    emat = [r["fitted_gamma_m2_kg_target_8d"] for r in p2["j2_energy_matched_nu"]]
    same = [r["fitted_gamma_m2_kg_target_8d"] for r in p2["same_orbit_j2_phase"]]
    om_fix = [r["fitted_gamma_fixed_keplerian_m2_kg"] for r in p2["omega_perigee_rotation"]]
    om_mat = [r["fitted_gamma_j2_energy_matched_m2_kg"] for r in p2["omega_perigee_rotation"]]
    expected_t2_rows = [
        f"osculating $\\nu$ (fixed $a_0,e_0$) & ${osc[0]:.6f}$ & ${osc[1]:.6f}$ & ${osc[2]:.6f}$ & ${osc[3]:.6f}$ & ${p2['osculating_nu_uncached_midpoint_spread_pct']:.2f}\\,\\%$ & ${ctrl['osc_nu']['mean_perigee_alt_spread_km']:.2f}$ \\\\",
        f"$E$-matched $\\nu$ (varies $a$ only) & ${emat[0]:.6f}$ & ${emat[1]:.6f}$ & ${emat[2]:.6f}$ & ${emat[3]:.6f}$ & ${p2['j2_energy_matched_nu_midpoint_spread_pct']:.2f}\\,\\%$ & ${ctrl['matched_nu']['mean_perigee_alt_spread_km']:.2f}$ \\\\",
        f"same-orbit $J_2$-transported $u$ & ${same[0]:.6f}$ & ${same[1]:.6f}$ & ${same[2]:.6f}$ & ${same[3]:.6f}$ & ${p2['same_orbit_j2_phase_midpoint_spread_pct']:.2f}\\,\\%$ & ${ctrl['same_orbit_j2_phase']['mean_perigee_alt_spread_km']:.2f}$ \\\\",
        f"perigee rotation $\\omega$ (fixed $a_0,e_0$) & ${om_fix[0]:.6f}$ & ${om_fix[1]:.6f}$ & ${om_fix[2]:.6f}$ & ${om_fix[3]:.6f}$ & ${p2['omega_fixed_keplerian_midpoint_spread_pct']:.2f}\\,\\%$ & --- \\\\",
        f"$E$-matched $\\omega$ (varies $a$ only) & ${om_mat[0]:.6f}$ & ${om_mat[1]:.6f}$ & ${om_mat[2]:.6f}$ & ${om_mat[3]:.6f}$ & ${p2['omega_j2_matched_midpoint_spread_pct']:.2f}\\,\\%$ & ${ctrl['matched_omega']['mean_perigee_alt_spread_km']:.2f}$ \\\\",
    ]
    for row_s in expected_t2_rows:
        assert row_s in main_tex_str, f"Table 2 mismatch: missing {row_s}"

    for r in p2["per_object_10_table"]:
        cls_short = "PAY" if r["object_class"] == "PAYLOAD" else "DEB"
        ep_sec = str(r["first_element_epoch_utc"]).split(".")[0] + "Z"
        fit_s = "not fitted" if r["fitted_gamma_m2_kg"] is None else f"${float(r['fitted_gamma_m2_kg']):.6f}$"
        expected_t4 = (
            f"{r['object_id']} & {int(r['norad_id'])} & {cls_short} & {int(r['n_elements'])} & "
            f"{ep_sec} & ${float(r['initial_perigee_km']):.1f}\\times{float(r['initial_apogee_km']):.1f}$ & "
            f"${float(r['observed_decay_days']):.3f}$ & {fit_s} \\\\"
        )
        assert expected_t4 in main_tex_str, f"Table 4 mismatch for {r['object_id']}: missing {expected_t4}"

    supp_tex_str = (REPO / "paper/supplement.tex").read_text(encoding="utf-8")
    cv_rows = [
        ("all 10 objects (primary)", poc["by_class"]["combined"]),
        ("all 6 payloads (primary)", poc["by_class"]["payload"]),
        ("4 Falcon~9 debris (primary)", poc["by_class"]["debris"]),
        ("9 objects excl.\\ 2022-010Q", poc["by_class_fitted_subset_sensitivity"]["combined"]),
        ("5 payloads excl.\\ 2022-010Q", poc["by_class_fitted_subset_sensitivity"]["payload"]),
    ]
    for label, blk in cv_rows:
        sf = blk["shared_fit"]
        loo = blk["leave_one_out"]
        sk = float(loo["skill_score"])
        sk_s = f"${sk:+.4f}$"
        expected_s1 = (
            f"{label} & ${float(sf['fitted_inverse_ballistic_coefficient_m2_kg']):.6f}$ & "
            f"${float(loo['in_sample_rmse_days']):.4f}$ & ${float(loo['out_of_sample_rmse_days']):.4f}$ & "
            f"${float(loo['out_of_sample_to_in_sample_ratio']):.4f}$ & ${float(loo['arithmetic_identity_ratio']):.4f}$ & "
            f"{sk_s} \\\\"
        )
        assert expected_s1 in supp_tex_str, f"Table S1 mismatch for {label}: missing {expected_s1}"

    # 6. Shared kernel provenance integrity (all 97 byte-identical modules)
    kprov = json.loads((REPO / "KERNEL_PROVENANCE.json").read_text(encoding="utf-8"))
    for rel, exp_sha in kprov["module_sha256"].items():
        assert _sha256(REPO / rel) == exp_sha, f"Kernel provenance drift: {rel}"

    # 7. Hash-bound bibliography verification receipt (all 13/13 entries: 11 DOI/arXiv + 2 substantiated non-DOI)
    bib_summary = verify_bibliography_binding(REPO)

    print(
        f"[PASS] manifest={checked} files | kernels={len(kprov['module_sha256'])}/97 | PRESS=10/9 | "
        f"pay_skill={pay_skill:.8f} | comb_skill={comb_skill:.8f} | 5 disjoint pairs | "
        f"J2 44.29->15.85->0.232% | tables=T2(5/5),T4(10/10),S1(5/5) | "
        f"bibliography={bib_summary['verified_entries']}/{bib_summary['total_entries']} "
        f"({bib_summary['verified_doi_arxiv_entries']} DOI/arXiv + "
        f"{bib_summary['verified_non_doi_entries']} substantiated non-DOI, 0 unresolved)"
    )
    print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
