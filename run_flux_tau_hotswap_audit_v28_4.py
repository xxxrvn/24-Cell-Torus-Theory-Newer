#!/usr/bin/env python3
"""
run_flux_tau_hotswap_audit_v28_4.py
===================================
Non-Destructive In-Memory Hot-Swap Verification Runner for Edition v28.4.7.

Injects the 8D-backreacted 10D string flux modulus:
  tau_0 = 2.37005381 + 0.00000317 = 2.37005698
directly into `so10_2T_core_v28_3` in memory (leaving all files on disk untouched),
executes all 12 original Edition v28.4.7 audit modules (165 assertions) plus Module 13
(12 assertions = 177 total), and compares PASS/FAIL counts and shifted assertions
against the empirical baseline (tau_0 = 2.37095324).

Usage:
  python3 /home/maxiie/Downloads/run_flux_tau_hotswap_audit_v28_4.py
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import io
import json
import pathlib
import re
import sys
import time
from typing import Any, Dict, List, Tuple

TAU_0_FLUX_8D: float = 2.37005381 + 0.00000317  # 2.37005698
TAU_0_EMPIRICAL: float = 2.37095324

MODULES_13: List[Tuple[str, int]] = [
    ("so10_2T_audit_v28_3", 24),
    ("so10_2T_baryon_proton_v28_3", 17),
    ("so10_2T_dark_energy_v28_4", 14),
    ("so10_2T_c23_freezeout_v28_4", 12),
    ("so10_2T_strong_cp_v28_4", 12),
    ("so10_2T_defects_inflation_v28_4", 12),
    ("so10_2T_uv_completion_v28_4", 12),
    ("so10_2T_2O_clebsch_v28_4", 12),
    ("so10_2T_referee_defense_v28_4", 14),
    ("so10_2T_round2_defense_v28_4", 12),
    ("so10_2T_round3_inquisitor_v28_4", 12),
    ("so10_2T_round4_final_auditor_v28_4", 12),
    ("so10_2T_10d_flux_stabilization_v28_4", 12),
]

CHECK_LINE_RE = re.compile(r"^\s*\[(PASS|FAIL)\]\s*(.+?)\s*\|\s*(.+)$")


def _patch_dataclass_or_obj(obj: Any, updates: Dict[str, Any]) -> Any:
    if obj is None:
        return None
    if dataclasses.is_dataclass(obj):
        valid = {f.name for f in dataclasses.fields(obj)}
        filt = {k: v for k, v in updates.items() if k in valid}
        return dataclasses.replace(obj, **filt)
    for k, v in updates.items():
        if hasattr(obj, k):
            try:
                object.__setattr__(obj, k, v)
            except Exception:
                pass
    return obj


def install_flux_tau_monkeypatch(core_mod: Any, tau_target: float = TAU_0_FLUX_8D):
    """
    Wraps `core_mod.build_complete_v28_3_state` (and module-level tau constants if present)
    in memory so every downstream module receives `tau_target = 2.37005698` and consistently
    recomputed scales, couplings, and instanton densities.
    """
    import so10_2T_test_core_flux_tau_v28_4 as tc

    snap = tc.evaluate_core_at_tau("8D-Flux-Hotswap", tau_target)
    orig_builder = core_mod.build_complete_v28_3_state

    saved_attrs: Dict[str, Any] = {}
    for attr in ("TAU_0", "TAU_0_DEFAULT", "TAU_0_EMP", "TAU_0_CALIBRATED"):
        if hasattr(core_mod, attr):
            saved_attrs[attr] = getattr(core_mod, attr)
            setattr(core_mod, attr, tau_target)

    def patched_builder(*args: Any, **kwargs: Any) -> Any:
        st = orig_builder(*args, **kwargs)

        geom_updates = {
            "tau_0": snap.tau_0,
            "tau_0_sq": snap.tau_sq,
            "tau_sq": snap.tau_sq,
            "Z_index": snap.Z_index,
            "Z_eff": snap.Z_index,
            "E_T_GeV": snap.E_T_GeV,
            "M_15_GeV": snap.M_15_GeV,
            "M_LR_GeV": snap.M_LR_GeV,
            "rho_lambda_inst_GeV4": 2.0 * snap.V0_de_GeV4,
            "S_YM_ET": 48.0 * snap.tau_sq,
        }
        unif_updates = {
            "alpha_GUT_inv_ET": snap.alpha_GUT_inv_fit,
            "alpha_s_MZ_pred": snap.alpha_s_MZ,
            "alpha_s_MZ": snap.alpha_s_MZ,
            "alpha_s_pull_sigma": snap.alpha_s_pull_sigma,
            "sin2_thetaW_MZ_baseline": snap.sin2_thetaW_MZ,
        }

        g_new = _patch_dataclass_or_obj(getattr(st, "geometry", None), geom_updates)
        u_new = _patch_dataclass_or_obj(getattr(st, "unification", None), unif_updates)
        st_updates = {}
        if g_new is not None:
            st_updates["geometry"] = g_new
        if u_new is not None:
            st_updates["unification"] = u_new
        return _patch_dataclass_or_obj(st, st_updates)

    core_mod.build_complete_v28_3_state = patched_builder

    def restore():
        core_mod.build_complete_v28_3_state = orig_builder
        for k, v in saved_attrs.items():
            setattr(core_mod, k, v)

    return restore, snap


def run_single_module(mod_name: str) -> Dict[str, Any]:
    t0 = time.time()
    buf = io.StringIO()
    if mod_name in sys.modules:
        mod = importlib.reload(sys.modules[mod_name])
    else:
        mod = importlib.import_module(mod_name)

    rc = 1
    err_msg = ""
    try:
        with contextlib.redirect_stdout(buf):
            if hasattr(mod, "main"):
                res_m = mod.main()
                rc = int(res_m) if isinstance(res_m, int) else 0
            else:
                import runpy
                runpy.run_path(str(pathlib.Path(mod.__file__)), run_name="__main__")
                rc = 0
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 0
    except Exception as exc:
        rc = 99
        err_msg = f"{type(exc).__name__}: {exc}"

    dt = time.time() - t0
    out_text = buf.getvalue()
    parsed_checks: List[Dict[str, str]] = []
    for line in out_text.splitlines():
        m = CHECK_LINE_RE.match(line)
        if m:
            parsed_checks.append({
                "status": m.group(1),
                "name": m.group(2).strip(),
                "detail": m.group(3).strip(),
            })

    n_pass = sum(1 for c in parsed_checks if c["status"] == "PASS")
    n_fail = sum(1 for c in parsed_checks if c["status"] == "FAIL")
    return {
        "module": mod_name,
        "rc": rc,
        "elapsed_s": round(dt, 2),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_total": len(parsed_checks),
        "checks": parsed_checks,
        "error": err_msg,
    }


def main() -> int:
    t_start = time.time()
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))

    print("=" * 120)
    print(f"EDITION v28.4.7 NON-DESTRUCTIVE HOT-SWAP RUNNER: tau_0 = {TAU_0_FLUX_8D:.8f} vs {TAU_0_EMPIRICAL:.8f}")
    print("=" * 120)

    try:
        import so10_2T_core_v28_3 as core_mod  # type: ignore
    except ImportError as exc:
        print(f"[ERROR] Could not import so10_2T_core_v28_3 from {here}: {exc}")
        return 1

    restore_fn, snap = install_flux_tau_monkeypatch(core_mod, TAU_0_FLUX_8D)
    print(f"  [In-Memory Patch Active] tau_0 = {snap.tau_0:.8f} | E_T = {snap.E_T_GeV:.4e} GeV | alpha_s(M_Z) = {snap.alpha_s_MZ:.6f} ({snap.alpha_s_pull_sigma:+.2f}s)")
    print(f"  [Disk Safety]            0 files modified on disk; monkeypatch restricted to current Python process.\n")

    results: List[Dict[str, Any]] = []
    failed_details: List[Tuple[str, str, str]] = []

    try:
        for idx, (mod_name, expected_n) in enumerate(MODULES_13, 1):
            mod_path = here / f"{mod_name}.py"
            if not mod_path.exists():
                print(f"  [SKIP] Module {idx:2d} | {mod_name:40s} | File not found at {mod_path.name}")
                continue

            res = run_single_module(mod_name)
            results.append(res)
            tag = "PASS" if (res["rc"] == 0 and res["n_fail"] == 0) else ("ERR " if res["error"] else "DIFF")
            print(
                f"  [{tag}] Module {idx:2d} | {mod_name:40s} | "
                f"{res['n_pass']:2d}/{res['n_total']:2d} (exp {expected_n:2d}) | {res['elapsed_s']:6.2f} s"
                + (f" | {res['error']}" if res["error"] else "")
            )
            for chk in res["checks"]:
                if chk["status"] != "PASS":
                    failed_details.append((mod_name, chk["name"], chk["detail"]))
    finally:
        restore_fn()

    tot_pass = sum(r["n_pass"] for r in results)
    tot_checks = sum(r["n_total"] for r in results)
    tot_time = time.time() - t_start

    print("-" * 120)
    print(f"HOT-SWAP TOTALS AT tau_0 = {TAU_0_FLUX_8D:.8f}: {tot_pass}/{tot_checks} assertions PASSED across {len(results)} modules ({tot_time:.2f} s).")

    if failed_details:
        print("\nASSERTIONS SENSITIVE TO HARDCODED EMPIRICAL tau_0 = 2.37095324 TOLERANCES:")
        for m_name, c_name, c_det in failed_details:
            print(f"  * [{m_name}] {c_name} -> {c_det}")
    else:
        print("\nALL ASSERTIONS PASSED WITHOUT A SINGLE TOLERANCE BREACH!")

    report_json = here / "hotswap_flux_tau_report_v28_4_7.json"
    report_json.write_text(json.dumps({
        "tau_0_hotswap": TAU_0_FLUX_8D,
        "tau_0_empirical": TAU_0_EMPIRICAL,
        "total_passed": tot_pass,
        "total_checks": tot_checks,
        "elapsed_seconds": round(tot_time, 2),
        "shifted_or_failed_assertions": [
            {"module": m, "check": c, "detail": d} for (m, c, d) in failed_details
        ],
        "modules": results,
    }, indent=2))
    print(f"Exported full JSON report -> {report_json}")
    print("=" * 120)
    return 0 if (tot_pass == tot_checks and tot_checks > 0) else 1


if __name__ == "__main__":
    sys.exit(main())