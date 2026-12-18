#!/usr/bin/env python3
"""SedFoam 二维后处理主入口（无跨时刻 e 差分，采用控制体雷诺输运收支）。

用法示例：
  python3 sedfoam_post/main.py
  python3 sedfoam_post/main.py --stress-only
  python3 sedfoam_post/main.py --case /path/to/case --output-dir /path/to/out
"""

import argparse
from pathlib import Path

import numpy as np

from budget import compute_control_volume_budget
from columns import (
    above_level_flux_stats,
    band_mean_velocity,
    column_partition_metrics,
    muI_band_thickness,
    thickness_weighted_alpha,
    zero_velocity_band,
)
from config import PostConfig
from foam_io import FoamCase, write_metadata_json, write_profile_csv, write_records_csv
from surfaces import calculate_surface_geometry_stress, raw_stress_columns, sample_stress


def _centred_speed(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """基于已提取时间序列计算中心差分速度（端点用单侧差分）。"""
    n = len(times)
    speed = np.full(n, np.nan)
    for i in range(n):
        if not np.isfinite(values[i]):
            continue
        if 0 < i < n - 1 and np.isfinite(values[i - 1]) and np.isfinite(values[i + 1]):
            speed[i] = (values[i + 1] - values[i - 1]) / (times[i + 1] - times[i - 1])
        elif i + 1 < n and np.isfinite(values[i + 1]):
            speed[i] = (values[i + 1] - values[i]) / (times[i + 1] - times[i])
        elif i > 0 and np.isfinite(values[i - 1]):
            speed[i] = (values[i] - values[i - 1]) / (times[i] - times[i - 1])
    return speed


def _resolve_reference_bed(case: FoamCase, cfg: PostConfig, first_frame: dict | None) -> tuple[np.ndarray, str]:
    """提取初始未扰动床面储量 I_bed_ref(x)，用于计算累积净侵蚀 E_bed_cum = I_bed_ref - I_bed。"""
    candidates = [cfg.bed_ref_field_time] if cfg.bed_ref_field_time is not None else [cfg.time_offset, 0.0]
    for t_ref in candidates:
        if t_ref is not None and case.exists(t_ref, "alpha.a"):
            a_ref = case.scalar(t_ref, "alpha.a")
            i_bed_ref = np.array([
                column_partition_metrics(case.ycols[j], a_ref[case.columns[j]], np.zeros(len(case.ycols[j])), cfg)["I_bed"]
                for j in range(len(case.x))
            ])
            return i_bed_ref, f"field_time_{t_ref:g}s"

    # 若未找到初始时刻文件，则取首帧头部前方未扰动区中位数
    if first_frame is not None:
        ahead = case.x > (first_frame["head_x"] + 0.05)
        ref_vals = first_frame["snapshot"]["I_bed"][ahead]
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        if ref_vals.size:
            return np.full(len(case.x), float(np.median(ref_vals))), "undisturbed_ahead_of_first_head"
    return np.full(len(case.x), np.nan), "unavailable"


def _clear_previous_csvs(out: Path) -> None:
    """清掉上一次运行留下的 CSV（旧时刻/旧列），保证输出目录只保留本次结果。"""
    for pattern in ("e_comparison_t*.csv", "stress_a*_t*.csv",
                    "two_surfaces_summary.csv", "control_volume_solid_budget.csv"):
        for p in out.glob(pattern):
            p.unlink()


def run_stress_only(cfg: PostConfig) -> None:
    levels = tuple(cfg.stress_levels)
    case = FoamCase(
        cfg.sol, levels,
        round_x=cfg.round_x, head_only=cfg.head_only,
        head_alpha=cfg.head_alpha, head_y_min=cfg.head_y_min,
    )
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _clear_previous_csvs(out)
    completed = 0
    for t in sorted(set(cfg.times)):
        if not case.exists(t, "alpha.a"):
            print(f"t={t:g}: 缺少 alpha.a，跳过")
            continue
        a = case.scalar(t, "alpha.a")
        head_x = case.head_from_alpha(a)
        dist, keep = case.output_window(head_x)
        if not np.any(keep):
            continue
        surfaces = case.extract_surfaces(a)
        taub, taua = case.read_stresses(t)
        for level in levels:
            tag = f"a{round(100 * level):03d}"
            surf = surfaces[level]
            raw = raw_stress_columns(sample_stress(taub, surf), sample_stress(taua, surf))
            cols = {"x_m": case.x, "distance_behind_head_m": dist, f"eta_m_{tag}": surf[0]}
            cols.update({f"{k}_{tag}": v for k, v in raw.items()})
            target = out / f"stress_{tag}_t{t - cfg.time_offset:g}.csv"
            write_profile_csv(target, cols, keep)
            print(f"  -> {target}")
        completed += 1
    if not completed:
        raise RuntimeError("没有可输出的时刻，请检查路径与 times 配置")


def process_timestep(case: FoamCase, t: float, cfg: PostConfig) -> dict | None:
    """纯单时刻处理：每个 OpenFOAM 场目录严格只读一次。"""
    a = case.scalar(t, "alpha.a")
    head_x = case.head_from_alpha(a)
    dist, keep = case.output_window(head_x)
    if not np.any(keep):
        return None

    nx = len(case.x)
    ua = case.read_field(t, "U.a")
    taub, taua = case.read_stresses(t)
    mu_i = case.scalar(t, cfg.muI_field) if case.exists(t, cfg.muI_field) else None
    surfaces = case.extract_surfaces(a)

    part_keys = (
        "dilute_top_y", "h_L", "h_U", "mean_alpha_L", "mean_alpha_U",
        "R_rho", "R_B", "R_F", "I_bed", "I_L", "I_U_all", "F_bed", "F_L", "F_U_all",
        "u_sL_mean", "M_sL",
    )
    part = {k: np.full(nx, np.nan) for k in part_keys}
    aux_keys = (
        "mean_ux", "thickness", "z_thick", "z_lower", "z_ux", "z_uy",
        "mean_alpha_u", "alpha_band", "alpha_top", "q_s", "muI_thick",
    )
    aux = {k: np.full(nx, np.nan) for k in aux_keys}

    for j in range(nx):
        ids, y = case.columns[j], case.ycols[j]
        ac, uc = a[ids], ua[0, ids]
        pm = column_partition_metrics(y, ac, uc, cfg)
        for k in part_keys:
            part[k][j] = pm[k]

        if not keep[j]:
            continue
        aux["mean_ux"][j], aux["thickness"][j] = band_mean_velocity(y, ac, uc, cfg.alpha_low, cfg.alpha_high)
        zl, zu, zux, zuy = zero_velocity_band(y, ac, uc, ua[1, ids], cfg.alpha_low, cfg.zero_velocity_tol)
        aux["z_lower"][j], aux["z_ux"][j], aux["z_uy"][j] = zl, zux, zuy
        if np.isfinite(zu - zl) and zu >= zl:
            aux["z_thick"][j] = zu - zl
        aux["mean_alpha_u"][j], aux["q_s"][j] = above_level_flux_stats(y, ac, uc, cfg.alpha_high)
        aux["alpha_band"][j], aux["alpha_top"][j] = thickness_weighted_alpha(y, ac, cfg.alpha_low, cfg.alpha_high)
        if mu_i is not None:
            aux["muI_thick"][j] = muI_band_thickness(y, mu_i[ids], cfg.muI_low, cfg.muI_high, cfg.muI_search_y_min)

    data = {
        "x_m": case.x,
        "distance_behind_head_m": dist,
        "head_x_m": np.full(nx, head_x),
        "head_speed_m_s": np.full(nx, np.nan),            # 循环结束后统一回填
        "mean_Uax_m_s": aux["mean_ux"],
        "mean_Uax_minus_head_m_s": np.full(nx, np.nan),   # 循环结束后统一回填
        "mean_alpha_u_weighted": aux["mean_alpha_u"],
        "mean_alpha_057_008": aux["alpha_band"],
        "mean_alpha_008_top": aux["alpha_top"],
        "dilute_top_y_m": part["dilute_top_y"],
        "h_dense_m": part["h_L"],
        "h_dilute_m": part["h_U"],
        "mean_alpha_dense": part["mean_alpha_L"],
        "mean_alpha_dilute": part["mean_alpha_U"],
        "R_rho": part["R_rho"],
        "R_B": part["R_B"],
        "R_F": part["R_F"],
        "band_thickness_m": aux["thickness"],
        "band_thickness_zero_vel_m": aux["z_thick"],
        "band_zero_vel_lower_m": aux["z_lower"],
        "band_zero_vel_ux_m_s": aux["z_ux"],
        "band_zero_vel_uy_m_s": aux["z_uy"],
        "band_zero_vel_speed_m_s": np.hypot(aux["z_ux"], aux["z_uy"]),
        "muI_thickness_m": aux["muI_thick"],
        "q_s_m2_s": aux["q_s"],
        "I_bed_m": part["I_bed"],
        "I_L_m": part["I_L"],
        "I_U_m": part["I_U_all"],
        "E_bed_cum_m": np.full(nx, np.nan),               # 循环结束后由 I_bed_ref - I_bed 回填
        "F_bed_m2_s": part["F_bed"],
        "F_L_m2_s": part["F_L"],
        "F_U_m2_s": part["F_U_all"],
        "q_sL_m2_s": part["F_L"],          # = ∫_{Omega_L} alpha_s * u_{s,x} dy (与 F_L_m2_s 完全一致)
        "u_sL_mean_m_s": part["u_sL_mean"], # = q_sL / I_L
        "M_sL_N_m": part["M_sL"],          # = rho_s * ∫_{Omega_L} alpha_s * u_{s,x}^2 dy (N/m)
    }

    for level in cfg.surface_levels:
        tag = f"a{round(100 * level):03d}"
        # 每个界面的所有列都统一带界面后缀（0.08 -> _a008，0.57 -> _a057），不再写无后缀列。
        sres = calculate_surface_geometry_stress(case.x, surfaces[level], level, taub, taua, cfg)
        data.update({f"{k}_{tag}": v for k, v in sres.items()})

    snapshot = {
        "time_display_s": t - cfg.time_offset,
        "I_bed": part["I_bed"], "I_L": part["I_L"], "I_U_all": part["I_U_all"],
        "F_bed": part["F_bed"], "F_L": part["F_L"], "F_U_all": part["F_U_all"],
    }
    return dict(time_field_s=t, time_display_s=t - cfg.time_offset,
                head_x=head_x, keep=keep, data=data, snapshot=snapshot)


def run_full(cfg: PostConfig) -> None:
    cfg.validate()
    case = FoamCase(
        cfg.sol, cfg.surface_levels,
        round_x=cfg.round_x, head_only=cfg.head_only,
        head_alpha=cfg.head_alpha, head_y_min=cfg.head_y_min,
    )
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _clear_previous_csvs(out)

    frames = []
    for t in sorted(set(cfg.times)):
        missing = [f for f in ("alpha.a", "U.a") if not case.exists(t, f)]
        if missing:
            print(f"t={t:g}: 缺少 {', '.join(missing)}，跳过")
            continue
        frame = process_timestep(case, t, cfg)
        if frame is None:
            print(f"t={t:g}: 头部窗口内无有效列，跳过")
            continue
        frames.append(frame)
        print(f"  已提取 t={frame['time_display_s']:g} s (场 {t:g} s)")

    if not frames:
        raise RuntimeError("没有可输出的时刻，请检查路径与 times 配置")

    # 统一回填 head_speed 与相对初始床面的累积侵蚀 E_bed_cum_m
    t_arr = np.array([f["time_display_s"] for f in frames])
    hx_arr = np.array([f["head_x"] for f in frames])
    hs_arr = _centred_speed(t_arr, hx_arr)
    i_bed_ref, bed_ref_src = _resolve_reference_bed(case, cfg, frames[0])
    print(f"参考初始床面来源: {bed_ref_src}")

    summaries = []
    for frame, hs in zip(frames, hs_arr):
        d = frame["data"]
        d["head_speed_m_s"][:] = hs
        d["mean_Uax_minus_head_m_s"] = d["mean_Uax_m_s"] - hs
        d["E_bed_cum_m"] = i_bed_ref - d["I_bed_m"]
        target = out / f"e_comparison_t{frame['time_display_s']:g}.csv"
        write_profile_csv(target, d, frame["keep"])
        summaries.append(dict(
            time_field_s=frame["time_field_s"],
            time_display_s=frame["time_display_s"],
            head_x_m=frame["head_x"],
            head_speed_m_s=float(hs),
        ))

    write_metadata_json(out / "two_surfaces_parameters.json", cfg.to_metadata(bed_ref_src))
    write_records_csv(out / "two_surfaces_summary.csv", summaries)
    cv_rows = compute_control_volume_budget([f["snapshot"] for f in frames], case.x, cfg.cv_x0_m, cfg.cv_x1_m)
    write_records_csv(out / "control_volume_solid_budget.csv", cv_rows)

    max_res = max((abs(r["mass_residual_m2_s"]) for r in cv_rows), default=0.0)
    print(f"完成：{len(frames)} 帧 CSV、two_surfaces_summary.csv 与 control_volume_solid_budget.csv")
    print(f"控制体三层守恒最大残差: {max_res:.3e} m^2/s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SedFoam 二维模块化后处理")
    parser.add_argument("--stress-only", action="store_true", help="仅提取 stress_levels 各等值面原始应力")
    parser.add_argument("--case", help="覆盖 config.py 中的 OpenFOAM 算例目录")
    parser.add_argument("--output-dir", help="覆盖 config.py 中的输出目录")
    parser.add_argument("--cv-x0", type=float, help="覆盖控制体左边界 x0 (m)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PostConfig()
    if args.case:
        cfg.sol = args.case
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.cv_x0 is not None:
        cfg.cv_x0_m = args.cv_x0
    if args.stress_only:
        run_stress_only(cfg)
    else:
        run_full(cfg)


if __name__ == "__main__":
    main()