#!/usr/bin/env python3
"""Cases 1–4 多工况浮力通量无量纲汇总脚本（Plan A + R_B，全流场无窗口统计，不切分头部/主体）。

基于入流单宽浮力通量 B_0 = g'_0 * q_0 构造特征速度 U_b = B_0^(1/3) 与特征时间
T_b = h_in / B_0^(1/3)，统一以无量纲时间 t* = t / T_b 为横轴，标出转折区竖带
t* in [45, 54]，输出面向论文 4.2 / 4.3 / 4.4 节的多工况汇总图与数据表：

  1. fig4_2_dimensionless_front_dynamics.(png|pdf)
     (a) 层移前锋与浊流头部速度比 U_sf / U_head vs. t*
     (b) 无量纲头部推进速度 U_head / B_0^(1/3) vs. t*
  2. fig4_2_dimensionless_gap_and_speeds.(png|pdf)
     (a) 归一化前锋–头部间距 xi_3mm / h_in vs. t*
     (b) 无量纲层移前锋推进速度 U_sf / B_0^(1/3) vs. t*
  3. fig4_3_stratification_vs_tstar.(png|pdf)   [Plan A + R_B 核心汇总图]
     (a) 3 mm 前锋后方整体动态密度比 R_rho,bulk(t*)（剔除近入口冲刷区 x < x_cut）
     (b) 3 mm 前锋后方局地最小浮力分配比 R_B,min(t*)（对照 R_B = 0.5 与 0.3）
     (c) 低浮力比富集区归一化流向长度 L_{R_B < 0.3} / h_in vs. t*
  4. fig4_3_RB_extent_comparison_vs_tstar.(png|pdf)   [Plan A 补充对照图]
     (a) 全流场整体静浮力比 R_B,bulk(t*)
     (b) L_{R_B < 0.5} / h_in vs. t*
     (c) L_{R_B < 0.3} / h_in vs. t*
  5. fig4_4_flux_budget_vs_tstar.(png|pdf)
     全窗口（xi <= behind_max）净供沙通量收支：
     (a) Q_bed,net / q_0；(b) Q_int,net / q_0；(c) Q_net / q_0
  6. multicase_dimensionless_timeseries.csv & multicase_crossover_summary.csv

  运行方式：
  修改顶部 CASES 列表中的 csv_dir 与 OUTPUT_DIR 后运行：
  python3 multicase_dimensionless_summary_v2.py
"""

import csv
import glob
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


# ==============================================================================
# 1. 用户配置区（请按实际路径修改 CASES 中的 csv_dir 与 OUTPUT_DIR）
# ==============================================================================

CASES = [
    {
        "name": "Case 1",
        "label": r"Case 1 ($q_0 = 65\ \mathrm{cm^2\,s^{-1}}$)",
        "csv_dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3114",
        "q0": 0.0065,       # 入流单宽流量 (m^2/s)
        "alpha_in": 0.02,   # 入流含沙体积分数
        "h_in": 0.03,       # 入口开度高度 (m)
        "color": "#0000a2", # 低饱和深灰
        "marker": "o",
        "ls": "-",
        "lw": 1.6,
    },
    {
        "name": "Case 2",
        "label": r"Case 2 ($q_0 = 70\ \mathrm{cm^2\,s^{-1}}$)",
        "csv_dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3116",
        "q0": 0.0070,
        "alpha_in": 0.02,
        "h_in": 0.03,
        "color": "#e9c716", # 低饱和钢蓝
        "marker": "s",
        "ls": "-",
        "lw": 1.6,
    },
    {
        "name": "Case 3",
        "label": r"Case 3 ($q_0 = 75\ \mathrm{cm^2\,s^{-1}}$)",
        "csv_dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3118",
        "q0": 0.0075,
        "alpha_in": 0.02,
        "h_in": 0.03,
        "color": "#bc272d", # 低饱和暖橙（代表算例，线宽略加粗）
        "marker": "^",
        "ls": "-",
        "lw": 2.1,
    },
    {
        "name": "Case 4",
        "label": r"Case 4 ($q_0 = 80\ \mathrm{cm^2\,s^{-1}}$)",
        "csv_dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3119",
        "q0": 0.0080,
        "alpha_in": 0.02,
        "h_in": 0.03,
        "color": "#50ad9f", # 深青灰
        "marker": "D",
        "ls": "-",
        "lw": 1.6,
    },
]

OUTPUT_DIR = "/home/amber/postpro/Scour/vanTC/shields/multicase_dimensionless_summary"

# ---- 物理常数与时间窗口 ----
RHO_S = 1530.0
RHO_F = 1000.0
GRAVITY = 9.81
CSV_PATTERN = "e_comparison_t*.csv"
TIME_MIN, TIME_MAX = 2.0, 34.0

# ---- 前锋与全局统计参数（零头部窗口参数） ----
FRONT_LEVEL_MM = 3.0
FRONT_SEARCH_MAX_M = 1.50
FRONT_DEFINITION = "a057"    # "zero_vel"（band_thickness_zero_vel_m）或 "a057"（band_thickness_m）

INLET_EXCLUDE_X_M = 0.30         # 剔除近入口射流冲刷坑 x < 0.30 m，防止入口坑污染 R_B,min 与长度统计
RB_EXTENT_THRESHOLDS = (0.5, 0.3)
FLUX_BUDGET_BEHIND_MAX_M = 2.5   # 4.4 全窗口通量积分范围 xi in [0, behind_max]
INTERFACE_ALPHA_LOWER = 0.57
INTERFACE_ALPHA_UPPER = 0.08

# 通量无量纲化口径："q0" -> Q / q_0；"qs0" -> Q / (alpha_in * q_0)
FLUX_NORM_MODE = "q0"



# ---- 绘图参考线与导出精度 ----
CROSSOVER_TSTAR_BAND = (45.0, 54.0)  # t_c* ≈ 48–51 转折区竖向阴影带
R_RHO_CRIT = 0.4
R_B_CRIT = 0.5
R_B_LOW = 0.3
EXPORT_DPI = 600
EXPORT_PDF = False

PAPER_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12.5,
    "axes.labelsize": 12.5,
    "axes.titlesize": 12.5,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "legend.fontsize": 12.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


# ==============================================================================
# 2. 基础读写、插值与前锋识别工具
# ==============================================================================

def buoyancy_scales(q0, alpha_in, h_in, rho_s=RHO_S, rho_f=RHO_F, g=GRAVITY):
    """计算入流约化重力 g'_0、浮力通量 B_0、特征浮力速度 U_b 与特征时间 T_b。"""
    g_prime_0 = ((rho_s - rho_f) / rho_f) * g * alpha_in
    B0 = g_prime_0 * q0
    if B0 <= 0.0:
        raise ValueError("浮力通量 B_0 必须为正（alpha_in > 0 且 q0 > 0）。")
    U_b = B0 ** (1.0 / 3.0)
    T_b = h_in / U_b
    return g_prime_0, B0, U_b, T_b


def time_from_filename(path):
    match = re.search(r"_t([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\.csv$", Path(path).name)
    if match is None:
        raise ValueError(f"文件名中无法解析时间: {path}")
    return float(match.group(1))


def read_csv_table(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = [name.strip() for name in next(csv.reader(f))]
    data = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2, encoding="utf-8-sig")
    if data.size == 0:
        return header, np.empty((0, len(header)))
    return header, data


def load_case_tables(directory, time_min=TIME_MIN, time_max=TIME_MAX):
    paths = []
    for p in glob.glob(os.path.join(directory, CSV_PATTERN)):
        try:
            t = time_from_filename(p)
        except ValueError:
            continue
        if time_min <= t <= time_max:
            paths.append(p)
    paths.sort(key=time_from_filename)
    tables = [(p, *read_csv_table(p)) for p in paths]
    tables = [tbl for tbl in tables if len(tbl[2])]
    times = np.array([time_from_filename(p) for p, _, _ in tables], dtype=float)
    return tables, times


def col(table, name):
    _, header, data = table
    return data[:, header.index(name)] if name in header else np.full(len(data), np.nan)


def interpolate_valid(x, y, target):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    good_x = np.isfinite(x)
    order = np.argsort(x[good_x])
    xx, yy = x[good_x][order], y[good_x][order]
    out = np.full(np.shape(target), np.nan, dtype=float)
    valid = np.isfinite(yy)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start == 1:
            match = np.isclose(target, xx[start], rtol=0, atol=1e-12)
            out[match] = yy[start]
        else:
            mask = (target >= xx[start] - 1e-12) & (target <= xx[end - 1] + 1e-12)
            out[mask] = np.interp(np.asarray(target)[mask], xx[start:end], yy[start:end])
    return out


def front_head_x(table):
    head = col(table, "head_x_m")
    if not np.isfinite(head).any():
        head = col(table, "x_m") + col(table, "distance_behind_head_m")
    finite = head[np.isfinite(head)]
    return float(np.median(finite)) if finite.size else np.nan


def find_front_edge_xi(table, level_mm=FRONT_LEVEL_MM):
    """直接从 e_comparison_t*.csv 识别指定厚度的层移前锋距鼻头距离 edge_xi (m)。"""
    band_col = "band_thickness_zero_vel_m" if FRONT_DEFINITION == "zero_vel" else "band_thickness_m"
    if band_col not in table[1]:
        band_col = "band_thickness_m"
    distance = col(table, "distance_behind_head_m")
    delta = col(table, band_col)
    inside = (distance > 0) & (distance < FRONT_SEARCH_MAX_M)
    order = np.argsort(distance[inside])
    xi = np.r_[0.0, distance[inside][order], FRONT_SEARCH_MAX_M]
    delta = np.where(delta >= 0, delta, np.nan)
    endpoints = interpolate_valid(distance, delta, xi[[0, -1]])
    vals = np.r_[endpoints[0], delta[inside][order], endpoints[1]]

    level = level_mm / 1000.0
    finite = np.isfinite(vals)
    above = finite & (vals >= level)
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    if not len(starts):
        return np.nan
    j = int(starts[0])
    if j == 0:
        return 0.0
    if not finite[j - 1]:
        return np.nan
    return float(xi[j - 1] + (level - vals[j - 1]) * (xi[j] - xi[j - 1]) / (vals[j] - vals[j - 1]))


def load_front_track_csv(case_dir, level_mm=FRONT_LEVEL_MM):
    """优先读取 band_front/front_by_time*.csv 中已追踪好的前锋位置，保证与 4.2 节完全一致。"""
    suffix = "" if FRONT_DEFINITION == "zero_vel" else "_a057"
    path = Path(case_dir) / "band_front" / f"front_by_time{suffix}.csv"
    if not path.is_file():
        return {}
    track = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                lvl = float(row["level_mm"])
                t_val = float(row["time_s"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(lvl - level_mm) > 1e-6:
                continue
            status = row.get("status", "")
            edge_xi = float(row["edge_xi_m"]) if row.get("edge_xi_m") not in (None, "", "nan") else np.nan
            head_x = float(row["head_x_m"]) if row.get("head_x_m") not in (None, "", "nan") else np.nan
            if status in ("crossing", "at_head") and np.isfinite(edge_xi):
                track[round(t_val, 6)] = (head_x, edge_xi)
    return track


def centred_speed(time, values):
    t = np.asarray(time, dtype=float)
    v = np.asarray(values, dtype=float)
    speed = np.full(v.shape, np.nan)
    good = np.isfinite(v)
    for i in range(len(v)):
        if not good[i]:
            continue
        if i > 0 and i + 1 < len(v) and good[i - 1] and good[i + 1]:
            speed[i] = (v[i + 1] - v[i - 1]) / (t[i + 1] - t[i - 1])
        elif i + 1 < len(v) and good[i + 1]:
            speed[i] = (v[i + 1] - v[i]) / (t[i + 1] - t[i])
        elif i > 0 and good[i - 1]:
            speed[i] = (v[i] - v[i - 1]) / (t[i] - t[i - 1])
    return speed


def integrate_valid_segments(x, y, mask):
    """仅在连续有效段内按梯形法则积分，不跨越 NaN 缺口。"""
    valid = np.asarray(mask, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return np.nan
    total = 0.0
    has_seg = False
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start >= 2:
            total += float(np.trapz(y[start:end], x[start:end]))
            has_seg = True
    return total if has_seg else np.nan


def measure_length_below_threshold(x, y, valid_mask, threshold):
    """按分段线性插值精确计算有效区间内满足 y(x) < threshold 的累积流向长度 (m)。"""
    total = 0.0
    for i in range(len(x) - 1):
        if not (valid_mask[i] and valid_mask[i + 1]):
            continue
        y0, y1 = y[i], y[i + 1]
        dx = x[i + 1] - x[i]
        if dx <= 0.0 or not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        b0 = y0 < threshold
        b1 = y1 < threshold
        if b0 and b1:
            total += dx
        elif b0 and not b1:
            frac = (threshold - y0) / (y1 - y0)
            total += dx * np.clip(frac, 0.0, 1.0)
        elif not b0 and b1:
            frac = (threshold - y1) / (y0 - y1)
            total += dx * np.clip(frac, 0.0, 1.0)
    return float(total)


def integrate_signed_profile(x, values, valid_mask):
    """对有效段上的 values 正/负部分分别梯形积分，不跨越 NaN 或零点。"""
    positive = 0.0
    negative = 0.0
    for i in range(len(x) - 1):
        if not (valid_mask[i] and valid_mask[i + 1]):
            continue
        v0, v1 = values[i], values[i + 1]
        dx = x[i + 1] - x[i]
        if dx <= 0 or not (np.isfinite(v0) and np.isfinite(v1)):
            continue
        if v0 * v1 < 0:
            f = abs(v0) / (abs(v0) + abs(v1))
            if v0 > 0:
                positive += v0 * dx * f / 2.0
                negative += -v1 * dx * (1.0 - f) / 2.0
            else:
                negative += -v0 * dx * f / 2.0
                positive += v1 * dx * (1.0 - f) / 2.0
        else:
            avg = (v0 + v1) * dx / 2.0
            if avg >= 0:
                positive += avg
            else:
                negative -= avg
    return positive, negative


# ==============================================================================
# 3. 核心物理量计算：Plan A + R_B 全流场无窗口统计 & 双界面净供沙通量收支
# ==============================================================================

def compute_global_stratification_metrics(table, front_xi, h_in, x_cut=INLET_EXCLUDE_X_M):
    """Plan A + R_B 全流场无窗口分层统计（剔除近入口冲刷区 x < x_cut，绝不人为划分头部/主体）：

      1. 在 3 mm 前锋后方（x >= x_cut 且 xi >= front_xi）统计：
         - R_B_min, R_B_p05: 局地静浮力比的极小值与 5% 下分位数
         - L_RB_lt_03_m, L_RB_lt_05_m: 满足 R_B < 0.3 与 R_B < 0.5 的精确流向长度（未达前锋前为 0）
         - R_rho_bulk: 速度加权均浓的层厚加权全局比 <alpha_sU>_{hU} / <alpha_sL>_{hL}
         - R_B_bulk_behind_front: 前锋后方静浮力整体积分比 ∫I_U dx / ∫(I_L + I_U) dx
      2. 在整股浊流全长（x >= x_cut 且 xi >= 0）同步计算：
         - R_B_bulk_full: 整股浊流全局静浮力比
         - thickness_frac_global: 整股浊流致密层相对厚度占比 ∫h_L dx / ∫(h_L + h_U) dx
    """
    x = col(table, "x_m")
    order = np.argsort(x, kind="stable")
    x = x[order]
    xi = col(table, "distance_behind_head_m")[order]
    h_l = col(table, "h_dense_m")[order]
    h_u = col(table, "h_dilute_m")[order]
    a_l_h = col(table, "mean_alpha_057_008")[order]
    a_l_u = col(table, "mean_alpha_dense")[order]
    a_u_u = col(table, "mean_alpha_dilute")[order]
    r_b = col(table, "R_B")[order]

    in_full = np.isfinite(x) & np.isfinite(xi) & (xi >= 0.0) & (x >= x_cut)
    has_front = np.isfinite(front_xi)
    behind_front = in_full & (xi >= float(front_xi) - 1e-12) if has_front else np.zeros_like(in_full)

    # 1. R_B,min / R_B,p05 与低 R_B 区流向长度（仅在前锋后方，避开前锋外未起动床面与鼻尖捏断）
    valid_rb_bf = behind_front & np.isfinite(r_b) & (r_b >= 0.0) & (r_b <= 1.0)
    if np.any(valid_rb_bf):
        rb_vals = r_b[valid_rb_bf]
        R_B_min = float(np.min(rb_vals))
        R_B_p05 = float(np.percentile(rb_vals, 5))
        L_lt_03 = measure_length_below_threshold(x, r_b, valid_rb_bf, R_B_LOW)
        L_lt_05 = measure_length_below_threshold(x, r_b, valid_rb_bf, R_B_CRIT)
    else:
        R_B_min = np.nan
        R_B_p05 = np.nan
        # 若该时刻已有有效 R_B 数据但尚未形成 3 mm 前锋，低 R_B 致密富集区长度为 0
        has_rb_col = np.isfinite(r_b[in_full]).any()
        L_lt_03 = 0.0 if has_rb_col else np.nan
        L_lt_05 = 0.0 if has_rb_col else np.nan

    # 2. 前锋后方整体动态密度比 R_rho,bulk（严格基于速度加权 mean_alpha_dense 与 mean_alpha_dilute）
    valid_l = behind_front & np.isfinite(a_l_u) & np.isfinite(h_l) & (h_l > 0.0)
    valid_u = behind_front & np.isfinite(a_u_u) & np.isfinite(h_u) & (h_u > 0.0)
    num_l = integrate_valid_segments(x, a_l_u * h_l, valid_l)
    den_l = integrate_valid_segments(x, h_l, valid_l)
    num_u = integrate_valid_segments(x, a_u_u * h_u, valid_u)
    den_u = integrate_valid_segments(x, h_u, valid_u)
    alpha_L_bulk = num_l / den_l if (np.isfinite(num_l) and np.isfinite(den_l) and den_l > 0.0) else np.nan
    alpha_U_bulk = num_u / den_u if (np.isfinite(num_u) and np.isfinite(den_u) and den_u > 0.0) else np.nan
    R_rho_bulk = (
        alpha_U_bulk / alpha_L_bulk
        if (np.isfinite(alpha_U_bulk) and np.isfinite(alpha_L_bulk) and alpha_L_bulk > 0.0)
        else np.nan
    )

    # 3. 整体静浮力积分比 R_B,bulk（整股浊流全长 & 前锋后方两种留档）
    I_L = a_l_h * h_l
    def _bulk_rb(region_mask):
        ok = region_mask & np.isfinite(I_L) & (I_L >= 0.0) & np.isfinite(r_b) & (r_b >= 0.0) & (r_b < 1.0 - 1e-9)
        if np.count_nonzero(ok) < 2:
            return np.nan
        I_U = np.full_like(I_L, np.nan)
        I_U[ok] = I_L[ok] * (r_b[ok] / (1.0 - r_b[ok]))
        int_l = integrate_valid_segments(x, I_L, ok)
        int_u = integrate_valid_segments(x, I_U, ok)
        if np.isfinite(int_l) and np.isfinite(int_u) and (int_l + int_u) > 0.0:
            return float(int_u / (int_l + int_u))
        return np.nan

    R_B_bulk_full = _bulk_rb(in_full)
    R_B_bulk_bf = _bulk_rb(behind_front)

    # 4. 整股浊流相对厚度占比
    valid_h = in_full & np.isfinite(h_l) & np.isfinite(h_u) & (h_l >= 0.0) & (h_u >= 0.0)
    int_hl = integrate_valid_segments(x, h_l, valid_h)
    int_hu = integrate_valid_segments(x, h_u, valid_h)
    thick_frac_global = (
        float(int_hl / (int_hl + int_hu))
        if (np.isfinite(int_hl) and np.isfinite(int_hu) and (int_hl + int_hu) > 0.0)
        else np.nan
    )

    return dict(
        R_rho_bulk=R_rho_bulk,
        alpha_L_bulk=alpha_L_bulk,
        alpha_U_bulk=alpha_U_bulk,
        R_B_min=R_B_min,
        R_B_p05=R_B_p05,
        R_B_bulk_full=R_B_bulk_full,
        R_B_bulk_behind_front=R_B_bulk_bf,
        L_RB_lt_03_m=L_lt_03,
        L_RB_lt_05_m=L_lt_05,
        L_RB_lt_03_over_hin=L_lt_03 / h_in if np.isfinite(L_lt_03) else np.nan,
        L_RB_lt_05_over_hin=L_lt_05 / h_in if np.isfinite(L_lt_05) else np.nan,
        thickness_frac_global=thick_frac_global,
    )


def compute_interface_flux_window(table, xi_max=FLUX_BUDGET_BEHIND_MAX_M):
    """在全窗口 xi in [0, xi_max] 内计算双界面固相体积通量收支（m^2/s）。"""
    x = col(table, "x_m")
    order = np.argsort(x, kind="stable")
    x = x[order]
    xi = col(table, "distance_behind_head_m")[order]
    e057 = col(table, "e_m_s_a057")[order]
    e008 = col(table, "e_m_s_a008")[order]

    win = np.isfinite(x) & np.isfinite(xi) & (xi >= 0.0) & (xi <= xi_max)
    e057_pos, e057_neg = integrate_signed_profile(x, e057, win & np.isfinite(e057))
    e008_pos, e008_neg = integrate_signed_profile(x, e008, win & np.isfinite(e008))

    q_bed_ero = INTERFACE_ALPHA_LOWER * e057_pos
    q_bed_dep = INTERFACE_ALPHA_LOWER * e057_neg
    q_bed_net = q_bed_ero - q_bed_dep

    q_int_sus = INTERFACE_ALPHA_UPPER * e008_pos
    q_int_set = INTERFACE_ALPHA_UPPER * e008_neg
    q_int_net = q_int_set - q_int_sus

    return dict(
        Q_bed_erosion=q_bed_ero,
        Q_bed_deposition=q_bed_dep,
        Q_bed_net=q_bed_net,
        Q_int_settling=q_int_set,
        Q_int_suspension=q_int_sus,
        Q_int_net=q_int_net,
        Q_net=q_bed_net + q_int_net,
    )


def analyze_single_case(cfg):
    """提取单个算例的完整无量纲时间序列与转折点汇总。"""
    csv_dir = cfg["csv_dir"]
    tables, times = load_case_tables(csv_dir)
    if not tables:
        print(f"[跳过] {cfg['name']}: 在 {csv_dir} 中未找到 {TIME_MIN:g}–{TIME_MAX:g} s 的 {CSV_PATTERN}")
        return None, None

    # 诊断提示：检查新版速度加权列与分层列是否齐全
    sample_hdr = set(tables[0][1])
    missing_cols = [c for c in ("mean_alpha_dense", "mean_alpha_dilute", "R_B", "h_dense_m", "h_dilute_m") if c not in sample_hdr]
    if missing_cols:
        print(f"[警告] {cfg['name']} 的 CSV 缺少列 {missing_cols}，请用最新版 sedfoam_surface_stress.py 重新生成该算例 CSV！")

    g_prime_0, B0, U_b, T_b = buoyancy_scales(cfg["q0"], cfg["alpha_in"], cfg["h_in"])
    q_norm = cfg["q0"] if FLUX_NORM_MODE == "q0" else (cfg["alpha_in"] * cfg["q0"])
    front_csv_map = load_front_track_csv(csv_dir)

    rows = []
    head_xs, front_xs = [], []
    for t, table in zip(times, tables):
        key_t = round(float(t), 6)
        if key_t in front_csv_map:
            hx, edge_xi = front_csv_map[key_t]
            if not np.isfinite(hx):
                hx = front_head_x(table)
        else:
            hx = front_head_x(table)
            edge_xi = find_front_edge_xi(table)
        fx = hx - edge_xi if (np.isfinite(hx) and np.isfinite(edge_xi)) else np.nan
        head_xs.append(hx)
        front_xs.append(fx)

        strat = compute_global_stratification_metrics(table, edge_xi, cfg["h_in"], INLET_EXCLUDE_X_M)
        flux = compute_interface_flux_window(table, FLUX_BUDGET_BEHIND_MAX_M)
        active_len = max(hx - INLET_EXCLUDE_X_M, 1e-9) if np.isfinite(hx) else np.nan

        rows.append(dict(
            case=cfg["name"],
            q0_m2_s=cfg["q0"],
            alpha_in=cfg["alpha_in"],
            h_in_m=cfg["h_in"],
            B0_m3_s3=B0,
            U_b_m_s=U_b,
            T_b_s=T_b,
            time_s=float(t),
            t_star=float(t / T_b),
            head_x_m=hx,
            front_x_m=fx,
            front_xi_m=edge_xi,
            front_xi_over_hin=edge_xi / cfg["h_in"] if np.isfinite(edge_xi) else np.nan,
            R_rho_bulk=strat["R_rho_bulk"],
            alpha_L_bulk=strat["alpha_L_bulk"],
            alpha_U_bulk=strat["alpha_U_bulk"],
            R_B_min=strat["R_B_min"],
            R_B_p05=strat["R_B_p05"],
            R_B_bulk_full=strat["R_B_bulk_full"],
            R_B_bulk_behind_front=strat["R_B_bulk_behind_front"],
            L_RB_lt_03_m=strat["L_RB_lt_03_m"],
            L_RB_lt_05_m=strat["L_RB_lt_05_m"],
            L_RB_lt_03_over_hin=strat["L_RB_lt_03_over_hin"],
            L_RB_lt_05_over_hin=strat["L_RB_lt_05_over_hin"],
            L_RB_lt_03_frac=strat["L_RB_lt_03_m"] / active_len if (np.isfinite(strat["L_RB_lt_03_m"]) and np.isfinite(active_len)) else np.nan,
            thickness_frac_global=strat["thickness_frac_global"],
            Q_bed_net_m2_s=flux["Q_bed_net"],
            Q_int_net_m2_s=flux["Q_int_net"],
            Q_net_m2_s=flux["Q_net"],
            Q_bed_net_norm=flux["Q_bed_net"] / q_norm,
            Q_int_net_norm=flux["Q_int_net"] / q_norm,
            Q_net_norm=flux["Q_net"] / q_norm,
        ))

    u_head = centred_speed(times, head_xs)
    u_sf = centred_speed(times, front_xs)
    for row, uh, us in zip(rows, u_head, u_sf):
        row["U_head_m_s"] = float(uh)
        row["U_sf_m_s"] = float(us)
        row["U_head_over_Ub"] = float(uh / U_b) if np.isfinite(uh) else np.nan
        row["U_sf_over_Ub"] = float(us / U_b) if np.isfinite(us) else np.nan
        row["U_sf_over_U_head"] = float(us / uh) if (np.isfinite(us) and np.isfinite(uh) and uh > 0) else np.nan

    # 自动识别最大前锋–头部间距转折时刻 t_c 与 t_c*
    xis = np.array([r["front_xi_m"] for r in rows], dtype=float)
    if np.isfinite(xis).any():
        imax = int(np.nanargmax(xis))
        tc_row = rows[imax]
        summary = dict(
            case=cfg["name"],
            q0_m2_s=cfg["q0"],
            B0_m3_s3=B0,
            U_b_m_s=U_b,
            T_b_s=T_b,
            t_c_s=tc_row["time_s"],
            t_c_star=tc_row["t_star"],
            x_c_front_m=tc_row["front_x_m"],
            max_gap_xi_m=tc_row["front_xi_m"],
            max_gap_over_hin=tc_row["front_xi_over_hin"],
        )
    else:
        summary = dict(
            case=cfg["name"], q0_m2_s=cfg["q0"], B0_m3_s3=B0, U_b_m_s=U_b, T_b_s=T_b,
            t_c_s=np.nan, t_c_star=np.nan, x_c_front_m=np.nan, max_gap_xi_m=np.nan, max_gap_over_hin=np.nan,
        )

    print(
        f"[完成] {cfg['name']}: n={len(rows)}, U_b={U_b:.4f} m/s, T_b={T_b:.4f} s, "
        f"t_c={summary['t_c_s']:g} s -> t_c*={summary['t_c_star']:.2f}"
    )
    return rows, summary


# ==============================================================================
# 4. 统一风格多工况无量纲绘图函数（底部共享图例 + [45, 54] 转折带）
# ==============================================================================

def _add_crossover_band(ax):
    lo, hi = CROSSOVER_TSTAR_BAND
    ax.axvspan(lo, hi, color="#D6CFC7", alpha=0.45, zorder=0)


def _crossover_patch():
    lo, hi = CROSSOVER_TSTAR_BAND
    return Patch(facecolor="#D6CFC7", alpha=0.55, label=rf"Crossover band ($t^* \in [{lo:g}, {hi:g}]$)")


def _save_fig_with_bottom_legend(fig, handles, labels, stem, out_dir, ncol=3):
    out_dir = Path(out_dir)
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01),
        ncol=ncol, frameon=False, handlelength=2.2, columnspacing=1.5,
    )
    fig.tight_layout(rect=(0.0, 0.085, 1.0, 1.0))
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=EXPORT_DPI)
    print(f"图: {png_path}")
    if EXPORT_PDF:
        fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def _case_arrays(case_rows, key):
    return np.array([r[key] for r in case_rows], dtype=float)


def plot_fig4_2_front_dynamics(results, out_dir):
    """4.2 节无量纲前锋动力学双联图：(a) U_sf / U_head；(b) U_head / B_0^(1/3)。"""
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.2), sharex=True)
        for ax in axes:
            _add_crossover_band(ax)
            ax.grid(alpha=0.18)

        for cfg, rows, _ in results:
            ts = _case_arrays(rows, "t_star")
            style = dict(color=cfg["color"], marker=cfg["marker"], ls=cfg["ls"], lw=cfg["lw"], ms=4.3)
            axes[0].plot(ts, _case_arrays(rows, "U_sf_over_U_head"), label=cfg["label"], **style)
            axes[1].plot(ts, _case_arrays(rows, "U_head_over_Ub"), **style)

        axes[0].axhline(1.0, color="#333333", ls="--", lw=1.1)
        axes[0].set_ylabel(r"$U_{\mathrm{sf}} / U_{\mathrm{head}}$")
        axes[0].set_title("(a) Sheet-flow front to current-head speed ratio", loc="left")

        axes[1].set_xlabel(r"Dimensionless time $t^* = t B_0^{1/3} / h_{\mathrm{in}}$")
        axes[1].set_ylabel(r"$U_{\mathrm{head}} / B_0^{1/3}$")
        axes[1].set_title("(b) Normalized turbidity-current head speed", loc="left")

        handles, labels = axes[0].get_legend_handles_labels()
        cp = _crossover_patch()
        handles.append(cp)
        labels.append(cp.get_label())
        _save_fig_with_bottom_legend(fig, handles, labels, "fig4_2_dimensionless_front_dynamics", out_dir, ncol=3)


def plot_fig4_2_gap_and_sf_speed(results, out_dir):
    """4.2 节补充双联图：(a) 归一化前锋–头部间距 xi_3mm / h_in；(b) 无量纲层移前锋速度 U_sf / B_0^(1/3)。"""
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.2), sharex=True)
        for ax in axes:
            _add_crossover_band(ax)
            ax.grid(alpha=0.18)

        for cfg, rows, summary in results:
            ts = _case_arrays(rows, "t_star")
            style = dict(color=cfg["color"], marker=cfg["marker"], ls=cfg["ls"], lw=cfg["lw"], ms=4.3)
            axes[0].plot(ts, _case_arrays(rows, "front_xi_over_hin"), label=cfg["label"], **style)
            if np.isfinite(summary["t_c_star"]) and np.isfinite(summary["max_gap_over_hin"]):
                axes[0].scatter(
                    [summary["t_c_star"]], [summary["max_gap_over_hin"]],
                    s=70, facecolors="none", edgecolors="#B22222", linewidths=1.4, zorder=5,
                )
            axes[1].plot(ts, _case_arrays(rows, "U_sf_over_Ub"), **style)

        axes[0].set_ylabel(r"$\xi_{\mathrm{3mm}} / h_{\mathrm{in}}$")
        axes[0].set_ylim(bottom=0.0)
        axes[0].set_title("(a) Normalized front–head separation", loc="left")

        axes[1].set_xlabel(r"Dimensionless time $t^* = t B_0^{1/3} / h_{\mathrm{in}}$")
        axes[1].set_ylabel(r"$U_{\mathrm{sf}} / B_0^{1/3}$")
        axes[1].set_title(rf"(b) Normalized $\delta_{{\mathrm{{sf}}}} = {FRONT_LEVEL_MM:g}$ mm sheet-flow front speed", loc="left")

        handles, labels = axes[0].get_legend_handles_labels()
        cp = _crossover_patch()
        handles.append(cp)
        labels.append(cp.get_label())
        _save_fig_with_bottom_legend(fig, handles, labels, "fig4_2_dimensionless_gap_and_speeds", out_dir, ncol=3)


def plot_fig4_3_planA_stratification(results, out_dir):
    """4.3 节核心汇总图（Plan A + R_B，全流场无窗口，不切分头部/主体）：
      (a) 3 mm 前锋后方整体动态密度比 R_rho,bulk(t*)
      (b) 3 mm 前锋后方局地最小静浮力比 R_B,min(t*)
      (c) 致密层富集区归一化流向长度 L_{R_B < 0.3} / h_in vs. t*
    """
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.2), sharex=True)
        for ax in axes:
            _add_crossover_band(ax)
            ax.grid(alpha=0.18)

        for cfg, rows, _ in results:
            ts = _case_arrays(rows, "t_star")
            style = dict(color=cfg["color"], marker=cfg["marker"], ls=cfg["ls"], lw=cfg["lw"], ms=4.2)
            axes[0].plot(ts, _case_arrays(rows, "R_rho_bulk"), label=cfg["label"], **style)
            # axes[1].plot(ts, _case_arrays(rows, "R_B_min"), **style)
            axes[1].plot(ts, _case_arrays(rows, "L_RB_lt_03_over_hin"), **style)

        # 参考线
        l_rrho = axes[0].axhline(R_RHO_CRIT, color="#B22222", ls="--", lw=1.1, label=rf"$R_\rho = {R_RHO_CRIT:g}$")
        axes[0].set_ylabel(r"$R_{\rho,\mathrm{bulk}}$")
        axes[0].set_ylim(0.0, 0.50)
        # axes[0].set_title(
            # rf"(a) Overall density ratio behind the {FRONT_LEVEL_MM:g} mm front ($x \geq {INLET_EXCLUDE_X_M:g}$ m)",
            # loc="left",
        # )

        # l_rb5 = axes[1].axhline(R_B_CRIT, color="#B22222", ls="--", lw=1.1, label=rf"$R_B = {R_B_CRIT:g}$")
        # l_rb3 = axes[1].axhline(R_B_LOW, color="#C28B0B", ls="--", lw=1.1, label=rf"$R_B = {R_B_LOW:g}$")
        # axes[1].set_ylabel(r"$R_{B,\min}$")
        # axes[1].set_ylim(-0.04, 1.04)
        # axes[1].set_title(
        #     rf"(b) Minimum local buoyancy ratio behind the {FRONT_LEVEL_MM:g} mm front",
        #     loc="left",
        # )

        axes[1].set_xlabel(r"Dimensionless time $t^* = t B_0^{1/3} / h_{\mathrm{in}}$")
        axes[1].set_ylabel(r"$L_{R_B < 0.3} / h_{\mathrm{in}}$")
        axes[1].set_ylim(bottom=0.0)
        # axes[1].set_title(
        #     r"(c) Normalized streamwise extent of the basal-enriched zone ($R_B < 0.3$)",
        #     loc="left",
        # )

        # 底部统一图例
        handles, labels = axes[0].get_legend_handles_labels()
        # 移除 axes[0] 中的 R_rho 参考线后再按整齐顺序拼装
        case_handles = handles[:-1]
        case_labels = labels[:-1]
        cp = _crossover_patch()
        all_h = case_handles + [l_rrho,  cp]
        all_l = case_labels + [l_rrho.get_label(),cp.get_label()]
        _save_fig_with_bottom_legend(fig, all_h, all_l, "fig4_3_stratification_vs_tstar", out_dir, ncol=3)


def plot_fig4_3_extent_companion(results, out_dir):
    """4.3 节补充对照图：(a) 全流场整体静浮力比 R_B,bulk；(b) L_{R_B<0.5}/h_in；(c) L_{R_B<0.3}/h_in。"""
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(3, 1, figsize=(7.8, 8.4), sharex=True)
        for ax in axes:
            _add_crossover_band(ax)
            ax.grid(alpha=0.18)

        for cfg, rows, _ in results:
            ts = _case_arrays(rows, "t_star")
            style = dict(color=cfg["color"], marker=cfg["marker"], ls=cfg["ls"], lw=cfg["lw"], ms=4.2)
            axes[0].plot(ts, _case_arrays(rows, "R_B_bulk_full"), label=cfg["label"], **style)
            axes[1].plot(ts, _case_arrays(rows, "L_RB_lt_05_over_hin"), **style)
            axes[2].plot(ts, _case_arrays(rows, "L_RB_lt_03_over_hin"), **style)

        axes[0].axhline(R_B_CRIT, color="#B22222", ls="--", lw=1.1)
        axes[0].axhline(R_B_LOW, color="#C28B0B", ls="--", lw=1.1)
        axes[0].set_ylabel(r"$R_{B,\mathrm{bulk}}$")
        axes[0].set_ylim(0.0, 1.04)
        axes[0].set_title(rf"(a) Whole-current integral buoyancy ratio ($x \geq {INLET_EXCLUDE_X_M:g}$ m)", loc="left")

        axes[1].set_ylabel(r"$L_{R_B < 0.5} / h_{\mathrm{in}}$")
        axes[1].set_ylim(bottom=0.0)
        axes[1].set_title(r"(b) Streamwise extent with $R_B < 0.5$", loc="left")

        axes[2].set_xlabel(r"Dimensionless time $t^* = t B_0^{1/3} / h_{\mathrm{in}}$")
        axes[2].set_ylabel(r"$L_{R_B < 0.3} / h_{\mathrm{in}}$")
        axes[2].set_ylim(bottom=0.0)
        axes[2].set_title(r"(c) Streamwise extent with $R_B < 0.3$", loc="left")

        handles, labels = axes[0].get_legend_handles_labels()
        cp = _crossover_patch()
        handles.append(cp)
        labels.append(cp.get_label())
        _save_fig_with_bottom_legend(fig, handles, labels, "fig4_3_RB_extent_comparison_vs_tstar", out_dir, ncol=3)


def plot_fig4_4_flux_budget(results, out_dir):
    """4.4 节四工况全窗口双界面净供沙通量收支汇总图（不切分头部/主体）：
      (a) 床面净补给 Q_bed,net / q_norm
      (b) 跃层净补给 Q_int,net / q_norm
      (c) 总净垂向补给 Q_net / q_norm
    """
    keys = ("Q_bed_net_norm", "Q_int_net_norm", "Q_net_norm")
    win_txt = rf"$\xi \leq {FLUX_BUDGET_BEHIND_MAX_M:g}$ m"
    denom_tex = "q_0" if FLUX_NORM_MODE == "q0" else "q_{s,0}"
    scale, exp_tex = (1e2, r"\times 10^{-2}") if FLUX_NORM_MODE == "q0" else (1.0, "")

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(3, 1, figsize=(7.8, 8.4), sharex=True)
        for ax in axes:
            _add_crossover_band(ax)
            ax.axhline(0.0, color="#333333", lw=0.95)
            ax.grid(alpha=0.18)

        for cfg, rows, _ in results:
            ts = _case_arrays(rows, "t_star")
            style = dict(color=cfg["color"], marker=cfg["marker"], ls=cfg["ls"], lw=cfg["lw"], ms=4.2)
            for ax, key in zip(axes, keys):
                lbl = cfg["label"] if ax is axes[0] else None
                ax.plot(ts, _case_arrays(rows, key) * scale, label=lbl, **style)

        ylabels = (
            rf"$Q_{{\mathrm{{bed,net}}}} / {denom_tex}$",
            rf"$Q_{{\mathrm{{int,net}}}} / {denom_tex}$",
            rf"$Q_{{\mathrm{{net}}}} / {denom_tex}$",
        )
        titles = (
            rf"(a) Net bed-interface solid supply ({win_txt})",
            rf"(b) Net upper-interface solid supply ({win_txt})",
            rf"(c) Total net vertical solid supply into sheet-flow layer ({win_txt})",
        )
        for ax, yl, tt in zip(axes, ylabels, titles):
            ax.set_ylabel(yl)
            ax.set_title(tt, loc="left")
            if exp_tex:
                ax.text(0.0, 1.02, rf"${exp_tex}$", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=10.5, color="#333333")

        axes[2].set_xlabel(r"Dimensionless time $t^* = t B_0^{1/3} / h_{\mathrm{in}}$")
        handles, labels = axes[0].get_legend_handles_labels()
        cp = _crossover_patch()
        handles.append(cp)
        labels.append(cp.get_label())
        _save_fig_with_bottom_legend(fig, handles, labels, "fig4_4_flux_budget_vs_tstar", out_dir, ncol=3)


def write_csv(path, records):
    if not records:
        return
    fields = list(records[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval=np.nan)
        writer.writeheader()
        writer.writerows(records)
    print(f"表: {path}")


# ==============================================================================
# 5. 主入口
# ==============================================================================

def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    all_rows = []
    summaries = []
    for cfg in CASES:
        rows, summary = analyze_single_case(cfg)
        if rows:
            results.append((cfg, rows, summary))
            all_rows.extend(rows)
            summaries.append(summary)

    if not results:
        raise SystemExit("未加载到任何有效算例数据，请检查 CASES 中的 csv_dir 路径。")

    write_csv(out_dir / "multicase_dimensionless_timeseries.csv", all_rows)
    write_csv(out_dir / "multicase_crossover_summary.csv", summaries)

    plot_fig4_2_front_dynamics(results, out_dir)
    plot_fig4_2_gap_and_sf_speed(results, out_dir)
    plot_fig4_3_planA_stratification(results, out_dir)
    plot_fig4_3_extent_companion(results, out_dir)
    plot_fig4_4_flux_budget(results, out_dir)
    print(f"全部多工况无量纲汇总图与 CSV 已输出至: {out_dir}")


if __name__ == "__main__":
    main()