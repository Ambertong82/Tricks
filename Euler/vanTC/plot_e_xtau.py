#!/usr/bin/env python3
"""复现 alpha_s=0.08 / 0.57 流向速度与 tau 切向剪应力对比图，并计算基于 x_tau 分区的 e 体积通量。

提取方式、列名读取与时间识别严格仿照 station_sheet_front_flow.py：
- 仅依赖标准库 + numpy + matplotlib（无需 pandas）
- 通过文件名正则 _t<time>.csv 自动识别并排序逐时刻 CSV
- 沿 x_m 排序，提取 ux_m_s_a008、ux_m_s_a057、tau_f_tangent_Pa_a008、e_m_s_a008、e_m_s_a057
- 不跨 NaN 缺口识别 x > INLET_X_MIN_M 的连续负剪应力段，并按宽度与幅值阈值过滤毛刺确定首个过零点 x_tau
- 以 x_tau 为界划分为上游区 R1 (x < x_tau) 与下游区 R2 (x_tau <= x <= x_head)，
  严格不跨 NaN 缺口且在零点处线性拆分正负面积，积分计算 Q_E、Q_D 与 Q_net = Q_E - Q_D
- 输出：
  1) 原速度-剪应力对比图
  2) 逐时刻 x_tau 与分区体积通量汇总 CSV
  3) 2x2 分区体积通量演化图
  4) (x, t) 时空分布云图（叠加 x_tau(t) 与 x_head(t)）

运行示例：
  python3 plot_vel_tau_comparison.py
  python3 plot_vel_tau_comparison.py --input-dir /path/to/csv --time-min 2 --time-max 38
  python3 plot_vel_tau_comparison.py --input-dir /path/to/csv --time-min 2 --time-max 38 --skip-vel-tau
  python3 plot_vel_tau_comparison.py --input-dir /path/to/csv --tau-col tau_f_xy_Pa_a008
"""
import argparse
import csv
import glob
import math
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


# ---- 配置区（仿照原脚本顶部风格，可直接修改或通过命令行覆盖） ----
output_dir = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3116"
CSV_PATTERN = "e_comparison_t*.csv"
TIME_MIN, TIME_MAX = 2, 34
PLOT_TIME_STEP = 2.0  # None 或 0 表示不按步长过滤，绘制范围内全部帧

X_COLUMN = "x_m"
U008_COLUMN = "ux_m_s_a008"
U057_COLUMN = "ux_m_s_a057"
TAU_COLUMN = "tau_f_tangent_Pa_a008"
E008_COLUMN = "e_m_s_a008"
E057_COLUMN = "e_m_s_a057"
ALPHA_008 = 0.08
ALPHA_057 = 0.57

# x_tau 识别参数：排除入口区并过滤微小负值毛刺
INLET_X_MIN_M = 0.05     # 识别主体负剪应力段及首个过零点 x_tau 时排除入口区
MIN_NEG_WIDTH_M = 0.015  # 判定为物理负剪应力段的最小连续宽度 (m)
MIN_NEG_TAU_PA = -0.003  # 判定为物理负剪应力段的最小负峰幅值 (Pa)

VELOCITY_YLIM = (-0.035, 0.18)
TAU_YLIM = (-0.075, 0.22)
OUTPUT_PNG = "vel_008_057_vs_tau_t8_18.png"
OUTPUT_FLUX_CSV = "xtau_e_flux_summary.csv"
OUTPUT_FLUX_PNG = "e_flux_vs_xtau.png"
OUTPUT_HEATMAP_PNG = "e_xt_heatmap.png"

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.titlesize": 15,
    "axes.unicode_minus": False,
    "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
})


# ---- CSV 识别与读取（与原脚本保持一致） ----
def time_from_filename(path):
    match = re.search(r"_t([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\.csv$", Path(path).name)
    if match is None:
        raise ValueError(f"文件名里没有时间: {path}")
    return float(match.group(1))


def on_time_grid(t, step=PLOT_TIME_STEP):
    return not step or abs(t / step - round(t / step)) < 1e-6


def read_csv_table(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [name.strip() for name in next(reader)]
    if len(set(header)) != len(header):
        raise ValueError(f"重复列名: {path}")
    data = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2, encoding="utf-8-sig")
    if data.size == 0:
        return header, np.empty((0, len(header)))
    if data.shape[1] != len(header):
        raise ValueError(f"表头与数据列数不一致: {path}")
    return header, data


def load_tables(directory, time_min=TIME_MIN, time_max=TIME_MAX, time_step=PLOT_TIME_STEP):
    paths = []
    for p in glob.glob(os.path.join(directory, CSV_PATTERN)):
        try:
            t = time_from_filename(p)
        except ValueError:
            continue  # 跳过非逐时刻 CSV
        if time_min <= t <= time_max and on_time_grid(t, time_step):
            paths.append(p)
    paths.sort(key=time_from_filename)
    tables = [(p, *read_csv_table(p)) for p in paths]
    tables = [table for table in tables if len(table[2])]
    return tables, np.array([time_from_filename(p) for p, _, _ in tables], dtype=float)


def col(table, name):
    _, header, data = table
    return data[:, header.index(name)] if name in header else np.full(len(data), np.nan)


def front_head_x(table):
    head = col(table, "head_x_m")
    if not np.isfinite(head).any():
        head = col(table, "x_m") + col(table, "distance_behind_head_m")
    finite = head[np.isfinite(head)]
    if finite.size:
        return float(np.median(finite))
    x = col(table, X_COLUMN)
    finite_x = x[np.isfinite(x)]
    return float(np.max(finite_x)) if finite_x.size else np.nan


# ---- 负剪应力区间与首个物理过零点 x_tau 识别（不跨 NaN 缺口） ----
def negative_tau_runs(x, values, inlet_x_min=INLET_X_MIN_M):
    """识别所有左边界位于 x > inlet_x_min 的连续负剪应力段。

    返回列表元素为 (left_m, right_m, width_m, min_tau_Pa)。
    """
    x = np.asarray(x, dtype=float)
    values = np.asarray(values, dtype=float)
    neg = np.isfinite(x) & np.isfinite(values) & (values <= 0.0)
    starts = np.flatnonzero(neg & ~np.r_[False, neg[:-1]])
    ends = np.flatnonzero(neg & ~np.r_[neg[1:], False])
    runs = []
    for i, j in zip(starts, ends):
        if i == 0 or not (np.isfinite(values[i - 1]) and np.isfinite(x[i - 1])) or values[i - 1] <= 0.0:
            left = float(x[i])
        else:
            left = float(x[i - 1] + values[i - 1] / (values[i - 1] - values[i]) * (x[i] - x[i - 1]))
        if j == len(x) - 1 or not (np.isfinite(values[j + 1]) and np.isfinite(x[j + 1])) or values[j + 1] <= 0.0:
            right = float(x[j])
        else:
            right = float(x[j] - values[j] * (x[j + 1] - x[j]) / (values[j + 1] - values[j]))
        if left > inlet_x_min:
            min_tau = float(np.nanmin(values[i : j + 1]))
            runs.append((left, right, max(0.0, right - left), min_tau))
    return runs


def find_first_x_tau(x, values, inlet_x_min=INLET_X_MIN_M,
                     min_width=MIN_NEG_WIDTH_M, min_neg_tau=MIN_NEG_TAU_PA):
    """在 x > inlet_x_min 内寻找首个满足宽度和负峰阈值的物理过零点 x_tau。

    若所有负段均未达阈值，则回退至首个负段左边界；无负段时返回 (np.nan, [])。
    """
    runs = negative_tau_runs(x, values, inlet_x_min=inlet_x_min)
    if not runs:
        return np.nan, runs
    for left, right, width, min_tau in runs:
        if width >= min_width and min_tau <= min_neg_tau:
            return left, runs
    return runs[0][0], runs


# ---- 严格不跨 NaN 缺口的 e 正负分段积分（等价于沿斜面弧长积分） ----
def integrate_signed_e_strict(x, e, alpha):
    """严格对 e(x) 做正/负分段梯形积分，跳过 NaN 缺口并在零点处线性拆分。

    因为 ds = sqrt(1 + eta_x^2) dx，对原始 e = e_normal * sqrt(1 + eta_x^2) 直接沿 x 积分，
    乘以 alpha 后即为严格的斜面体积穿越通量 (m^2/s)。

    返回 (Q_E, Q_D, Q_net)，其中 Q_E >= 0（向上卷吸/侵蚀），Q_D >= 0（向下沉降/淤积），
    Q_net = Q_E - Q_D。
    """
    x = np.asarray(x, dtype=float)
    e = np.asarray(e, dtype=float)
    valid = np.isfinite(x) & np.isfinite(e)
    pos = 0.0
    neg = 0.0
    for i in range(len(x) - 1):
        if not (valid[i] and valid[i + 1]):
            continue
        dx = x[i + 1] - x[i]
        if dx <= 0.0:
            continue
        e0, e1 = e[i], e[i + 1]
        if e0 * e1 < 0.0:
            f = abs(e0) / (abs(e0) + abs(e1))
            if e0 > 0.0:
                pos += e0 * dx * f * 0.5
                neg += -e1 * dx * (1.0 - f) * 0.5
            else:
                neg += -e0 * dx * f * 0.5
                pos += e1 * dx * (1.0 - f) * 0.5
        else:
            avg = (e0 + e1) * dx * 0.5
            if avg >= 0.0:
                pos += avg
            else:
                neg -= avg
    return float(alpha * pos), float(alpha * neg), float(alpha * (pos - neg))


def _pos_fraction_pct(arr):
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite > 0.0) * 100.0) if finite.size else np.nan


def _valid_coverage(arr):
    return float(np.mean(np.isfinite(arr))) if len(arr) else 0.0


def compute_xtau_e_flux_summary(tables, times, *, tau_col=TAU_COLUMN,
                                inlet_x_min=INLET_X_MIN_M,
                                min_width=MIN_NEG_WIDTH_M,
                                min_neg_tau=MIN_NEG_TAU_PA):
    """逐时刻提取 x_tau，并计算 R1 (x < x_tau) 与 R2 (x_tau <= x <= x_head) 的 e 积分通量。"""
    records = []
    frames = []
    for t, table in zip(times, tables):
        x = col(table, X_COLUMN)
        u08 = col(table, U008_COLUMN)
        u57 = col(table, U057_COLUMN)
        tau = col(table, tau_col)
        e08 = col(table, E008_COLUMN)
        e57 = col(table, E057_COLUMN)

        valid_x = np.isfinite(x)
        order = np.argsort(x[valid_x], kind="stable")
        x = x[valid_x][order]
        u08 = u08[valid_x][order]
        u57 = u57[valid_x][order]
        tau = tau[valid_x][order]
        e08 = e08[valid_x][order]
        e57 = e57[valid_x][order]

        head_x = front_head_x(table)
        x_tau, runs = find_first_x_tau(
            x, tau, inlet_x_min=inlet_x_min, min_width=min_width, min_neg_tau=min_neg_tau
        )

        # 仅统计头部及后方区域 x <= head_x
        behind = (x <= head_x) if np.isfinite(head_x) else np.ones_like(x, dtype=bool)
        xh, e08_h, e57_h = x[behind], e08[behind], e57[behind]

        if np.isfinite(x_tau):
            m1 = xh < x_tau
            m2 = xh >= x_tau
        else:
            m1 = np.ones_like(xh, dtype=bool)
            m2 = np.zeros_like(xh, dtype=bool)

        qE08_r1, qD08_r1, qN08_r1 = integrate_signed_e_strict(xh[m1], e08_h[m1], ALPHA_008)
        qE08_r2, qD08_r2, qN08_r2 = integrate_signed_e_strict(xh[m2], e08_h[m2], ALPHA_008)
        qE57_r1, qD57_r1, qN57_r1 = integrate_signed_e_strict(xh[m1], e57_h[m1], ALPHA_057)
        qE57_r2, qD57_r2, qN57_r2 = integrate_signed_e_strict(xh[m2], e57_h[m2], ALPHA_057)

        rec = {
            "t_s": float(t),
            "x_tau_m": float(x_tau),
            "head_x_m": float(head_x),
            "L_r2_m": float(head_x - x_tau) if (np.isfinite(head_x) and np.isfinite(x_tau)) else np.nan,
            "Q_E_a008_r1_m2_s": qE08_r1,
            "Q_D_a008_r1_m2_s": qD08_r1,
            "Q_net_a008_r1_m2_s": qN08_r1,
            "Q_E_a008_r2_m2_s": qE08_r2,
            "Q_D_a008_r2_m2_s": qD08_r2,
            "Q_net_a008_r2_m2_s": qN08_r2,
            "Q_E_a057_r1_m2_s": qE57_r1,
            "Q_D_a057_r1_m2_s": qD57_r1,
            "Q_net_a057_r1_m2_s": qN57_r1,
            "Q_E_a057_r2_m2_s": qE57_r2,
            "Q_D_a057_r2_m2_s": qD57_r2,
            "Q_net_a057_r2_m2_s": qN57_r2,
            "pos_frac_a008_r1_pct": _pos_fraction_pct(e08_h[m1]),
            "pos_frac_a008_r2_pct": _pos_fraction_pct(e08_h[m2]),
            "pos_frac_a057_r1_pct": _pos_fraction_pct(e57_h[m1]),
            "pos_frac_a057_r2_pct": _pos_fraction_pct(e57_h[m2]),
            "valid_cov_a057_r1": _valid_coverage(e57_h[m1]),
            "valid_cov_a057_r2": _valid_coverage(e57_h[m2]),
        }
        records.append(rec)
        frames.append({
            "t": float(t), "x": x, "u08": u08, "u57": u57, "tau": tau,
            "e08": e08, "e57": e57, "head_x": float(head_x),
            "x_tau": float(x_tau), "runs": runs,
        })
    return records, frames


def save_summary_csv(records, filename, directory=None):
    if not records:
        return None
    path = Path(filename)
    if not path.is_absolute():
        path = Path(directory or output_dir) / path
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"表: {path}")
    return path


def save_plot(fig, filename, directory=None):
    path = Path(filename)
    if not path.is_absolute():
        path = Path(directory or output_dir) / path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"图: {path}")
    return path


# ---- 图 1：原有速度-剪应力对比图 ----
def plot_vel_vs_tau(frames, directory, *, tau_col=TAU_COLUMN,
                    inlet_x_min=INLET_X_MIN_M, out_png=OUTPUT_PNG):
    n_frames = len(frames)
    if n_frames == 0:
        raise SystemExit("没有可绘制的时间帧")

    ncols = 1 if n_frames == 1 else 2
    nrows = math.ceil(n_frames / ncols)
    fig_w = 7.6 if ncols == 1 else 14.5
    fig_h = max(4.8, 4.35 * nrows)

    fig = plt.figure(figsize=(fig_w, fig_h))
    top_margin = 0.87 if nrows == 1 else (0.90 if nrows == 2 else 0.91)
    outer = gridspec.GridSpec(
        nrows, ncols, wspace=0.16, hspace=0.26,
        top=top_margin, bottom=0.055, left=0.06, right=0.98
    )

    tau_math = r"\tau_{f,\parallel}" if "tangent" in tau_col else r"\tau_{f,xy}"

    for idx, fr in enumerate(frames):
        t = fr["t"]
        x, u08, u57, tau = fr["x"], fr["u08"], fr["u57"], fr["tau"]
        head_x, x_tau, runs = fr["head_x"], fr["x_tau"], fr["runs"]
        print(f"t={t:g} s: head_x={head_x:.4f} m, x_tau={x_tau:.4f} m, neg_runs={len(runs)}")

        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[idx], height_ratios=[1.0, 1.0], hspace=0.07
        )
        ax_u = fig.add_subplot(inner[0])
        ax_t = fig.add_subplot(inner[1], sharex=ax_u)

        for l_r, r_r, _, _ in runs:
            ax_u.axvspan(l_r, r_r, color="#3498db", alpha=0.12)
            ax_t.axvspan(l_r, r_r, color="#3498db", alpha=0.12)

        ax_u.axhline(0.0, color="gray", lw=0.7, ls=":")
        ax_u.plot(x, u08, color="#0e7c7b", lw=1.9)
        ax_u.plot(x, u57, color="#d35400", lw=1.9)
        if np.isfinite(x_tau):
            ax_u.axvline(x_tau, color="#c0392b", ls="--", lw=1.0, alpha=0.8)

        ax_u.set_ylim(*VELOCITY_YLIM)
        ax_u.set_ylabel(r"$U_{s,x}$ (m/s)")
        ax_u.grid(True, alpha=0.28)
        title_str = (f"$t = {t:g}\\,$s  ($x_\\tau = {x_tau:.4f}\\,$m)"
                     if np.isfinite(x_tau) else f"$t = {t:g}\\,$s  (no $x_\\tau$)")
        ax_u.set_title(title_str, fontweight="bold")
        plt.setp(ax_u.get_xticklabels(), visible=False)

        ax_t.axhline(0.0, color="gray", lw=0.9)
        ax_t.plot(x, tau, color="#1f77b4", lw=1.9)
        if np.isfinite(x_tau):
            ax_t.axvline(x_tau, color="#c0392b", ls="--", lw=1.0, alpha=0.8)
            ax_t.scatter([x_tau], [0.0], color="#c0392b", s=36, zorder=6)

        ax_t.set_ylim(*TAU_YLIM)
        xmax = head_x * 1.02 if np.isfinite(head_x) else float(np.nanmax(x)) * 1.02
        ax_t.set_xlim(0.0, xmax)
        ax_t.set_ylabel(f"${tau_math}$ (Pa)")
        ax_t.grid(True, alpha=0.28)
        if idx >= n_frames - ncols:
            ax_t.set_xlabel("x (m)")

    legend_elems = [
        Line2D([0], [0], color="#0e7c7b", lw=2.0, label=r"$U_{s,x}\ (\alpha_s=0.08)$"),
        Line2D([0], [0], color="#d35400", lw=2.0, label=r"$U_{s,x}\ (\alpha_s=0.57)$"),
        Line2D([0], [0], color="#1f77b4", lw=2.0, label=f"${tau_math}\\ (\\alpha_s=0.08)$"),
        Line2D([0], [0], color="#c0392b", lw=1.2, ls="--", marker="o", ms=4.5,
               label=f"First ${tau_math}=0$ ($x_\\tau$)"),
        Patch(facecolor="#3498db", alpha=0.16,
              label=f"${tau_math} < 0$ ($x > {inlet_x_min:g}\\,$m)"),
    ]
    legend_y = 0.945 if nrows == 1 else (0.955 if nrows == 2 else 0.962)
    fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.52, legend_y),
               ncol=5 if ncols == 2 else 3, frameon=True)
    t_lo, t_hi = frames[0]["t"], frames[-1]["t"]
    fig.suptitle(
        f"$U_{{s,x}}$ ($\\alpha_s = 0.08,\\ 0.57$) vs. ${tau_math}$ ($\\alpha_s = 0.08$), "
        f"$t = {t_lo:g}$–${t_hi:g}\\,$s",
        fontweight="bold", y=0.99
    )
    return save_plot(fig, out_png, directory)


# ---- 图 2：2x2 分区体积通量演化图 ----
def plot_e_flux_vs_xtau(records, directory, *, out_png=OUTPUT_FLUX_PNG):
    t = np.array([r["t_s"] for r in records], dtype=float)
    qN08_r1 = np.array([r["Q_net_a008_r1_m2_s"] for r in records], dtype=float) * 1e4
    qN08_r2 = np.array([r["Q_net_a008_r2_m2_s"] for r in records], dtype=float) * 1e4
    qE08_r2 = np.array([r["Q_E_a008_r2_m2_s"] for r in records], dtype=float) * 1e4
    qD08_r2 = np.array([r["Q_D_a008_r2_m2_s"] for r in records], dtype=float) * 1e4

    qN57_r1 = np.array([r["Q_net_a057_r1_m2_s"] for r in records], dtype=float) * 1e4
    qN57_r2 = np.array([r["Q_net_a057_r2_m2_s"] for r in records], dtype=float) * 1e4
    qE57_r2 = np.array([r["Q_E_a057_r2_m2_s"] for r in records], dtype=float) * 1e4
    qD57_r2 = np.array([r["Q_D_a057_r2_m2_s"] for r in records], dtype=float) * 1e4
    cov57 = np.minimum(
        np.array([r["valid_cov_a057_r1"] for r in records], dtype=float),
        np.array([r["valid_cov_a057_r2"] for r in records], dtype=float),
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))

    # (a) a008 Net flux in R1 vs R2
    ax = axes[0, 0]
    ax.plot(t, qN08_r1, "o-", color="#1f77b4", lw=2.0, ms=5.5, label=r"R1: $x < x_\tau$ ($\tau_f > 0$)")
    ax.plot(t, qN08_r2, "s-", color="#d62728", lw=2.0, ms=5.5, label=r"R2: $x_\tau \leq x \leq x_{\mathrm{head}}$")
    ax.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax.set_title(r"(a) $\alpha_s = 0.08$ Net Crossing Flux $Q_{\mathrm{net}} = 0.08\int e\,\mathrm{d}x$", fontweight="bold")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Volume Flux ($10^{-4}\ \mathrm{m^2/s}$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(alpha=0.3)

    # (b) a057 Net flux in R1 vs R2（区分完整密床与局部缺失时刻）
    ax = axes[0, 1]
    full_mask = cov57 >= 0.90
    ax.plot(t, qN57_r1, "--", color="#1f77b4", lw=1.4, alpha=0.65)
    ax.plot(t, qN57_r2, "--", color="#d62728", lw=1.4, alpha=0.65)
    ax.plot(t[full_mask], qN57_r1[full_mask], "o-", color="#1f77b4", lw=2.0, ms=5.5, label=r"R1: $x < x_\tau$")
    ax.plot(t[full_mask], qN57_r2[full_mask], "s-", color="#d62728", lw=2.0, ms=5.5, label=r"R2: $x_\tau \leq x \leq x_{\mathrm{head}}$")
    if (~full_mask).any():
        ax.plot(t[~full_mask], qN57_r1[~full_mask], "o", color="#1f77b4", ms=5.5, mfc="white")
        ax.plot(t[~full_mask], qN57_r2[~full_mask], "s", color="#d62728", ms=5.5, mfc="white",
                label="Partial bed (<90% valid, NaN-skipped)")
    ax.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax.set_title(r"(b) $\alpha_s = 0.57$ Dense-Bed Net Erosion Flux $Q_{\mathrm{net}} = 0.57\int e\,\mathrm{d}x$", fontweight="bold")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Volume Flux ($10^{-4}\ \mathrm{m^2/s}$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5)
    ax.grid(alpha=0.3)

    # (c) a008 Q_E vs Q_D in R2
    ax = axes[1, 0]
    ax.plot(t, qE08_r2, "^-", color="#d62728", lw=2.0, ms=5.5, label=r"$Q_E$ (Entrainment, $e>0$)")
    ax.plot(t, qD08_r2, "v-", color="#2ca02c", lw=2.0, ms=5.5, label=r"$Q_D$ (Deposition, $e<0$)")
    ax.fill_between(t, qD08_r2, qE08_r2, where=(qE08_r2 >= qD08_r2), interpolate=True,
                    color="#d62728", alpha=0.13, label="Net Entrainment")
    ax.fill_between(t, qD08_r2, qE08_r2, where=(qE08_r2 < qD08_r2), interpolate=True,
                    color="#2ca02c", alpha=0.13, label="Net Deposition")
    ax.set_title(r"(c) $\alpha_s = 0.08$ in R2 ($x_\tau \leq x \leq x_{\mathrm{head}}$): $Q_E$ vs $Q_D$", fontweight="bold")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Volume Flux ($10^{-4}\ \mathrm{m^2/s}$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left", fontsize=9.5)
    ax.grid(alpha=0.3)

    # (d) a057 Q_E vs Q_D in R2
    ax = axes[1, 1]
    ax.plot(t, qE57_r2, "--", color="#d62728", lw=1.4, alpha=0.65)
    ax.plot(t, qD57_r2, "--", color="#2ca02c", lw=1.4, alpha=0.65)
    ax.plot(t[full_mask], qE57_r2[full_mask], "^-", color="#d62728", lw=2.0, ms=5.5, label=r"$Q_E$ (Bed Erosion, $e>0$)")
    ax.plot(t[full_mask], qD57_r2[full_mask], "v-", color="#2ca02c", lw=2.0, ms=5.5, label=r"$Q_D$ (Bed Deposition, $e<0$)")
    if (~full_mask).any():
        ax.plot(t[~full_mask], qE57_r2[~full_mask], "^", color="#d62728", ms=5.5, mfc="white")
        ax.plot(t[~full_mask], qD57_r2[~full_mask], "v", color="#2ca02c", ms=5.5, mfc="white")
    ax.fill_between(t[full_mask], qD57_r2[full_mask], qE57_r2[full_mask],
                    where=(qE57_r2[full_mask] >= qD57_r2[full_mask]), interpolate=True,
                    color="#d62728", alpha=0.13, label="Net Erosion")
    ax.fill_between(t[full_mask], qD57_r2[full_mask], qE57_r2[full_mask],
                    where=(qE57_r2[full_mask] < qD57_r2[full_mask]), interpolate=True,
                    color="#2ca02c", alpha=0.13, label="Net Deposition")
    ax.set_title(r"(d) $\alpha_s = 0.57$ in R2 ($x_\tau \leq x \leq x_{\mathrm{head}}$): $Q_E$ vs $Q_D$", fontweight="bold")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Volume Flux ($10^{-4}\ \mathrm{m^2/s}$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left", fontsize=9.5)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    return save_plot(fig, out_png, directory)


# ---- 图 3：(x, t) 时空分布云图（叠加 x_tau 与 x_head 轨迹） ----
def plot_e_xt_heatmap(frames, directory, *, out_png=OUTPUT_HEATMAP_PNG):
    if len(frames) < 2:
        print("时间帧少于 2 帧，跳过时空云图绘制。")
        return None

    t_vals = np.array([fr["t"] for fr in frames], dtype=float)
    x_tau_vals = np.array([fr["x_tau"] for fr in frames], dtype=float)
    x_head_vals = np.array([fr["head_x"] for fr in frames], dtype=float)

    x_min_all = min(float(np.nanmin(fr["x"])) for fr in frames if len(fr["x"]))
    x_max_all = float(np.nanmax(x_head_vals)) if np.isfinite(x_head_vals).any() else max(
        float(np.nanmax(fr["x"])) for fr in frames if len(fr["x"])
    )
    dx_candidates = [float(np.median(np.diff(fr["x"]))) for fr in frames if len(fr["x"]) > 1]
    dx_grid = float(np.median(dx_candidates)) if dx_candidates else 0.005

    x_grid = np.arange(x_min_all, x_max_all + dx_grid * 1.5, dx_grid)
    E08_mat = np.full((len(t_vals), len(x_grid)), np.nan)
    E57_mat = np.full((len(t_vals), len(x_grid)), np.nan)

    for idx_t, fr in enumerate(frames):
        x, e08, e57, xh = fr["x"], fr["e08"], fr["e57"], fr["head_x"]
        mask = (x <= xh) if np.isfinite(xh) else np.ones_like(x, dtype=bool)
        j_idx = np.round((x[mask] - x_grid[0]) / dx_grid).astype(int)
        valid_j = (j_idx >= 0) & (j_idx < len(x_grid))
        E08_mat[idx_t, j_idx[valid_j]] = e08[mask][valid_j] * 1e3  # mm/s
        E57_mat[idx_t, j_idx[valid_j]] = e57[mask][valid_j] * 1e3  # mm/s

    x_edges = np.concatenate(([x_grid[0] - dx_grid * 0.5], x_grid + dx_grid * 0.5))
    dt_mid = np.diff(t_vals) * 0.5
    t_edges = np.concatenate((
        [t_vals[0] - dt_mid[0]],
        t_vals[:-1] + dt_mid,
        [t_vals[-1] + dt_mid[-1]],
    ))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#f2f2f2")

    pcm1 = ax1.pcolormesh(x_edges, t_edges, E08_mat, cmap=cmap,
                          norm=TwoSlopeNorm(vmin=-12.0, vcenter=0.0, vmax=12.0), shading="flat")
    ax1.plot(x_tau_vals, t_vals, "k-", lw=2.4, label=r"$x_\tau(t)$ ($\tau_f=0$ crossing)")
    ax1.plot(x_head_vals, t_vals, color="#2c3e50", ls="--", lw=2.0, label=r"$x_{\mathrm{head}}(t)$")
    ax1.set_title(r"(a) $\alpha_s = 0.08$ Interface Crossing Velocity $e_{0.08}$ (mm/s)", fontweight="bold")
    ax1.set_xlabel("Streamwise distance $x$ (m)")
    ax1.set_ylabel("Time $t$ (s)")
    ax1.set_xlim(0.0, x_max_all + 0.1)
    ax1.set_ylim(t_edges[0], t_edges[-1])
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    cb1 = fig.colorbar(pcm1, ax=ax1, extend="both", pad=0.02)
    cb1.set_label(r"$e_{0.08}$ (mm/s)  [Red: Entrainment $>0$, Blue: Deposition $<0$]")

    pcm2 = ax2.pcolormesh(x_edges, t_edges, E57_mat, cmap=cmap,
                          norm=TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0), shading="flat")
    ax2.plot(x_tau_vals, t_vals, "k-", lw=2.4, label=r"$x_\tau(t)$ ($\tau_f=0$ crossing)")
    ax2.plot(x_head_vals, t_vals, color="#2c3e50", ls="--", lw=2.0, label=r"$x_{\mathrm{head}}(t)$")
    ax2.set_title(r"(b) $\alpha_s = 0.57$ Dense-Bed Crossing Velocity $e_{0.57}$ (mm/s)", fontweight="bold")
    ax2.set_xlabel("Streamwise distance $x$ (m)")
    ax2.set_xlim(0.0, x_max_all + 0.1)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    cb2 = fig.colorbar(pcm2, ax=ax2, extend="both", pad=0.02)
    cb2.set_label(r"$e_{0.57}$ (mm/s)  [Red: Erosion $>0$, Blue: Deposition $<0$]")

    fig.tight_layout()
    return save_plot(fig, out_png, directory)


def main():
    global output_dir, TIME_MIN, TIME_MAX, PLOT_TIME_STEP, TAU_COLUMN
    global INLET_X_MIN_M, MIN_NEG_WIDTH_M, MIN_NEG_TAU_PA
    global OUTPUT_PNG, OUTPUT_FLUX_CSV, OUTPUT_FLUX_PNG, OUTPUT_HEATMAP_PNG

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-dir", help="输入 CSV 目录（默认使用顶部 output_dir）")
    parser.add_argument("--time-min", type=float, help="起始显示时间 (s)，默认 8")
    parser.add_argument("--time-max", type=float, help="结束显示时间 (s)，默认 18")
    parser.add_argument("--time-step", type=float, help="抽帧时间步长 (s)，默认 2；设为 0 则不过滤")
    parser.add_argument("--tau-col", help="剪应力列名，默认 tau_f_tangent_Pa_a008")
    parser.add_argument("--inlet-x-min", type=float, help="排除入口区的 x 下限 (m)，默认 0.05")
    parser.add_argument("--min-neg-width", type=float, help="x_tau 识别的最小负段宽度 (m)，默认 0.015")
    parser.add_argument("--min-neg-tau", type=float, help="x_tau 识别的最小负剪应力峰值 (Pa)，默认 -0.003")
    parser.add_argument("--output", help="速度-剪应力对比图文件名或完整路径")
    parser.add_argument("--flux-csv", help="分区通量汇总 CSV 文件名或完整路径")
    parser.add_argument("--flux-png", help="2x2 分区通量演化图文件名或完整路径")
    parser.add_argument("--heatmap-png", help="时空 (x, t) 云图文件名或完整路径")
    parser.add_argument("--skip-vel-tau", action="store_true", help="跳过原有速度-剪应力多帧对比图")
    parser.add_argument("--skip-flux", action="store_true", help="跳过 x_tau 分区 e 积分汇总与出图")
    args = parser.parse_args()

    if args.input_dir:
        output_dir = args.input_dir
    if args.time_min is not None:
        TIME_MIN = args.time_min
    if args.time_max is not None:
        TIME_MAX = args.time_max
    if args.time_step is not None:
        PLOT_TIME_STEP = args.time_step
    if args.tau_col:
        TAU_COLUMN = args.tau_col
    if args.inlet_x_min is not None:
        INLET_X_MIN_M = args.inlet_x_min
    if args.min_neg_width is not None:
        MIN_NEG_WIDTH_M = args.min_neg_width
    if args.min_neg_tau is not None:
        MIN_NEG_TAU_PA = args.min_neg_tau
    if args.output:
        OUTPUT_PNG = args.output
    elif args.time_min is not None or args.time_max is not None:
        OUTPUT_PNG = f"vel_008_057_vs_tau_t{TIME_MIN:g}_{TIME_MAX:g}.png"
    if args.flux_csv:
        OUTPUT_FLUX_CSV = args.flux_csv
    if args.flux_png:
        OUTPUT_FLUX_PNG = args.flux_png
    if args.heatmap_png:
        OUTPUT_HEATMAP_PNG = args.heatmap_png

    if TIME_MIN > TIME_MAX:
        raise SystemExit("TIME_MIN 不能大于 TIME_MAX")

    tables, times = load_tables(output_dir, TIME_MIN, TIME_MAX, PLOT_TIME_STEP)
    if not tables:
        raise SystemExit(f"{output_dir} 里没有 {TIME_MIN:g}-{TIME_MAX:g} s 的 {CSV_PATTERN}")

    records, frames = compute_xtau_e_flux_summary(
        tables, times,
        tau_col=TAU_COLUMN,
        inlet_x_min=INLET_X_MIN_M,
        min_width=MIN_NEG_WIDTH_M,
        min_neg_tau=MIN_NEG_TAU_PA,
    )

    if not args.skip_vel_tau:
        plot_vel_vs_tau(
            frames, output_dir,
            tau_col=TAU_COLUMN, inlet_x_min=INLET_X_MIN_M, out_png=OUTPUT_PNG
        )

    if not args.skip_flux:
        save_summary_csv(records, OUTPUT_FLUX_CSV, output_dir)
        plot_e_flux_vs_xtau(records, output_dir, out_png=OUTPUT_FLUX_PNG)
        plot_e_xt_heatmap(frames, output_dir, out_png=OUTPUT_HEATMAP_PNG)


if __name__ == "__main__":
    main()