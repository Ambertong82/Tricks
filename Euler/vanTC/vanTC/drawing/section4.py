#!/usr/bin/env python3
"""Section 4.4 专用绘图脚本：层内浓度/厚度结构 + 雷诺输运控制体收支 + 沿程累积空间解剖。

配套输入：由 sedfoam_post/main.py 生成的 e_comparison_t*.csv 与 control_volume_solid_budget.csv。
用法示例：
  python3 plot_sec44_structure_budget.py
  python3 plot_sec44_structure_budget.py --input-dir /path/to/output_dir --qs0 1.50
  python3 plot_sec44_structure_budget.py --budget-tmids 9 13 15 23
"""

import argparse
import csv
import glob
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

# ==============================================================================
# 配置区（日常只需修改此处或用命令行覆盖）
# ==============================================================================
INPUT_DIR = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3118"
CSV_PATTERN = "e_comparison_t*.csv"
TIME_MIN, TIME_MAX = 2.0, 30.0          # 严格限定在动床未触底窗口 t <= 30 s

# 前锋追踪口径（与 4.2–4.3 节严格一致）
BAND_COLUMN = "band_thickness_zero_vel_m"
FRONT_LEVELS_MM = (2.5, 3.0, 5.0)
FRONT_EDGE_LEVEL_MM = 3.0
FRONT_SEARCH_MAX_M = 1.50
FLOW_AHEAD_M = 0.05
HEATMAP_DIST_MAX, HEATMAP_NX = 3.0, 201

# 4.4 节浓度/厚度与统计配置（前半段已定稿）
DENSE_ALPHA_MASK_MODE = "behind_front"   # "behind_front"（推荐）| "thickness" | "none"
DENSE_ALPHA_MIN_THICKNESS_M = 0.003
DILUTE_ALPHA_AXIS_EXP = -2               # 右轴 ×10^-2
DENSE_THICKNESS_AXIS_EXP = -2            # 右轴 ×10^-2 m
INLET_EXCLUDE_X_M = 0.30                 # 控制体左边界与 Plan A 全局统计起点
STRAT_R_B_LOW, STRAT_R_B_CRIT = 0.3, 0.5

# 4.4 节后半段收支配置
Q_S0_CM2_S = 1.50                        # 入流固相通量参考线 (cm^2/s)，Case 3 = 1.50；设 None 关闭
EXPORT_ALL_INTERVAL_PROFILES = False     # True=输出全部相邻区间的沿程累积 Q_k(x) 诊断图
EXPORT_LEGACY_LOCAL_RATE = False         # 旧版局地 -dI_bed/dt（t>=16 s 混入 dF_bed/dx），默认关闭
BUDGET_PANEL_TMIDS = (9.0, 13.0, 15.0, 23.0)  # 单步速率空间解剖：对应 t1 = 10, 14, 16, 24 s
SHOW_FRONT_SWEEP_BAND = True                   # True=显示 [t0, t1] 前锋扫过灰带；False=关闭

# 方案 1：自 t0=2 s 起算的多帧时间累积空间演化（对齐 Fig. 4.9 四个时刻）
CUM_SPATIAL_TIMES = (12,14.0, 16.0,18.0)

# 方案 2：按 Fig. 4.10 四物理阶段的分段空间收支
STAGE_SPATIAL_WINDOWS = (
    (2.0, 10.0, "Lag"),
    (10.0, 16.0, "Erosion surge"),
    (16.0, 24.0, "Reorganization"),
    (24.0, 30.0, "Locked acceleration"),
)
SHOW_STAGE_SWEEP_BAND = True             # 方案 2 右列是否显示 [t_a, t_b] 前锋扫过灰带

# 复用 Fig. 4.10 四色：深蓝=I_L、浅蓝=bed、橙=int、深红=Q_L
BUDGET_COLORS = {
    "storage": "#15445E",
    "bed": "#659ABA",
    "int": "#e08232",
    "net": "#b0101a",
    "front": "#F10606",
}

# 论文 4 时刻拼图（4 行 x 2 列）；设为 None 可跳过拼图
PANEL_TIMES = (10.0, 14.0, 16.0, 24.0)
PROFILE_TIMES = None                     # None=全部时刻输出浓度单帧剖面；也可填列表
EXPORT_STRESS_PARTITION = True

# 界面切应力 4×2 拼图配置（复用 control_volume_solid_flux_budget 四色）
STRESS_COLORS = {
    "total": "#15445E",   # 深蓝：总切应力 tau_tot
    "fluid": "#659ABA",   # 浅蓝：流体切应力 tau_f（及可选右轴附加量）
    "solid": "#e08232",   # 橙色：固相切应力 tau_s / 固相切应力占比
    "front": "#b0101a",   # 深红：3 mm 前锋竖线
}
STRESS_USE_ABS = False          # False=画有符号切应力（保留回流信号）；True=画幅值 |tau|
STRESS_MIN_TOT_PA = 1e-4        # 计算固相占比时的最小总切应力阈值，滤除前锋前近零噪声
STRESS_YLIM_PA = None           # None=4行自动统一纵轴；也可手动指定如 (-0.5, 6.0)
STRESS_RIGHT_EXTRA_COL = None   # 可选：右列次坐标叠加列名，如 "shields_a008" 或 "tau_s_tangent_Pa_a057"
STRESS_RIGHT_EXTRA_LABEL = r"$\theta$"

# 成图物理尺寸严格固定 16 cm × 12 cm；保存时禁用 bbox_inches="tight" 确保像素与物理尺寸完全一致
FIG_WIDTH_CM, FIG_HEIGHT_CM = 16.0, 12.0
FIG_SIZE_IN = (FIG_WIDTH_CM / 2.54, FIG_HEIGHT_CM / 2.54)
EXPORT_DPI = 600


# 按子图网格密度分三档标定 16 × 12 cm 字号与线框细节
_BASE_FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}

FONT_RC = {
    **_BASE_FONT,
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "figure.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "axes.labelpad": 3.5,
    "axes.titlepad": 4.5,
}

FONT_RC_3ROW = {
    **_BASE_FONT,
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "figure.titlesize": 9.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.70,
    "xtick.major.width": 0.70,
    "ytick.major.width": 0.70,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.pad": 2.2,
    "ytick.major.pad": 2.2,
    "axes.labelpad": 2.5,
    "axes.titlepad": 3.5,
}

FONT_RC_4ROW = {
    **_BASE_FONT,
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "figure.titlesize": 9.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "axes.labelpad": 2.0,
    "axes.titlepad": 2.8,
}

_trapz = getattr(np, "trapezoid", np.trapz)


# ==============================================================================
# 基础读写、插值与前锋定位
# ==============================================================================

def time_from_filename(path: str) -> float:
    m = re.search(r"_t([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\.csv$", Path(path).name)
    if m is None:
        raise ValueError(f"文件名不含时间: {path}")
    return float(m.group(1))


def load_tables(directory: str, tmin: float, tmax: float):
    paths = []
    for p in glob.glob(os.path.join(directory, CSV_PATTERN)):
        try:
            t = time_from_filename(p)
        except ValueError:
            continue
        if tmin - 1e-9 <= t <= tmax + 1e-9:
            paths.append(p)
    paths.sort(key=time_from_filename)
    tables = []
    for p in paths:
        with open(p, encoding="utf-8-sig", newline="") as f:
            header = [h.strip() for h in next(csv.reader(f))]
        data = np.genfromtxt(p, delimiter=",", skip_header=1, ndmin=2, encoding="utf-8-sig")
        if data.size:
            tables.append((p, header, data))
    return tables, np.array([time_from_filename(p) for p, _, _ in tables], dtype=float)


def col(table, name: str) -> np.ndarray:
    _, header, data = table
    return data[:, header.index(name)] if name in header else np.full(len(data), np.nan)


def col_any(table, names: tuple[str, ...]) -> np.ndarray:
    _, header, data = table
    for name in names:
        if name in header:
            return data[:, header.index(name)]
    return np.full(len(data), np.nan)


def has_col_any(table, names: tuple[str, ...]) -> bool:
    _, header, _ = table
    return any(name in header for name in names)


def _cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """纯 NumPy 沿程累积梯形积分，右端点严格等于 np.trapz(y, x)。"""
    out = np.zeros_like(x, dtype=float)
    if len(x) >= 2:
        out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * np.diff(x))
    return out


def _padded_ylim(arrays, pad_bottom: float = 0.10, pad_top: float = 0.14, min_span: float = 1.0):
    vals = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return (-1.0, 1.0)
    lo, hi = float(np.min(vals)), float(np.max(vals))
    span = max(hi - lo, min_span)
    return (lo - pad_bottom * span, hi + pad_top * span)


def write_records(path: Path, records: list[dict]) -> None:
    if not records:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def save_plot(fig, filename: str, directory: Path, dpi: int = EXPORT_DPI, tight_kw: dict | None = None) -> None:
    path = directory / filename
    fig.tight_layout(**(tight_kw or {"pad": 0.6}))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"图: {path}")


def interpolate_valid(x, y, target):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    good = np.isfinite(x)
    order = np.argsort(x[good])
    xx, yy = x[good][order], y[good][order]
    out = np.full(np.shape(target), np.nan, dtype=float)
    valid = np.isfinite(yy)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s == 1:
            out[np.isclose(target, xx[s], rtol=0, atol=1e-12)] = yy[s]
        else:
            m = (target >= xx[s] - 1e-12) & (target <= xx[e - 1] + 1e-12)
            out[m] = np.interp(np.asarray(target)[m], xx[s:e], yy[s:e])
    return out


def centres_to_edges(values, default_width=2.0):
    if len(values) == 1:
        return np.array([values[0] - default_width / 2, values[0] + default_width / 2])
    mid = 0.5 * (values[1:] + values[:-1])
    return np.r_[values[0] - (mid[0] - values[0]), mid, values[-1] + (values[-1] - mid[-1])]


def head_x_of(table) -> float:
    h = col(table, "head_x_m")
    if not np.isfinite(h).any():
        h = col(table, "x_m") + col(table, "distance_behind_head_m")
    f = h[np.isfinite(h)]
    return float(np.median(f)) if f.size else np.nan


def head_window_of(table):
    xs = col(table, "x_m")
    fx = xs[np.isfinite(xs)]
    if not fx.size:
        return None
    xmin = max(float(np.min(fx)), INLET_EXCLUDE_X_M)
    xmax = float(np.max(fx))
    hx = head_x_of(table)
    win = FRONT_SEARCH_MAX_M + FLOW_AHEAD_M
    if np.isfinite(hx) and xmax - xmin >= win:
        left = max(hx - FRONT_SEARCH_MAX_M, xmin)
        return (left, min(left + win, hx + FLOW_AHEAD_M))
    return (xmin, xmax)


def locate_front_rows(tables, times):
    """快速定位各阈值前锋位置（零速带厚定义，与 4.2–4.3 节一致）。"""
    rows = []
    for t, table in zip(times, tables):
        dist = col(table, "distance_behind_head_m")
        delta = np.where(col(table, BAND_COLUMN) >= 0, col(table, BAND_COLUMN), np.nan)
        inside = (dist > 0) & (dist < FRONT_SEARCH_MAX_M)
        order = np.argsort(dist[inside])
        xi = np.r_[0.0, dist[inside][order], FRONT_SEARCH_MAX_M]
        ep = interpolate_valid(dist, delta, xi[[0, -1]])
        vals = np.r_[ep[0], delta[inside][order], ep[1]]
        finite = np.isfinite(vals)
        for lvl in FRONT_LEVELS_MM:
            above = finite & (vals >= lvl / 1000.0)
            starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
            row = dict(time_s=float(t), level_mm=lvl, status="below_threshold",
                       edge_xi_m=np.nan, edge_upper_bound_m=np.nan)
            if len(starts):
                j = int(starts[0])
                if j == 0:
                    row.update(status="at_head", edge_xi_m=0.0)
                elif not finite[j - 1]:
                    row.update(status="upper_bound", edge_upper_bound_m=float(xi[j]))
                else:
                    edge = xi[j - 1] + (lvl / 1000.0 - vals[j - 1]) * (xi[j] - xi[j - 1]) / (vals[j] - vals[j - 1])
                    row.update(status="crossing", edge_xi_m=float(edge))
            rows.append(row)
    return rows


def front_lookups(tables, times, front_rows, level_mm=FRONT_EDGE_LEVEL_MM):
    by_t = {r["time_s"]: r for r in front_rows if r["level_mm"] == level_mm}
    fx_map, fxi_map = {}, {}
    for t, table in zip(times, tables):
        r = by_t.get(float(t))
        if r and r["status"] in ("crossing", "at_head") and np.isfinite(r["edge_xi_m"]):
            fxi_map[float(t)] = float(r["edge_xi_m"])
            hx = head_x_of(table)
            if np.isfinite(hx):
                fx_map[float(t)] = float(hx - r["edge_xi_m"])
        elif r and r["status"] == "upper_bound" and np.isfinite(r["edge_upper_bound_m"]):
            fxi_map[float(t)] = float(r["edge_upper_bound_m"])
        else:
            fxi_map[float(t)] = np.inf
    return fx_map, fxi_map


def draw_heatmap_grid(grid, distance, times, filename, cmap, label, title, directory, *,
                      vmin=None, vmax=None, symmetric=False, front_rows=None,
                      contour_levels=None, robust_pct=98):
    if not np.isfinite(grid).any():
        return
    if symmetric:
        if vmax is None:
            fa = np.abs(grid[np.isfinite(grid)])
            vmax = float(np.percentile(fa, robust_pct)) if fa.size else 1.0
        vmax = vmax if vmax > 0 else 1.0
        vmin = -vmax
    with plt.rc_context(FONT_RC):
        fig, ax = plt.subplots(figsize=FIG_SIZE_IN)
        mesh = ax.pcolormesh(
            centres_to_edges(distance), centres_to_edges(times),
            np.ma.masked_invalid(grid), cmap=cmap, shading="flat", vmin=vmin, vmax=vmax,
        )
        ax.set_facecolor("#f0efec")
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
        cbar.set_label(label)
        cbar.ax.tick_params(labelsize=FONT_RC["ytick.labelsize"])
        if contour_levels and len(times) >= 2:
            fv = grid[np.isfinite(grid)]
            lvls = [v for v in contour_levels if float(fv.min()) < v < float(fv.max())]
            if lvls:
                cs = ax.contour(distance, times, np.ma.masked_invalid(grid),
                                levels=lvls, colors="#111111", linestyles="--", linewidths=1.0)
                ax.clabel(cs, fmt="%g", fontsize=8.0, inline=True)
        if front_rows:
            for i, lvl in enumerate(FRONT_LEVELS_MM):
                sel = [r for r in front_rows if r["level_mm"] == lvl]
                c = "#E70936" if lvl == 3.0 else ("#ac7600" if lvl < 3 else "#193283")
                ls = "-" if lvl == 3.0 else (":", "--")[i % 2]
                ax.plot([r["edge_xi_m"] for r in sel], times, ls=ls, marker=".", ms=3.0, color=c,
                        lw=1.5 if lvl == 3.0 else 1.0, label=f"{lvl:g} mm")
            ax.legend(loc="lower right", framealpha=0.92, edgecolor="none")
        ax.set(xlabel=r"$\xi$ (m)", ylabel=r"$t$ (s)", title=title, xlim=(0, HEATMAP_DIST_MAX))
        save_plot(fig, filename, directory)


# ==============================================================================
# 模块 1：层内速度加权浓度与厚度结构（适配 16 × 12 cm 排版）
# ==============================================================================

def thickness_fraction(table):
    hl, hu = col(table, "h_dense_m"), col(table, "h_dilute_m")
    ht = hl + hu
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((hl >= 0) & (hu >= 0) & (ht > 0), hl / ht, np.nan)


def masked_alpha_dense(table, front_xi: float):
    a_d = col(table, "mean_alpha_dense").astype(float, copy=True)
    if DENSE_ALPHA_MASK_MODE == "none":
        return a_d
    if DENSE_ALPHA_MASK_MODE == "behind_front":
        if not np.isfinite(front_xi):
            a_d[:] = np.nan
            return a_d
        xi = col(table, "distance_behind_head_m")
        a_d[(~np.isfinite(xi)) | (xi < front_xi - 1e-12)] = np.nan
        return a_d
    if DENSE_ALPHA_MASK_MODE == "thickness":
        hl = col(table, "h_dense_m")
        a_d[~(np.isfinite(hl) & (hl >= DENSE_ALPHA_MIN_THICKNESS_M))] = np.nan
        return a_d
    raise ValueError(f"未知 DENSE_ALPHA_MASK_MODE: {DENSE_ALPHA_MASK_MODE}")


def _draw_conc_thickness_pair(ax_conc, ax_thick, table, t, fx, fxi, *,
                              ylim_conc_l=None, ylim_conc_u=None,
                              ylim_frac=None, ylim_delta=None,
                              show_legend=True, show_xlabel=True, compact=False):
    xlim = head_window_of(table)
    x = col(table, "x_m")
    order = np.argsort(x, kind="stable")
    xs = x[order]
    m = np.isfinite(xs) & (xs >= xlim[0]) & (xs <= xlim[1])
    xs = xs[m]

    a_l = masked_alpha_dense(table, fxi)[order][m]
    a_u = col(table, "mean_alpha_dilute")[order][m]
    hl = col(table, "h_dense_m")[order][m]
    hfrac = thickness_fraction(table)[order][m]

    lw_main = 1.15 if compact else 1.4
    lw_dash = 1.05 if compact else 1.3
    lw_front = 1.0 if compact else 1.2
    exp_fs = 7.0 if compact else 8.5

    l_a = []
    if np.isfinite(a_l).any():
        l_a += ax_conc.plot(xs, a_l, "-", color="#800074", lw=lw_main, label=r"Dense $\overline{\alpha}_{sL}$")
    ax_conc.set_ylabel(r"$\overline{\alpha}_{sL}$" if compact else r"Dense $\overline{\alpha}_{sL}$", color="#800074")
    ax_conc.tick_params(axis="y", labelcolor="#800074")
    ax_conc.set_ylim(ylim_conc_l or (0.0, max(0.55, float(np.nanmax(a_l)) * 1.18) if np.isfinite(a_l).any() else 0.55))
    ax_conc.set_xlim(xlim)
    ax_conc.grid(alpha=0.2)

    ax_cr = ax_conc.twinx()
    s_u = 10.0 ** (-DILUTE_ALPHA_AXIS_EXP)
    if np.isfinite(a_u).any():
        l_a += ax_cr.plot(xs, a_u * s_u, "--", color="#298a8c", lw=lw_dash, label=r"Dilute $\overline{\alpha}_{sU}$")
    ax_cr.set_ylabel(r"$\overline{\alpha}_{sU}$" if compact else r"Dilute $\overline{\alpha}_{sU}$", color="#298a8c")
    ax_cr.tick_params(axis="y", labelcolor="#298a8c")
    ax_cr.set_ylim(ylim_conc_u or (0.0, max(3.0, float(np.nanmax(a_u)) * s_u * 1.20) if np.isfinite(a_u).any() else 4.0))
    ax_cr.text(1.0, 1.02, rf"$\times 10^{{{DILUTE_ALPHA_AXIS_EXP}}}$",
               transform=ax_cr.transAxes, ha="right", va="bottom", fontsize=exp_fs, color="#298a8c")

    l_b = ax_thick.plot(xs, hfrac, "-", color="#1a80bb", lw=lw_main, label=r"$\delta_{\mathrm{sf}}/(h_L+h_U)$")
    ax_thick.set_ylabel(r"$\delta_{\mathrm{sf}}/(h_L+h_U)$", color="#1a80bb")
    ax_thick.tick_params(axis="y", labelcolor="#1a80bb")
    ax_thick.set_ylim(ylim_frac or (0.0, min(1.0, max(0.35, float(np.nanmax(hfrac)) * 1.18)) if np.isfinite(hfrac).any() else 0.4))
    ax_thick.set_xlim(xlim)
    ax_thick.grid(alpha=0.2)

    ax_tr = ax_thick.twinx()
    s_h = 10.0 ** (-DENSE_THICKNESS_AXIS_EXP)
    l_b += ax_tr.plot(xs, hl * s_h, "--", color="#ea801c", lw=lw_dash, label=r"$\delta_{\mathrm{sf}}$ (m)")
    ax_tr.set_ylabel(r"$\delta_{\mathrm{sf}}$ (m)", color="#ea801c")
    ax_tr.tick_params(axis="y", labelcolor="#ea801c")
    ax_tr.set_ylim(ylim_delta or (0.0, max(1.0, float(np.nanmax(hl)) * s_h * 1.18) if np.isfinite(hl).any() else 3.0))
    ax_tr.text(1.0, 1.02, rf"$\times 10^{{{DENSE_THICKNESS_AXIS_EXP}}}$",
               transform=ax_tr.transAxes, ha="right", va="bottom", fontsize=exp_fs, color="#ea801c")

    if compact:
        for ax_y in (ax_conc, ax_cr, ax_thick, ax_tr):
            ax_y.yaxis.set_major_locator(MaxNLocator(nbins=4))
        for ax_x in (ax_conc, ax_thick):
            ax_x.xaxis.set_major_locator(MaxNLocator(nbins=5))

    if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
        ax_conc.axvline(fx, color="#E70936", ls=":", lw=lw_front)
        ax_thick.axvline(fx, color="#E70936", ls=":", lw=lw_front)

    if show_legend:
        leg_kw = dict(frameon=False, loc="upper left", ncol=2,
                      handlelength=1.5 if compact else 2.0,
                      columnspacing=0.8 if compact else 1.2,
                      handletextpad=0.35 if compact else 0.5,
                      borderaxespad=0.25 if compact else 0.4)
        ax_conc.legend(l_a, [h.get_label() for h in l_a], **leg_kw)
        ax_thick.legend(l_b, [h.get_label() for h in l_b], **leg_kw)
    if show_xlabel:
        ax_thick.set_xlabel(r"Streamwise position $x$ (m)")


def _integrate_valid_segments(x, y, mask):
    valid = np.asarray(mask, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return np.nan
    total, has_seg = 0.0, False
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s >= 2:
            total += float(_trapz(y[s:e], x[s:e]))
            has_seg = True
    return total if has_seg else np.nan


def _length_below(x, y, mask, thr):
    tot = 0.0
    for i in range(len(x) - 1):
        if not (mask[i] and mask[i + 1]):
            continue
        y0, y1, dx = y[i], y[i + 1], x[i + 1] - x[i]
        if dx <= 0 or not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        b0, b1 = y0 < thr, y1 < thr
        if b0 and b1:
            tot += dx
        elif b0:
            tot += dx * float(np.clip((thr - y0) / (y1 - y0), 0.0, 1.0))
        elif b1:
            tot += dx * float(np.clip((thr - y1) / (y0 - y1), 0.0, 1.0))
    return float(tot)


def export_concentration_structure(tables, times, front_rows, fx_map, fxi_map, base_dir: Path):
    out = base_dir / "concentration_structure"
    prof_dir = out / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    dist = np.linspace(0, HEATMAP_DIST_MAX, HEATMAP_NX)

    frac_grid = 100.0 * np.array([
        interpolate_valid(col(tb, "distance_behind_head_m"), thickness_fraction(tb), dist) for tb in tables
    ])
    draw_heatmap_grid(
        frac_grid, dist, times, "thickness_fraction_heatmap.png", "YlOrBr",
        r"$\delta_{\mathrm{sf}}/(h_L+h_U)$ (%)",
        r"Relative thickness fraction of sheet-flow layer", out,
        vmin=0.0, vmax=40.0, front_rows=front_rows, contour_levels=[10.0, 20.0],
    )
    dense_grid = np.array([
        interpolate_valid(col(tb, "distance_behind_head_m"), masked_alpha_dense(tb, fxi_map[float(t)]), dist)
        for t, tb in zip(times, tables)
    ])
    draw_heatmap_grid(
        dense_grid, dist, times, "mean_alpha_dense_flux_heatmap.png", "OrRd",
        r"$\overline{\alpha}_{sL}$",
        rf"Velocity-weighted dense-layer concentration (behind {FRONT_EDGE_LEVEL_MM:g} mm front)", out,
        vmin=0.08, vmax=0.55, front_rows=front_rows,
    )

    sel = None if PROFILE_TIMES is None else {float(v) for v in PROFILE_TIMES}
    for t, tb in zip(times, tables):
        if sel is not None and float(t) not in sel:
            continue
        with plt.rc_context(FONT_RC):
            fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_IN, sharex=True)
            _draw_conc_thickness_pair(
                axes[0], axes[1], tb, t, fx_map.get(float(t), np.nan), fxi_map[float(t)], compact=False
            )
            axes[0].set_title(f"(a) Velocity-weighted mean concentration   |   $t = {t:g}$ s", loc="left")
            axes[1].set_title(r"(b) Sheet-flow thickness fraction and absolute thickness $\delta_{\mathrm{sf}}$", loc="left")
            save_plot(fig, f"concentration_structure_t{t:g}.png", prof_dir)

    if PANEL_TIMES:
        t_to_tb = {float(t): tb for t, tb in zip(times, tables)}
        picked = [float(t) for t in PANEL_TIMES if float(t) in t_to_tb]
        if picked:
            rc_grid = FONT_RC_4ROW if len(picked) >= 4 else FONT_RC_3ROW
            with plt.rc_context(rc_grid):
                fig, axes = plt.subplots(len(picked), 2, figsize=FIG_SIZE_IN)
                axes = np.atleast_2d(axes)
                for i, t in enumerate(picked):
                    tb = t_to_tb[t]
                    _draw_conc_thickness_pair(
                        axes[i, 0], axes[i, 1], tb, t, fx_map.get(t, np.nan), fxi_map[t],
                        ylim_conc_l=(0.0, 0.7), ylim_conc_u=(0.0, 6.4),
                        ylim_frac=(0.0, 0.7), ylim_delta=(0.0, 5.8),
                        show_legend=(i == 0), show_xlabel=(i == len(picked) - 1), compact=True,
                    )
                    axes[i, 0].set_title(rf"({chr(97 + 2 * i)}) $t = {t:g}$ s", loc="left")
                    axes[i, 1].set_title(rf"({chr(98 + 2 * i)}) $t = {t:g}$ s", loc="left")
                    if i == len(picked) - 1:
                        axes[i, 0].set_xlabel(r"Streamwise position $x$ (m)")
                save_plot(
                    fig, "fig4_9_concentration_structure_4panel.png", out,
                    tight_kw={"pad": 0.30, "h_pad": 0.35, "w_pad": 0.45},
                )

    records = []
    for t, tb in zip(times, tables):
        x = col(tb, "x_m")
        order = np.argsort(x, kind="stable")
        x, xi = x[order], col(tb, "distance_behind_head_m")[order]
        fxi = fxi_map[float(t)]
        a_l = masked_alpha_dense(tb, fxi)[order]
        a_u = col(tb, "mean_alpha_dilute")[order]
        hl, hu, rb = col(tb, "h_dense_m")[order], col(tb, "h_dilute_m")[order], col(tb, "R_B")[order]

        in_full = np.isfinite(x) & np.isfinite(xi) & (xi >= 0.0) & (x >= INLET_EXCLUDE_X_M)
        bf = in_full & (xi >= fxi - 1e-12) if np.isfinite(fxi) else np.zeros_like(in_full)

        vl = bf & np.isfinite(a_l) & np.isfinite(hl) & (hl > 0)
        vu = in_full & np.isfinite(a_u) & np.isfinite(hu) & (hu > 0)
        nl, dl = _integrate_valid_segments(x, a_l * hl, vl), _integrate_valid_segments(x, hl, vl)
        nu, du = _integrate_valid_segments(x, a_u * hu, vu), _integrate_valid_segments(x, hu, vu)
        vh = in_full & np.isfinite(hl) & np.isfinite(hu) & (hl >= 0) & (hu >= 0)
        ihl, ihu = _integrate_valid_segments(x, hl, vh), _integrate_valid_segments(x, hu, vh)
        vrb = bf & np.isfinite(rb) & (rb >= 0) & (rb <= 1)

        records.append(dict(
            time_s=float(t),
            inlet_exclude_x_m=INLET_EXCLUDE_X_M,
            global_alpha_dense_u=nl / dl if (np.isfinite(nl) and np.isfinite(dl) and dl > 0) else np.nan,
            global_alpha_dilute_u=nu / du if (np.isfinite(nu) and np.isfinite(du) and du > 0) else np.nan,
            global_thickness_frac=ihl / (ihl + ihu) if (np.isfinite(ihl) and np.isfinite(ihu) and (ihl + ihu) > 0) else np.nan,
            delta_sf_max_mm=float(np.max(hl[bf & np.isfinite(hl)])) * 1e3 if np.any(bf & np.isfinite(hl)) else np.nan,
            R_B_min_behind_front=float(np.min(rb[vrb])) if np.any(vrb) else np.nan,
            L_RB_lt_05_m=_length_below(x, rb, vrb, STRAT_R_B_CRIT) if np.any(vrb) else 0.0,
            L_RB_lt_03_m=_length_below(x, rb, vrb, STRAT_R_B_LOW) if np.any(vrb) else 0.0,
        ))
    write_records(out / "global_concentration_thickness.csv", records)

    tt = np.array([r["time_s"] for r in records])
    with plt.rc_context(FONT_RC):
        fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_IN, sharex=True)
        axes[0].plot(tt, [r["global_alpha_dense_u"] for r in records], "o-", color="#993e34", lw=1.4, ms=3.8,
                     label=rf"Dense $\langle\overline{{\alpha}}_{{sL}}\rangle$ (behind {FRONT_EDGE_LEVEL_MM:g} mm front)")
        axes[0].plot(tt, [r["global_alpha_dilute_u"] for r in records], "s--", color="#1d3557", lw=1.4, ms=3.6,
                     label=r"Dilute $\langle\overline{\alpha}_{sU}\rangle$ (whole current)")
        axes[0].set(yscale="log", ylabel=r"Velocity-weighted $\overline{\alpha}_s$", ylim=(1e-3, 0.7))
        axes[0].set_title(rf"(a) Whole-current concentration ($x \geq {INLET_EXCLUDE_X_M:g}$ m)", loc="left")
        axes[0].legend(frameon=False, loc="center right")
        axes[0].grid(alpha=0.22, which="both")

        l1 = axes[1].plot(tt, [r["global_thickness_frac"] * 100 for r in records], "o-", color="#264653", lw=1.4, ms=3.8,
                          label=r"$\int h_L\,\mathrm{d}x / \int (h_L+h_U)\,\mathrm{d}x$")
        axes[1].set_ylabel("Global thickness share (%)", color="#264653")
        axes[1].tick_params(axis="y", labelcolor="#264653")
        axes[1].set(ylim=(0, None), xlabel=r"$t$ (s)")
        axes[1].set_title(r"(b) Global sheet-flow thickness share and peak $\delta_{\mathrm{sf,max}}$", loc="left")
        axes[1].grid(alpha=0.22)

        ax1r = axes[1].twinx()
        l2 = ax1r.plot(tt, [r["delta_sf_max_mm"] for r in records], "^--", color="#c86d51", lw=1.3, ms=3.8,
                       label=r"Peak $\delta_{\mathrm{sf,max}}$ (mm)")
        ax1r.set_ylabel(r"$\delta_{\mathrm{sf,max}}$ (mm)", color="#c86d51")
        ax1r.tick_params(axis="y", labelcolor="#c86d51")
        ax1r.set_ylim(bottom=0.0)
        axes[1].legend(l1 + l2, [h.get_label() for h in l1 + l2], frameon=False, loc="upper left")
        save_plot(fig, "global_concentration_thickness.png", out)


# ==============================================================================
# 模块 2：雷诺输运全局收支（速率 + 累积体积）& 沿程累积 Q_k(x) 空间解剖
# ==============================================================================

def _draw_budget_rate_panel(ax, tm, q_bed, q_int, q_L, *, title=None, show_xlabel=False):
    ax.axhline(0.0, color="#333333", lw=0.8)
    if Q_S0_CM2_S is not None and Q_S0_CM2_S > 0:
        ax.axhline(Q_S0_CM2_S, color="#15445e", ls=":", lw=1.1,
                   label=rf"Inlet solid flux $q_{{s0}} = {Q_S0_CM2_S:g}\ \mathrm{{cm^2\,s^{{-1}}}}$")
    ax.plot(tm, q_bed, "o-", color="#659aba", lw=1.45, ms=3.8,
            label=r"Bed–dense exchange $Q_{\mathrm{bed,net}}$")
    ax.plot(tm, q_int, "^-", color="#e08232", lw=1.45, ms=3.8,
            label=r"Dense–dilute exchange $Q_{\mathrm{int,net}}$ (+ settling)")
    ax.plot(tm, q_L, "s--", color="#b0101a", lw=1.35, ms=3.4,
            label=r"Net interfacial exchange $Q_{L,\mathrm{net}}$")

    ax.set_ylim(_padded_ylim([q_bed, q_int, q_L], pad_bottom=0.10, pad_top=0.40))
    ax.set_ylabel(r"Solid flux ($\mathrm{cm^2\,s^{-1}}$)")
    if show_xlabel:
        ax.set_xlabel(r"$t$ (s)")
    if title:
        ax.set_title(title, loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
              loc="upper left", ncol=2, handlelength=1.8, columnspacing=1.0)
    ax.grid(alpha=0.22)


def plot_control_volume_budget(case_dir: Path, out: Path):
    cv_path = case_dir / "control_volume_solid_budget.csv"
    if not cv_path.is_file():
        print(f"提示：未找到 {cv_path.name}，跳过控制体收支时序图。")
        return
    with cv_path.open(encoding="utf-8-sig", newline="") as f:
        all_rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]

    # 严格按 TIME_MIN <= time_start_s 且 time_end_s <= TIME_MAX (30 s) 截断并按时间排序
    rows = [
        r for r in all_rows
        if r.get("time_start_s", r["time_mid_s"]) >= TIME_MIN - 1e-9
        and r.get("time_end_s", r["time_mid_s"]) <= TIME_MAX + 1e-9
    ]
    rows.sort(key=lambda r: r.get("time_start_s", r["time_mid_s"]))
    if not rows:
        print(f"提示：{cv_path.name} 在 [{TIME_MIN:g}, {TIME_MAX:g}] s 内无有效区间。")
        return

    tm = np.array([r["time_mid_s"] for r in rows])
    t_start = np.array([r.get("time_start_s", r["time_mid_s"] - 1.0) for r in rows])
    t_end = np.array([r.get("time_end_s", r["time_mid_s"] + 1.0) for r in rows])
    dt = t_end - t_start
    t_nodes = np.r_[t_start[0], t_end]
    if t_nodes[-1] < TIME_MAX - 1e-9:
        print(f"警告：{cv_path.name} 仅覆盖到 {t_nodes[-1]:g} s（小于 TIME_MAX={TIME_MAX:g} s），请先更新 CSV。")

    scale = 1e4  # m^2/s -> cm^2/s (乘 dt 后为 cm^2)
    q_bed = np.array([r["Q_bed_net_m2_s"] * scale for r in rows])
    q_int = np.array([r["Q_int_net_m2_s"] * scale for r in rows])
    q_L = np.array([r["Q_L_net_m2_s"] * scale for r in rows])
    dV_L = np.array([r["dV_L_dt_m2_s"] * scale for r in rows])
    f_L_key = "F_L_adv_m2_s" if "F_L_adv_m2_s" in rows[0] else "F_L_in_m2_s"
    f_L = np.array([r[f_L_key] * scale for r in rows])
    res = np.array([r["mass_residual_m2_s"] * scale for r in rows])
    x0 = rows[0].get("x0_m", rows[0].get("x0_actual", INLET_EXCLUDE_X_M))

    # 方案 B：时间累积固相体积收支（单位 cm^2，以 t_nodes[0] 为参考零点）
    cum_V_L = np.r_[0.0, np.cumsum(dV_L * dt)]
    cum_Q_bed = np.r_[0.0, np.cumsum(q_bed * dt)]
    cum_Q_int = np.r_[0.0, np.cumsum(q_int * dt)]
    cum_F_L = np.r_[0.0, np.cumsum(f_L * dt)]
    cum_res = np.r_[0.0, np.cumsum(res * dt)]

    # 终端输出守恒残差与末端累积收支自检（不在正文主图画贴零残差线）
    active = (tm >= 7.0 - 1e-9) & (tm <= 27.0 + 1e-9)
    max_res_all = float(np.max(np.abs(res)))
    max_res_act = float(np.max(np.abs(res[active]))) if np.any(active) else np.nan
    print(
        f"[控制体守恒自检 t={t_nodes[0]:g}->{t_nodes[-1]:g} s] "
        f"max|R|(全时段)={max_res_all:.3e}, max|R|(7-27 s)={max_res_act:.3e} cm^2/s | "
        f"末端累积(cm^2): dV_L={cum_V_L[-1]:.2f}, int(Q_bed)={cum_Q_bed[-1]:.2f}, "
        f"int(Q_int)={cum_Q_int[-1]:.2f}, int(F_L_adv)={cum_F_L[-1]:.2f}, int(R)={cum_res[-1]:.3f}"
    )

    # 1. 双联主图：(a) 瞬时界面通量速率 + (b) 方案 B 时间累积固相体积收支
    with plt.rc_context(FONT_RC):
        fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_IN, sharex=True)
        _draw_budget_rate_panel(
            axes[0], tm, q_bed, q_int, q_L,
            title="(a)",
        )

        axes[1].axhline(0.0, color="#333333", lw=0.8)
        axes[1].plot(t_nodes, cum_V_L, "o-", color="#15445E", lw=1.55, ms=3.6,
                     label=r"Dense-layer storage $\Delta V_L$")
        axes[1].plot(t_nodes, cum_Q_bed, "s-", color="#659ABA", lw=1.45, ms=3.5,
                     label=r"Cumulative bed erosion $\int Q_{\mathrm{bed,net}}\,\mathrm{d}t$")
        axes[1].plot(t_nodes, cum_Q_int, "^-", color="#e08232", lw=1.45, ms=3.6,
                     label=r"Cumulative settling $\int Q_{\mathrm{int,net}}\,\mathrm{d}t$")
        axes[1].plot(t_nodes, cum_F_L, "d--", color="#b0101a", lw=1.35, ms=3.3,
                     label=r"Cumulative horizontal adv. $\int F_{L,\mathrm{adv}}\,\mathrm{d}t$")
        axes[1].set_ylim(_padded_ylim([cum_V_L, cum_Q_bed, cum_Q_int, cum_F_L], pad_bottom=0.10, pad_top=0.38))
        axes[1].set_xlim(float(t_nodes[0]) - 0.5, float(t_nodes[-1]) + 0.5)
        axes[1].set(xlabel=r"$t$ (s)", ylabel=r"Cumulative volume ($\mathrm{cm^2}$)")
        axes[1].set_title("(b)", loc="left")
        axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                       ncol=2, loc="upper left", handlelength=1.8, columnspacing=1.0)
        axes[1].grid(alpha=0.22)
        save_plot(fig, "control_volume_solid_flux_budget.png", out, tight_kw={"pad": 0.5, "h_pad": 0.55})

    # 2. 精简单图版（仅速率预算，省版面时使用）
    with plt.rc_context(FONT_RC):
        fig, ax = plt.subplots(figsize=FIG_SIZE_IN)
        _draw_budget_rate_panel(
            ax, tm, q_bed, q_int, q_L,
            title=rf"Control-volume interfacial solid-flux budget ($x \geq {x0:g}$ m, $t \leq {TIME_MAX:g}$ s)",
            show_xlabel=True,
        )
        ax.set_xlim(float(t_nodes[0]) - 0.5, float(t_nodes[-1]) + 0.5)
        save_plot(fig, "control_volume_solid_flux_budget_main.png", out)


def _has_cumulative_budget_columns(table) -> bool:
    return (
        has_col_any(table, ("E_bed_cum_m", "I_bed_m"))
        and has_col_any(table, ("I_L_m",))
        and has_col_any(table, ("I_U_all_m", "I_U_m"))
        and has_col_any(table, ("F_bed_m2_s",))
        and has_col_any(table, ("F_L_m2_s",))
        and has_col_any(table, ("F_U_all_m2_s", "F_U_m2_s"))
    )


def _sample_onto(x_src, y_src, x_dst, ahead_value=0.0):
    vals = interpolate_valid(x_src, y_src, x_dst)
    if np.isfinite(x_src).any():
        ahead = np.isfinite(x_dst) & (x_dst > float(np.nanmax(x_src)))
        vals[ahead] = ahead_value
    return np.where(np.isfinite(vals), vals, ahead_value)


def _find_time_index(times: np.ndarray, target: float, tol: float = 0.51) -> int | None:
    idx = int(np.argmin(np.abs(times - target)))
    return idx if abs(float(times[idx]) - target) <= tol else None


def _compute_cumulative_budget_profile(tb0, tb1, t0: float, t1: float, x0_min: float = INLET_EXCLUDE_X_M) -> dict:
    """对区间 [t0, t1] 计算严格守恒的沿程累积控制体通量 Q_k(x; t_mid) (单位 cm^2/s)。

    以 [x0, x] 为控制体：
      Q_bed(x) = [F_bed_mean(x0) - F_bed_mean(x)] + int_{x0}^x (Delta E_bed_cum / dt) dxi
      Q_int(x) = [F_U_mean(x0)   - F_U_mean(x)]   - int_{x0}^x (Delta I_U       / dt) dxi
      Q_L(x)   = int_{x0}^x (Delta I_L / dt) dxi  - [F_L_mean(x0) - F_L_mean(x)]
    右端（头部前方）平台值与全局控制体 Q_{k,net}(t_mid) 严格一致，零空间微分噪声。
    """
    dt = t1 - t0
    x1_raw = col(tb1, "x_m")
    o1 = np.argsort(x1_raw, kind="stable")
    x1_all = x1_raw[o1]
    m1 = np.isfinite(x1_all) & (x1_all >= x0_min - 1e-9)
    xs = x1_all[m1]

    x0_raw = col(tb0, "x_m")

    def get_pair(names: tuple[str, ...]):
        y1 = col_any(tb1, names)[o1][m1]
        y1 = np.where(np.isfinite(y1), y1, 0.0)
        y0 = _sample_onto(x0_raw, col_any(tb0, names), xs, ahead_value=0.0)
        return y0, y1

    if has_col_any(tb0, ("E_bed_cum_m",)) and has_col_any(tb1, ("E_bed_cum_m",)):
        e0, e1 = get_pair(("E_bed_cum_m",))
        dE_bed_dt = (e1 - e0) / dt
    else:
        ib0, ib1 = get_pair(("I_bed_m",))
        dE_bed_dt = -(ib1 - ib0) / dt

    iL0, iL1 = get_pair(("I_L_m",))
    iU0, iU1 = get_pair(("I_U_all_m", "I_U_m"))
    fB0, fB1 = get_pair(("F_bed_m2_s",))
    fL0, fL1 = get_pair(("F_L_m2_s",))
    fU0, fU1 = get_pair(("F_U_all_m2_s", "F_U_m2_s"))

    dIL_dt = (iL1 - iL0) / dt
    dIU_dt = (iU1 - iU0) / dt
    fB_m = 0.5 * (fB0 + fB1)
    fL_m = 0.5 * (fL0 + fL1)
    fU_m = 0.5 * (fU0 + fU1)

    scale = 1e4  # m^2/s -> cm^2/s
    q_bed = ((fB_m[0] - fB_m) + _cumtrapz(dE_bed_dt, xs)) * scale
    q_int = ((fU_m[0] - fU_m) - _cumtrapz(dIU_dt, xs)) * scale
    q_L = (_cumtrapz(dIL_dt, xs) - (fL_m[0] - fL_m)) * scale
    res = (q_bed + q_int) - q_L

    return dict(
        t0=t0, t1=t1, t_mid=0.5 * (t0 + t1), x=xs,
        I_L_mm=iL1 * 1e3,
        E_bed_cum_mm=col_any(tb1, ("E_bed_cum_m",))[o1][m1] * 1e3,
        Q_bed=q_bed, Q_int=q_int, Q_L=q_L, residual=res,
        F_bed_cm2_s=fB1 * scale, F_L_cm2_s=fL1 * scale, F_U_cm2_s=fU1 * scale,
        head_x=head_x_of(tb1),
    )


def _compute_window_budget_profile(tables, times, idx_a: int, idx_b: int,
                                   x0_min: float = INLET_EXCLUDE_X_M) -> dict:
    """对任意多帧窗口 [t_a, t_b] 计算复合梯形时间积分的沿程交换体积 (单位 cm^2)。

    以 [x0, x] 为控制体：
      Q_bed(x; t_a->t_b) = int_{t_a}^{t_b} [F_bed(x0)-F_bed(x)] dt + int_{x0}^x [E_bed(t_b)-E_bed(t_a)] dxi
      Q_int(x; t_a->t_b) = int_{t_a}^{t_b} [F_U(x0)  -F_U(x)]   dt - int_{x0}^x [I_U(t_b)  -I_U(t_a)]   dxi
      Q_L(x;   t_a->t_b) = int_{x0}^x [I_L(t_b)-I_L(t_a)] dxi      - int_{t_a}^{t_b} [F_L(x0)-F_L(x)] dt
    """
    tb_a, tb_b = tables[idx_a], tables[idx_b]
    x_raw = col(tb_b, "x_m")
    ob = np.argsort(x_raw, kind="stable")
    x_all = x_raw[ob]
    mb = np.isfinite(x_all) & (x_all >= x0_min - 1e-9)
    xs = x_all[mb]

    def sample_frame(tb, names: tuple[str, ...]) -> np.ndarray:
        if tb is tb_b:
            vals = col_any(tb, names)[ob][mb]
            return np.where(np.isfinite(vals), vals, 0.0)
        return _sample_onto(col(tb, "x_m"), col_any(tb, names), xs, ahead_value=0.0)

    # 储量项仅取决于窗口起止两帧
    if has_col_any(tb_a, ("E_bed_cum_m",)) and has_col_any(tb_b, ("E_bed_cum_m",)):
        e_a, e_b = sample_frame(tb_a, ("E_bed_cum_m",)), sample_frame(tb_b, ("E_bed_cum_m",))
        dE_bed = e_b - e_a
        e_end = e_b
    else:
        ib_a, ib_b = sample_frame(tb_a, ("I_bed_m",)), sample_frame(tb_b, ("I_bed_m",))
        dE_bed = -(ib_b - ib_a)
        e_end = dE_bed

    iL_a, iL_b = sample_frame(tb_a, ("I_L_m",)), sample_frame(tb_b, ("I_L_m",))
    iU_a, iU_b = sample_frame(tb_a, ("I_U_all_m", "I_U_m")), sample_frame(tb_b, ("I_U_all_m", "I_U_m"))
    dIL = iL_b - iL_a
    dIU = iU_b - iU_a

    # 水平通量项用窗口内全部相邻帧做复合梯形积分
    int_fB = np.zeros_like(xs)
    int_fL = np.zeros_like(xs)
    int_fU = np.zeros_like(xs)
    fB_prev = sample_frame(tables[idx_a], ("F_bed_m2_s",))
    fL_prev = sample_frame(tables[idx_a], ("F_L_m2_s",))
    fU_prev = sample_frame(tables[idx_a], ("F_U_all_m2_s", "F_U_m2_s"))
    for k in range(idx_a, idx_b):
        dt_k = float(times[k + 1] - times[k])
        fB_cur = sample_frame(tables[k + 1], ("F_bed_m2_s",))
        fL_cur = sample_frame(tables[k + 1], ("F_L_m2_s",))
        fU_cur = sample_frame(tables[k + 1], ("F_U_all_m2_s", "F_U_m2_s"))
        int_fB += 0.5 * (fB_prev + fB_cur) * dt_k
        int_fL += 0.5 * (fL_prev + fL_cur) * dt_k
        int_fU += 0.5 * (fU_prev + fU_cur) * dt_k
        fB_prev, fL_prev, fU_prev = fB_cur, fL_cur, fU_cur

    scale = 1e4  # m^2 -> cm^2
    Q_bed = ((int_fB[0] - int_fB) + _cumtrapz(dE_bed, xs)) * scale
    Q_int = ((int_fU[0] - int_fU) - _cumtrapz(dIU, xs)) * scale
    Q_L = (_cumtrapz(dIL, xs) - (int_fL[0] - int_fL)) * scale
    res = (Q_bed + Q_int) - Q_L

    return dict(
        ta=float(times[idx_a]), tb=float(times[idx_b]), x=xs,
        I_L_mm=iL_b * 1e3, E_bed_cum_mm=e_end * 1e3,
        dI_L_mm=dIL * 1e3, dE_bed_mm=dE_bed * 1e3,
        Q_bed=Q_bed, Q_int=Q_int, Q_L=Q_L, residual=res,
        head_x=head_x_of(tb_b),
    )


def _plot_window_spatial_grid(profs: list[dict], titles_l: list[str], titles_r: list[str],
                              fx_map: dict, filename: str, out: Path, *,
                              mode: str = "cumulative", show_sweep: bool = False):
    """通用 4×2 多帧窗口空间收支绘图器（mode='cumulative' 为方案 1，mode='stage' 为方案 2）。"""
    if not profs:
        return
    is_stage = (mode == "stage")
    rc_grid = FONT_RC_4ROW if len(profs) >= 4 else FONT_RC_3ROW

    with plt.rc_context(rc_grid):
        fig, axes = plt.subplots(len(profs), 2, figsize=FIG_SIZE_IN)
        axes = np.atleast_2d(axes)
        leg_stor, leg_q, leg_extra = [], [], []

        for i, prof in enumerate(profs):
            ax_l, ax_r = axes[i, 0], axes[i, 1]
            xs, hx = prof["x"], prof["head_x"]
            xmax = min(float(xs[-1]), hx + 0.12) if np.isfinite(hx) else float(xs[-1])
            xlim = (float(xs[0]), max(xmax, float(xs[0]) + 0.2))
            in_x = (xs >= xlim[0]) & (xs <= xlim[1])

            # 终端自检：全程与右端闭合残差
            r_all = float(np.max(np.abs(prof["residual"][in_x]))) if np.any(in_x) else np.nan
            r_end = float(abs(prof["residual"][-1]))
            print(
                f"[{mode} 自检 t={prof['ta']:g}->{prof['tb']:g} s] "
                f"全程 max|R(x)|={r_all:.2f}, 右端 |R(x1)|={r_end:.3f} cm^2 | "
                f"右端 Q_bed={prof['Q_bed'][-1]:.2f}, Q_int={prof['Q_int'][-1]:.2f}, Q_L={prof['Q_L'][-1]:.2f}"
            )

            # 左列：方案 1 画瞬时储量，方案 2 画阶段净增量
            y1 = prof["dI_L_mm"] if is_stage else prof["I_L_mm"]
            y2 = prof["dE_bed_mm"] if is_stage else prof["E_bed_cum_mm"]
            lb1 = r"$\Delta I_L$" if is_stage else r"Sheet-flow $I_L$"
            lb2 = r"$\Delta E_{\mathrm{bed,cum}}$" if is_stage else r"Bed depletion $E_{\mathrm{bed,cum}}$"

            ax_l.axhline(0.0, color="#333333", lw=0.6)
            ls = []
            ls += ax_l.plot(xs, y1, "-", color=BUDGET_COLORS["storage"], lw=1.15, label=lb1)
            ls += ax_l.plot(xs, y2, "--", color=BUDGET_COLORS["bed"], lw=1.15, label=lb2)
            ax_l.set(ylabel=r"$\Delta$Vol./area (mm)" if is_stage else r"Vol./area (mm)", xlim=xlim)
            ax_l.set_ylim(_padded_ylim([y1[in_x], y2[in_x]], pad_bottom=0.09, pad_top=0.14, min_span=0.5))
            ax_l.grid(alpha=0.2)

            # 右列：沿程累积交换体积（cm^2）
            ax_r.axhline(0.0, color="#333333", lw=0.6)
            lq = []
            lq += ax_r.plot(xs, prof["Q_bed"], "-", color=BUDGET_COLORS["bed"], lw=1.15,
                            label=r"$\int Q_{\mathrm{bed}}\,\mathrm{d}t$")
            lq += ax_r.plot(xs, prof["Q_int"], "-", color=BUDGET_COLORS["int"], lw=1.15,
                            label=r"$\int Q_{\mathrm{int}}\,\mathrm{d}t$")
            lq += ax_r.plot(xs, prof["Q_L"], "--", color=BUDGET_COLORS["net"], lw=1.10,
                            label=r"$\int Q_{L}\,\mathrm{d}t$")
            ax_r.set(ylabel=r"Cum. vol. ($\mathrm{cm^2}$)", xlim=xlim)
            ax_r.set_ylim(_padded_ylim(
                [prof["Q_bed"][in_x], prof["Q_int"][in_x], prof["Q_L"][in_x]],
                pad_bottom=0.09, pad_top=0.14, min_span=1.0,
            ))
            ax_r.grid(alpha=0.2)

            for ax_i in (ax_l, ax_r):
                ax_i.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax_i.xaxis.set_major_locator(MaxNLocator(nbins=5))

            # 前锋竖线与可选扫过灰带
            fxa, fxb = fx_map.get(prof["ta"], np.nan), fx_map.get(prof["tb"], np.nan)
            le = []
            if np.isfinite(fxb) and xlim[0] <= fxb <= xlim[1]:
                ax_l.axvline(fxb, color=BUDGET_COLORS["front"], ls=":", lw=0.95)
                ax_r.axvline(fxb, color=BUDGET_COLORS["front"], ls=":", lw=0.95)
                le.append(Line2D([], [], color=BUDGET_COLORS["front"], ls=":", lw=0.95,
                                 label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front"))
            if show_sweep and np.isfinite(fxa) and np.isfinite(fxb) and fxb > fxa:
                ax_r.axvspan(max(fxa, xlim[0]), min(fxb, xlim[1]), color="#d9d9d9", alpha=0.65, zorder=0)
                le.append(Patch(facecolor="#d9d9d9", alpha=0.65, edgecolor="none",
                                label=r"Front-swept zone $[t_a, t_b]$"))

            ax_l.set_title(titles_l[i], loc="left")
            ax_r.set_title(titles_r[i], loc="left")
            if i == len(profs) - 1:
                ax_l.set_xlabel(r"Streamwise position $x$ (m)")
                ax_r.set_xlabel(r"Streamwise position $x$ (m)")

            if i == 0:
                leg_stor, leg_q = ls, lq
            if len(le) > len(leg_extra):
                leg_extra = le

        handles = leg_stor + leg_q + leg_extra
        fig.legend(
            handles, [h.get_label() for h in handles],
            loc="lower center", bbox_to_anchor=(0.5, 0.004),
            ncol=4 if len(handles) >= 7 else 3,
            frameon=False, handlelength=1.5, columnspacing=0.9,
        )
        save_plot(
            fig, filename, out,
            tight_kw={"pad": 0.30, "h_pad": 0.32, "w_pad": 0.45, "rect": [0, 0.085, 1, 1]},
        )


def _draw_spatial_budget_pair(ax_stor, ax_cumq, prof: dict, fx0: float, fx1: float, *,
                              ylim_stor=None, ylim_q=None,
                              show_legend=False, show_xlabel=True, compact=True):
    xs = prof["x"]
    hx = prof["head_x"]
    xmax = min(float(xs[-1]), hx + 0.12) if np.isfinite(hx) else float(xs[-1])
    xlim = (float(xs[0]), max(xmax, float(xs[0]) + 0.2))
    in_x = (xs >= xlim[0]) & (xs <= xlim[1])

    lw_main = 1.15 if compact else 1.45
    lw_dash = 1.10 if compact else 1.35
    lw_front = 0.95 if compact else 1.2

    # 左列：储量 I_L 与底床累积掏蚀 E_bed,cum（t = t1）
    ax_stor.axhline(0.0, color="#333333", lw=0.6)
    l1 = ax_stor.plot(xs, prof["I_L_mm"], "-", color=BUDGET_COLORS["storage"], lw=lw_main,
                      label=r"Sheet-flow $I_L$")
    l2 = ax_stor.plot(xs, prof["E_bed_cum_mm"], "--", color=BUDGET_COLORS["bed"], lw=lw_main,
                      label=r"Bed depletion $E_{\mathrm{bed,cum}}$")
    ax_stor.set(ylabel=r"Vol./area (mm)" if compact else r"Solid volume / area (mm)", xlim=xlim)
    ax_stor.set_ylim(ylim_stor or _padded_ylim(
        [prof["I_L_mm"][in_x], prof["E_bed_cum_mm"][in_x]],
        pad_bottom=0.08, pad_top=0.14, min_span=0.5,
    ))
    ax_stor.grid(alpha=0.2)

    # 右列：沿程累积界面通量 Q_k(x; t_mid)
    ax_cumq.axhline(0.0, color="#333333", lw=0.6)
    lq = []
    lq += ax_cumq.plot(xs, prof["Q_bed"], "-", color=BUDGET_COLORS["bed"], lw=lw_main,
                       label=r"$Q_{\mathrm{bed}}(x)$")
    lq += ax_cumq.plot(xs, prof["Q_int"], "-", color=BUDGET_COLORS["int"], lw=lw_main,
                       label=r"$Q_{\mathrm{int}}(x)$")
    lq += ax_cumq.plot(xs, prof["Q_L"], "--", color=BUDGET_COLORS["net"], lw=lw_dash,
                       label=r"$Q_L(x)$")
    ax_cumq.set(ylabel=r"Cum. flux ($\mathrm{cm^2\,s^{-1}}$)" if compact else r"Cumulative flux ($\mathrm{cm^2\,s^{-1}}$)", xlim=xlim)
    ax_cumq.set_ylim(ylim_q or _padded_ylim(
        [prof["Q_bed"][in_x], prof["Q_int"][in_x], prof["Q_L"][in_x]],
        pad_bottom=0.08, pad_top=0.14, min_span=0.5,
    ))
    ax_cumq.grid(alpha=0.2)

    if compact:
        for ax_i in (ax_stor, ax_cumq):
            ax_i.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax_i.xaxis.set_major_locator(MaxNLocator(nbins=5))

    # 3 mm 前锋竖线与 [t0, t1] 前锋扫过灰带
    extra_h = []
    if np.isfinite(fx1) and xlim[0] <= fx1 <= xlim[1]:
        ax_stor.axvline(fx1, color=BUDGET_COLORS["front"], ls=":", lw=lw_front)
        ax_cumq.axvline(fx1, color=BUDGET_COLORS["front"], ls=":", lw=lw_front)
        extra_h.append(Line2D([], [], color=BUDGET_COLORS["front"], ls=":", lw=lw_front,
                              label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front"))
    if SHOW_FRONT_SWEEP_BAND and np.isfinite(fx0) and np.isfinite(fx1) and fx1 > fx0:
        ax_cumq.axvspan(max(fx0, xlim[0]), min(fx1, xlim[1]), color="#d9d9d9", alpha=0.65, zorder=0)
        extra_h.append(Patch(facecolor="#d9d9d9", alpha=0.65, edgecolor="none",
                             label=r"Front-swept zone $[t_0, t_1]$"))

    if show_legend:
        ax_stor.legend(l1 + l2 + extra_h[:1], [h.get_label() for h in l1 + l2 + extra_h[:1]],
                       frameon=False, loc="upper left", ncol=2)
        ax_cumq.legend(lq + extra_h, [h.get_label() for h in lq + extra_h],
                       frameon=False, loc="upper left", ncol=2)
    if show_xlabel:
        ax_stor.set_xlabel(r"Streamwise position $x$ (m)")
        ax_cumq.set_xlabel(r"Streamwise position $x$ (m)")

    return l1 + l2, lq, extra_h


def _draw_horizontal_flux_panel(ax, prof: dict, fx1: float, *, show_legend=True, show_xlabel=True):
    """无微分噪声的三层水平固相通量沿程分配，用于定量展示深层蠕动 F_bed。"""
    xs = prof["x"]
    hx = prof["head_x"]
    xmax = min(float(xs[-1]), hx + 0.12) if np.isfinite(hx) else float(xs[-1])
    xlim = (float(xs[0]), max(xmax, float(xs[0]) + 0.2))
    in_x = (xs >= xlim[0]) & (xs <= xlim[1])

    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.plot(xs, prof["F_bed_cm2_s"], "-", color="#c86d51", lw=1.35, label=r"Bed plug $F_{\mathrm{bed}}$ ($\alpha_s > 0.57$)")
    ax.plot(xs, prof["F_L_cm2_s"], "-", color="#264653", lw=1.35, label=r"Sheet flow $F_L$ ($0.08 \leq \alpha_s \leq 0.57$)")
    ax.plot(xs, prof["F_U_cm2_s"], "--", color="#457b9d", lw=1.25, label=r"Dilute layer $F_U$ ($\alpha_s < 0.08$)")
    if np.isfinite(fx1) and xlim[0] <= fx1 <= xlim[1]:
        ax.axvline(fx1, color="#E70936", ls=":", lw=1.1, label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front")
    ax.set(ylabel=r"Horizontal flux ($\mathrm{cm^2\,s^{-1}}$)", xlim=xlim)
    ax.set_ylim(_padded_ylim(
        [prof["F_bed_cm2_s"][in_x], prof["F_L_cm2_s"][in_x], prof["F_U_cm2_s"][in_x]],
        pad_bottom=0.08, pad_top=0.36 if show_legend else 0.12, min_span=1.0,
    ))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(alpha=0.22)
    if show_legend:
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                  loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0)
    if show_xlabel:
        ax.set_xlabel(r"Streamwise position $x$ (m)")


def _local_bed_erosion_rate(tables, times, idx: int) -> np.ndarray:
    """保留旧版局地冲淤率计算函数（仅在 EXPORT_LEGACY_LOCAL_RATE=True 时调用）。"""
    tb = tables[idx]
    x = col(tb, "x_m")
    e_cur = col(tb, "E_bed_cum_m")

    def sample_e(k: int) -> np.ndarray:
        xk = col(tables[k], "x_m")
        ek = col(tables[k], "E_bed_cum_m")
        return _sample_onto(xk, ek, x, ahead_value=0.0)

    has_prev, has_next = idx > 0, idx + 1 < len(tables)
    if has_prev and has_next:
        return (sample_e(idx + 1) - sample_e(idx - 1)) / (times[idx + 1] - times[idx - 1])
    if has_next:
        return (sample_e(idx + 1) - e_cur) / (times[idx + 1] - times[idx])
    if has_prev:
        return (e_cur - sample_e(idx - 1)) / (times[idx] - times[idx - 1])
    return np.full_like(x, np.nan)


def _stress_components(table):
    tf = col(table, "tau_f_tangent_Pa_a008").astype(float)
    ts = col(table, "tau_s_tangent_Pa_a008").astype(float)
    if STRESS_USE_ABS:
        tf_plot, ts_plot = np.abs(tf), np.abs(ts)
        ttot_plot = tf_plot + ts_plot
    else:
        tf_plot, ts_plot = tf, ts
        ttot_plot = tf + ts

    abs_tot = np.abs(tf) + np.abs(ts)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(np.isfinite(abs_tot) & (abs_tot >= STRESS_MIN_TOT_PA),
                         100.0 * np.abs(ts) / abs_tot, np.nan)
    return tf_plot, ts_plot, ttot_plot, share


def _draw_stress_pair(ax_tau, ax_frac, table, fx, *,
                      ylim_tau=None, ylim_extra=None, show_xlabel=True, compact=True):
    xlim = head_window_of(table)
    x = col(table, "x_m")
    order = np.argsort(x, kind="stable")
    xs = x[order]
    m = np.isfinite(xs) & (xs >= xlim[0]) & (xs <= xlim[1])
    xs = xs[m]

    tf, ts, ttot, share = _stress_components(table)
    tf, ts, ttot, share = tf[order][m], ts[order][m], ttot[order][m], share[order][m]

    lw_main = 1.15 if compact else 1.45
    lw_front = 1.0 if compact else 1.2

    # 左列：流体、固相与总切应力
    if not STRESS_USE_ABS:
        ax_tau.axhline(0.0, color="#333333", lw=0.6)
    l_tau = []
    l_tau += ax_tau.plot(xs, ttot, "-", color=STRESS_COLORS["total"], lw=lw_main + 0.1,
                         label=r"Total $\tau_{\mathrm{tot},t}$")
    l_tau += ax_tau.plot(xs, tf, "-", color=STRESS_COLORS["fluid"], lw=lw_main,
                         label=r"Fluid $\tau_{f,t}$")
    l_tau += ax_tau.plot(xs, ts, "-", color=STRESS_COLORS["solid"], lw=lw_main,
                         label=r"Solid $\tau_{s,t}$")
    ax_tau.set(ylabel=r"$\tau_t$ (Pa)" if compact else r"Tangential stress $\tau_t$ (Pa)", xlim=xlim)
    if ylim_tau is not None:
        ax_tau.set_ylim(ylim_tau)
    ax_tau.grid(alpha=0.2)

    # 右列：固相切应力占比 (%) + 50% 转换参考线
    ax_frac.axhline(50.0, color=STRESS_COLORS["total"], ls="--", lw=0.85, alpha=0.8)
    l_frac = ax_frac.plot(xs, share, "-", color=STRESS_COLORS["solid"], lw=lw_main,
                          label=r"Solid share $f_{s,\tau}$ (%)")
    ax_frac.set(ylabel=r"$f_{s,\tau}$ (%)" if compact else r"$|\tau_{s,t}|/(|\tau_{f,t}|+|\tau_{s,t}|)$ (%)",
                xlim=xlim, ylim=(0.0, 105.0))
    ax_frac.grid(alpha=0.2)

    # 可选：右列次坐标叠加 Shields 数或底床应力
    if STRESS_RIGHT_EXTRA_COL and has_col_any(table, (STRESS_RIGHT_EXTRA_COL,)):
        ex = col(table, STRESS_RIGHT_EXTRA_COL)[order][m]
        ax_er = ax_frac.twinx()
        l_frac += ax_er.plot(xs, ex, "--", color=STRESS_COLORS["fluid"], lw=lw_main - 0.1,
                             label=STRESS_RIGHT_EXTRA_LABEL)
        ax_er.set_ylabel(STRESS_RIGHT_EXTRA_LABEL, color=STRESS_COLORS["fluid"])
        ax_er.tick_params(axis="y", labelcolor=STRESS_COLORS["fluid"])
        if ylim_extra is not None:
            ax_er.set_ylim(ylim_extra)
        if compact:
            ax_er.yaxis.set_major_locator(MaxNLocator(nbins=4))

    front_h = []
    if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
        ax_tau.axvline(fx, color=STRESS_COLORS["front"], ls=":", lw=lw_front)
        ax_frac.axvline(fx, color=STRESS_COLORS["front"], ls=":", lw=lw_front)
        front_h = [Line2D([], [], color=STRESS_COLORS["front"], ls=":", lw=lw_front,
                          label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front")]

    if compact:
        ax_tau.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_frac.set_yticks([0, 25, 50, 75, 100])
        for ax_x in (ax_tau, ax_frac):
            ax_x.xaxis.set_major_locator(MaxNLocator(nbins=5))

    if show_xlabel:
        ax_tau.set_xlabel(r"Streamwise position $x$ (m)")
        ax_frac.set_xlabel(r"Streamwise position $x$ (m)")

    return l_tau, l_frac, front_h


def export_interfacial_stress(tables, times, front_rows, fx_map, out: Path):
    if not any("tau_f_tangent_Pa_a008" in tb[1] and "tau_s_tangent_Pa_a008" in tb[1] for tb in tables):
        return
    sdir = out / "interfacial_stress"
    sdir.mkdir(parents=True, exist_ok=True)
    dist = np.linspace(0, HEATMAP_DIST_MAX, HEATMAP_NX)

    # 1. 原时空热图
    grid = np.array([
        interpolate_valid(col(tb, "distance_behind_head_m"), _stress_components(tb)[3], dist)
        for tb in tables
    ])
    draw_heatmap_grid(
        grid, dist, times, "solid_stress_fraction_a008_heatmap.png", "PuBuGn",
        r"$|\tau_{s,t}|/(|\tau_{f,t}|+|\tau_{s,t}|)$ (%)",
        r"Solid shear-stress fraction at $\alpha_s = 0.08$", sdir,
        vmin=0.0, vmax=100.0, front_rows=front_rows, contour_levels=[50.0],
    )

    # 2. 论文 4×2 界面切应力拼图（10, 14, 16, 24 s；16×12 cm；底部统一图例）
    if PANEL_TIMES:
        t_to_tb = {float(t): tb for t, tb in zip(times, tables)}
        picked = [float(t) for t in PANEL_TIMES if float(t) in t_to_tb]
        if picked:
            if STRESS_YLIM_PA is not None:
                ylim_tau = STRESS_YLIM_PA
            else:
                tau_vals = []
                for t in picked:
                    tb = t_to_tb[t]
                    xlim = head_window_of(tb)
                    x = col(tb, "x_m")
                    m = np.isfinite(x) & (x >= xlim[0]) & (x <= xlim[1])
                    tf, ts, ttot, _ = _stress_components(tb)
                    tau_vals.extend([tf[m], ts[m], ttot[m]])
                ylim_tau = _padded_ylim(tau_vals, pad_bottom=0.08, pad_top=0.12, min_span=0.5)
                if STRESS_USE_ABS:
                    ylim_tau = (0.0, ylim_tau[1])

            ylim_extra = None
            if STRESS_RIGHT_EXTRA_COL:
                ex_vals = []
                for t in picked:
                    tb = t_to_tb[t]
                    if has_col_any(tb, (STRESS_RIGHT_EXTRA_COL,)):
                        xlim = head_window_of(tb)
                        x = col(tb, "x_m")
                        m = np.isfinite(x) & (x >= xlim[0]) & (x <= xlim[1])
                        ex_vals.append(col(tb, STRESS_RIGHT_EXTRA_COL)[m])
                if ex_vals:
                    ylim_extra = _padded_ylim(ex_vals, pad_bottom=0.08, pad_top=0.12, min_span=0.1)

            rc_grid = FONT_RC_4ROW if len(picked) >= 4 else FONT_RC_3ROW
            with plt.rc_context(rc_grid):
                fig, axes = plt.subplots(len(picked), 2, figsize=FIG_SIZE_IN)
                axes = np.atleast_2d(axes)
                leg_handles = []
                for i, t in enumerate(picked):
                    tb = t_to_tb[t]
                    l_tau, l_frac, front_h = _draw_stress_pair(
                        axes[i, 0], axes[i, 1], tb, fx_map.get(t, np.nan),
                        ylim_tau=ylim_tau, ylim_extra=ylim_extra,
                        show_xlabel=(i == len(picked) - 1), compact=True,
                    )
                    axes[i, 0].set_title(rf"({chr(97 + 2 * i)}) $t = {t:g}$ s", loc="left")
                    axes[i, 1].set_title(rf"({chr(98 + 2 * i)}) $t = {t:g}$ s", loc="left")
                    if i == 0:
                        ref_50 = [Line2D([], [], color=STRESS_COLORS["total"], ls="--", lw=0.85,
                                         label="50% transition")]
                        leg_handles = l_tau + l_frac + ref_50 + front_h

                ncol = 3 if len(leg_handles) >= 6 else len(leg_handles)
                fig.legend(
                    leg_handles, [h.get_label() for h in leg_handles],
                    loc="lower center", bbox_to_anchor=(0.5, 0.004),
                    ncol=ncol, frameon=False, handlelength=1.6, columnspacing=1.0,
                )
                bottom_pad = 0.09 if len(leg_handles) >= 6 else 0.055
                save_plot(
                    fig, "fig4_12_interfacial_stress_4panel.png", sdir,
                    tight_kw={"pad": 0.30, "h_pad": 0.35, "w_pad": 0.45, "rect": [0, bottom_pad, 1, 1]},
                )

SHEAR_UNIFIED_YLIM = False   # False=各行自适应纵轴；True=4行强制统一纵轴
SHIELDS_CRIT_REF = None      # 可选：临界 Shields 数参考线，如 0.05；None=不画


SHEAR_UNIFIED_YLIM = False   # False=各行自适应双纵轴；True=4行分别统一左右两纵轴上限


SHEAR_PANEL_COLORS = {
    "I_L": "#15445E",     # 深海蓝
    "E_bed": "#659ABA",   # 雾霾蓝
    "bed": "#1F6E5C",     # 深松绿（0.57 界面）
    "upper": "#D18A3B",   # 暖赭黄（0.08 界面）
    "front": "#C81D25",   # 正深红（全场唯一红线：3 mm 前锋）
}
SHEAR_LOG_FLOOR = 1e-3        # 对数坐标下限滤波，防止近零值拉穿 y 轴
SHEAR_UNIFIED_YLIM = True     # True=4行右列统一对数纵轴，便于纵向对比量级
SHIELDS_CRIT_REF = None       # 可选：临界 Shields 数参考线，如 0.05；None=不画


SHEAR_PANEL_COLORS = {
    "bed": "#15445E",     # 深松绿：alpha_s = 0.57 界面 (E_0.57, theta_0.57)
    "upper": "#659ABA",   # 暖赭黄：alpha_s = 0.08 界面 (E_0.08, theta_0.08)
    "fill": "#1FB2EC67",    # 两曲线间半透明填充：Delta I_L = E_0.57 - E_0.08
    "front": "#C81D25",   # 正深红：全场唯一红线 (3 mm 前锋)
}
SHEAR_LOG_FLOOR = 1e-3        # 对数坐标下限滤波，防止近零值拉穿 y 轴
SHEAR_UNIFIED_YLIM = True     # True=4行右列统一对数纵轴，便于纵向对比量级
SHIELDS_CRIT_REF = None       # 可选：临界 Shields 数参考线，如 0.05；None=不画


# SHEAR_SCALE_MODE = "linear"   # "linear"（各行线性单轴） | "log_tight"（各行收紧对数） | "log_unified"（4行统一对数）


SHEAR_SCALE_MODE = "log_tight"   # "linear"（各行线性单轴） | "log_tight"（各行收紧对数） | "log_unified"（4行统一对数）
CSV_IS_T_MINUS_0 = False       # True=上游CSV的 E_bed_cum_m 已改为 t-0；False=CSV仍是 0-t，绘图时自动取负


STORAGE_SHEAR_TIMES = (8, 12, 14, 16, 18, 24)      # 6×2 展示的 6 个时刻，按需修改
FIG_SIZE_6ROW_IN = (16.0 / 2.54, 17.5 / 2.54)      # 16 cm × 17.5 cm，保持与 4×2 相同的单行纵横比
                        


def export_storage_shear_4panel(tables, times, fx_map, out: Path):
    """6×2 界面定义对比图：左列 Delta I_0.57 vs Delta I_0.08（填充区=Delta I_L），右列 theta_0.57 vs theta_0.08。"""
    target_times = STORAGE_SHEAR_TIMES if STORAGE_SHEAR_TIMES else CUM_SPATIAL_TIMES
    if not target_times:
        return
    if not any(
        has_col_any(tb, ("shields_tangent_a057",)) and has_col_any(tb, ("shields_tangent_a008",))
        for tb in tables
    ):
        print("提示：CSV 缺少 shields_tangent_a057 或 shields_tangent_a008 列，跳过 Fig. 4.11 拼图。")
        return

    picked = []
    for t_target in target_times:
        idx = _find_time_index(times, t_target)
        if idx is not None and idx not in picked:
            picked.append(idx)
    if not picked:
        return

    # 仅在 log_unified 模式下预先统计全部行统一对数纵轴范围
    ylim_sh_global = None
    if SHEAR_SCALE_MODE == "log_unified":
        pos_vals = []
        for idx in picked:
            tb = tables[idx]
            x = col(tb, "x_m")
            hx = head_x_of(tb)
            m = np.isfinite(x) & (x >= INLET_EXCLUDE_X_M - 1e-9) & (x <= (hx + 0.12 if np.isfinite(hx) else np.inf))
            for cname in ("shields_tangent_a057", "shields_tangent_a008"):
                v = col(tb, cname)[m]
                pos_vals.append(v[np.isfinite(v) & (v >= SHEAR_LOG_FLOOR)])
        cat = np.concatenate(pos_vals) if pos_vals else np.array([1e-2, 10.0])
        if cat.size:
            lo = 10.0 ** np.floor(np.log10(max(float(np.percentile(cat, 2)), SHEAR_LOG_FLOOR)))
            hi = 10.0 ** np.ceil(np.log10(float(np.max(cat)) * 1.4))
            ylim_sh_global = (lo, hi)

    nrows = len(picked)
    figsize = FIG_SIZE_6ROW_IN if nrows >= 5 else FIG_SIZE_IN
    rect_bottom = 0.042 if nrows >= 5 else 0.06
    rc_grid = FONT_RC_4ROW if nrows >= 4 else FONT_RC_3ROW

    with plt.rc_context(rc_grid):
        fig, axes = plt.subplots(nrows, 2, figsize=figsize)
        axes = np.atleast_2d(axes)

        for i, idx in enumerate(picked):
            tb, t = tables[idx], float(times[idx])
            ax_l, ax_r = axes[i, 0], axes[i, 1]

            x_raw = col(tb, "x_m")
            order = np.argsort(x_raw, kind="stable")
            x_all = x_raw[order]
            hx = head_x_of(tb)
            xmax = min(float(np.nanmax(x_all)), hx + 0.12) if np.isfinite(hx) else float(np.nanmax(x_all))
            xlim = (INLET_EXCLUDE_X_M, max(xmax, INLET_EXCLUDE_X_M + 0.2))
            m = np.isfinite(x_all) & (x_all >= xlim[0] - 1e-9) & (x_all <= xlim[1] + 1e-9)
            xs = x_all[m]

            # 左列数据（t - 0，正为增积、负为侵蚀）：Delta I_0.08 = Delta I_0.57 + Delta I_L
            raw_bed = col(tb, "E_bed_cum_m")[order][m] * 1e3
            dI_057 = raw_bed if CSV_IS_T_MINUS_0 else -raw_bed
            i_L = col(tb, "I_L_m")[order][m] * 1e3
            dI_008 = dI_057 + i_L

            # 左列绘图
            ax_l.axhline(0.0, color="#333333", lw=0.65, zorder=2)
            valid_fill = np.isfinite(dI_057) & np.isfinite(dI_008)
            ax_l.fill_between(
                xs, dI_057, dI_008, where=valid_fill,
                color=SHEAR_PANEL_COLORS["fill"], alpha=0.18, linewidth=0, zorder=1,
            )
            ax_l.plot(xs, dI_057, "-", color=SHEAR_PANEL_COLORS["bed"], lw=1.2, zorder=3)
            ax_l.plot(xs, dI_008, "--", color=SHEAR_PANEL_COLORS["upper"], lw=1.15, zorder=3)
            ax_l.set(ylabel=r" $\Delta I$ (mm)", xlim=xlim)
            ax_l.set_ylim(_padded_ylim([dI_057, dI_008], pad_bottom=0.09, pad_top=0.14, min_span=0.8))
            ax_l.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax_l.grid(alpha=0.2)

            # 右列数据与绘图：直接读取 shields_tangent_a057 与 shields_tangent_a008
            sh_057 = col(tb, "shields_tangent_a057")[order][m]
            sh_008 = col(tb, "shields_tangent_a008")[order][m]

            if SHEAR_SCALE_MODE == "linear":
                ax_r.plot(xs, sh_057, "-", color=SHEAR_PANEL_COLORS["bed"], lw=1.2, zorder=3)
                ax_r.plot(xs, sh_008, "--", color=SHEAR_PANEL_COLORS["upper"], lw=1.15, zorder=3)
                ax_r.set(ylabel=r"Shields $\theta$", xlim=xlim)
                ymax_r = _padded_ylim([sh_057, sh_008], pad_bottom=0.0, pad_top=0.14, min_span=0.1)[1]
                ax_r.set_ylim(0.0, ymax_r)
                ax_r.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax_r.grid(alpha=0.2)
            else:
                floor = (1e-3 if t >= 20.0 else 1e-2) if SHEAR_SCALE_MODE == "log_tight" else SHEAR_LOG_FLOOR
                sh_057_log = np.where(sh_057 >= floor, sh_057, np.nan)
                sh_008_log = np.where(sh_008 >= floor, sh_008, np.nan)
                ax_r.plot(xs, sh_057_log, "-", color=SHEAR_PANEL_COLORS["bed"], lw=1.2, zorder=3)
                ax_r.plot(xs, sh_008_log, "--", color=SHEAR_PANEL_COLORS["upper"], lw=1.15, zorder=3)
                ax_r.set(yscale="log", ylabel=r"Shields $\theta$", xlim=xlim)
                if SHEAR_SCALE_MODE == "log_tight":
                    ax_r.set_ylim(floor, 10.0 if t >= 20.0 else 3.0)
                elif ylim_sh_global is not None:
                    ax_r.set_ylim(ylim_sh_global)
                ax_r.grid(alpha=0.22, which="major")
                ax_r.grid(alpha=0.08, which="minor")

            if SHIELDS_CRIT_REF is not None:
                ax_r.axhline(SHIELDS_CRIT_REF, color="#666666", ls="-.", lw=0.75)

            # 3 mm 前锋竖线
            fx = fx_map.get(t, np.nan)
            if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
                ax_l.axvline(fx, color=SHEAR_PANEL_COLORS["front"], ls=":", lw=1.15, zorder=5)
                ax_r.axvline(fx, color=SHEAR_PANEL_COLORS["front"], ls=":", lw=1.15, zorder=5)

            for ax_i in (ax_l, ax_r):
                ax_i.xaxis.set_major_locator(MaxNLocator(nbins=5))

            ax_l.set_title(rf"({chr(97 + 2 * i)}) $t = {t:g}$ s", loc="left")
            ax_r.set_title(rf"({chr(98 + 2 * i)}) $t = {t:g}$ s", loc="left")
            if i == nrows - 1:
                ax_l.set_xlabel(r"Streamwise position $x$ (m)")
                ax_r.set_xlabel(r"Streamwise position $x$ (m)")

        # 底部统一单行图例（左右两列共用界面配色与线型）
        handles = [
            Line2D([], [], color=SHEAR_PANEL_COLORS["bed"], ls="-", lw=1.2,
                   label=r"$\alpha_s = 0.57$ ($\Delta I_{0.57},\,\theta_{0.57}$)"),
            Line2D([], [], color=SHEAR_PANEL_COLORS["upper"], ls="--", lw=1.15,
                   label=r"$\alpha_s = 0.08$ ($\Delta I_{0.08},\,\theta_{0.08}$)"),
            Patch(facecolor=SHEAR_PANEL_COLORS["fill"], alpha=0.18, edgecolor="none",
                  label=r"Sheet-flow storage $\Delta I_L = \Delta I_{0.08} - \Delta I_{0.57}$"),
            Line2D([], [], color=SHEAR_PANEL_COLORS["front"], ls=":", lw=1.15,
                   label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front"),
        ]
        fig.legend(
            handles, [h.get_label() for h in handles],
            loc="lower center", bbox_to_anchor=(0.5, 0.003),
            ncol=4, frameon=False, handlelength=1.6, columnspacing=1.0,
            fontsize=rc_grid["font.size"],
        )
        fig.align_ylabels(axes[:, 0])
        fig.align_ylabels(axes[:, 1])
        save_plot(
            fig, "fig4_11_storage_shear_6panel.png", out,
            tight_kw={"pad": 0.30, "h_pad": 0.30, "w_pad": 0.45, "rect": [0, rect_bottom, 1, 1]},
        )
        # ==============================================================================
# 新增：片流层水平输运分解 (I_L, u_sL_mean) 与通量/动量 (q_sL, M_sL) 拼图
# ==============================================================================
TRANSPORT_PANEL_TIMES = (8, 12, 14, 16, 18, 24)   # 与 Fig. 4.11 对齐；改 4 个时刻自动用 16×12 cm
TRANSPORT_MIN_IL_MM = 0.10                         # I_L 低于此阈值时不画 u_sL_mean，滤除前锋前近零分母噪声
TRANSPORT_UNIFIED_YLIM = False                     # False=各行自适应纵轴；True=全部行统一纵轴
TRANSPORT_COLORS = {
    "I_L": "#15445E",     # 深海蓝（左列左轴）
    "u_sL": "#D18A3B",    # 暖赭黄（左列右轴）
    "q_sL": "#1F6E5C",    # 深松绿（右列左轴）
    "M_sL": "#659ABA",    # 雾霾蓝（右列右轴）
    "front": "#C81D25",   # 正深红（全场唯一红线：3 mm 前锋）
}


# ==============================================================================
# 片流层水平输运分解 (I_L, u_sL_mean) 与固相水平通量 (q_sL) 4×2 拼图
# ==============================================================================
TRANSPORT_PANEL_TIMES = (10, 14, 16, 24)           # 4×2，与 Fig. 4.9/4.10 对齐（16 × 12 cm）
TRANSPORT_MIN_IL_MM = 0.10                         # I_L 低于此阈值时不画 u_sL_mean，滤除前锋前近零分母噪声
TRANSPORT_UNIFIED_YLIM = False                     # False=各行自适应纵轴；True=全部行统一纵轴
TRANSPORT_COLORS = {
    "I_L": "#15445E",     # 深海蓝（左列左轴）
    "u_sL": "#D18A3B",    # 暖赭黄（左列右轴）
    "q_sL": "#1F6E5C",    # 深松绿（右列单轴）
    "front": "#C81D25",   # 正深红（全场唯一红线：3 mm 前锋）
}


# ==============================================================================
# 片流层水平输运分解 (I_L, u_sL_mean) 与固相水平通量 (q_sL) 4×2 拼图
# ==============================================================================
TRANSPORT_PANEL_TIMES = (10, 14, 16, 24)           # 4×2，与 Fig. 4.9/4.10 对齐（16 × 12 cm）
TRANSPORT_MIN_IL_MM = 0.10                         # I_L 低于此阈值时不画 u_sL_mean，滤除前锋前近零分母噪声
TRANSPORT_UNIFIED_YLIM = False                     # False=各行自适应纵轴；True=全部行统一纵轴
TRANSPORT_COLORS = {
    "I_L": "#15445E",     # 深海蓝（左列左轴）
    "u_sL": "#D18A3B",    # 暖赭黄（左列右轴）
    "q_sL": "#1F6E5C",    # 深松绿（右列单轴）
    "front": "#C81D25",   # 正深红（全场唯一红线：3 mm 前锋）
}


# ==============================================================================
# 片流层水平输运分解 (I_L, u_sL_mean) 与固相水平通量 (q_sL) 4×2 拼图（统一 SI 单位）
# ==============================================================================
TRANSPORT_PANEL_TIMES = (10, 14, 16, 24)           # 4×2，与 Fig. 4.9/4.10 对齐（16 × 12 cm）
TRANSPORT_MIN_IL_M = 1e-4                          # I_L < 1e-4 m 时屏蔽 u_sL_mean，滤除前锋前近零分母噪声
TRANSPORT_IL_EXP = -3                              # 左列左轴 I_L (m) 科学计数法指数：×10^-3
TRANSPORT_Q_EXP = -4                               # 右列左轴 q_sL (m^2 s^-1) 科学计数法指数：×10^-4
TRANSPORT_UNIFIED_YLIM = False                     # False=各行自适应纵轴；True=全部行统一纵轴
TRANSPORT_COLORS = {
    "I_L": "#15445E",     # 深海蓝（左列左轴）
    "u_sL": "#D18A3B",    # 暖赭黄（左列右轴）
    "q_sL": "#1F6E5C",    # 深松绿（右列单轴）
    "front": "#C81D25",   # 正深红（全场唯一红线：3 mm 前锋）
}


def export_sheetflow_transport_panel(tables, times, fx_map, out: Path):
    """4×2 片流层输运诊断图（统一 m / s 单位）：左列 I_L 与 u_sL_mean，右列单轴 q_sL。"""
    target_times = TRANSPORT_PANEL_TIMES if TRANSPORT_PANEL_TIMES else PANEL_TIMES
    if not target_times:
        return
    if not any(has_col_any(tb, ("I_L_m",)) and has_col_any(tb, ("q_sL_m2_s", "F_L_m2_s")) for tb in tables):
        print("提示：CSV 缺少 I_L_m 或 q_sL_m2_s 列，跳过片流输运拼图。")
        return

    picked = []
    for t_target in target_times:
        idx = _find_time_index(times, t_target)
        if idx is not None and idx not in picked:
            picked.append(idx)
    if not picked:
        return

    s_iL = 10.0 ** (-TRANSPORT_IL_EXP)
    s_q = 10.0 ** (-TRANSPORT_Q_EXP)

    # 预先提取各时刻数据（均按 SI 单位提取，再乘以 10^-exp 显示）
    series = []
    for idx in picked:
        tb, t = tables[idx], float(times[idx])
        x_raw = col(tb, "x_m")
        order = np.argsort(x_raw, kind="stable")
        x_all = x_raw[order]
        hx = head_x_of(tb)
        xmax = min(float(np.nanmax(x_all)), hx + 0.12) if np.isfinite(hx) else float(np.nanmax(x_all))
        xlim = (INLET_EXCLUDE_X_M, max(xmax, INLET_EXCLUDE_X_M + 0.2))
        m = np.isfinite(x_all) & (x_all >= xlim[0] - 1e-9) & (x_all <= xlim[1] + 1e-9)

        iL_m = col(tb, "I_L_m")[order][m]
        q_m2s = col_any(tb, ("q_sL_m2_s", "F_L_m2_s"))[order][m]
        if has_col_any(tb, ("u_sL_mean_m_s",)):
            u_ms = col(tb, "u_sL_mean_m_s")[order][m].astype(float, copy=True)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                u_ms = np.where(iL_m > 1e-12, q_m2s / iL_m, np.nan)
        u_ms[iL_m < TRANSPORT_MIN_IL_M] = np.nan

        series.append(dict(t=t, xs=x_all[m], xlim=xlim, iL=iL_m * s_iL, u=u_ms, q=q_m2s * s_q))

    ylim_g = {}
    if TRANSPORT_UNIFIED_YLIM:
        ylim_g["iL"] = (0.0, _padded_ylim([s["iL"] for s in series], pad_bottom=0.0, pad_top=0.14, min_span=0.5)[1])
        ylim_g["u"] = _padded_ylim([s["u"] for s in series], pad_bottom=0.08, pad_top=0.14, min_span=0.05)
        ylim_g["q"] = _padded_ylim([s["q"] for s in series], pad_bottom=0.08, pad_top=0.14, min_span=0.5)

    nrows = len(series)
    figsize = FIG_SIZE_6ROW_IN if nrows >= 5 else FIG_SIZE_IN
    rect_bottom = 0.042 if nrows >= 5 else 0.06
    rc_grid = FONT_RC_4ROW if nrows >= 4 else FONT_RC_3ROW
    exp_fs = 7.2

    with plt.rc_context(rc_grid):
        fig, axes = plt.subplots(nrows, 2, figsize=figsize)
        axes = np.atleast_2d(axes)
        axes_lr = []

        for i, s in enumerate(series):
            ax_l, ax_r = axes[i, 0], axes[i, 1]
            xs, xlim, t = s["xs"], s["xlim"], s["t"]

            
            # ---- left列：单轴 q_sL (m^2 s^-1，左上角 ×10^-4) ----
            if np.isfinite(s["u"]).any() and np.nanmin(s["u"]) < 0.0:
                ax_l.axhline(0.0, color=TRANSPORT_COLORS["u_sL"], ls="-.", lw=0.55, alpha=0.55)

            ax_l.plot(xs, s["u"], "--", color=TRANSPORT_COLORS["u_sL"], lw=1.15, zorder=4)
            ax_l.set_ylabel(r"$\bar{u}_{s,L}$ ($\mathrm{m\,s^{-1}}$)", color=TRANSPORT_COLORS["u_sL"])
            ax_l.tick_params(axis="y", labelcolor=TRANSPORT_COLORS["u_sL"])
            u_lim = ylim_g.get("u") or _padded_ylim([s["u"]], pad_bottom=0.08, pad_top=0.14, min_span=0.05)
            ax_l.set_ylim(min(0.0, u_lim[0]), u_lim[1])
            # ---- right列：I_L (m，左上角 ×10^-3) 与 u_sL_mean (m/s) ----
            ax_lr = ax_l.twinx()
            axes_lr.append(ax_lr)
            ax_lr.plot(xs, s["iL"], "-", color=TRANSPORT_COLORS["I_L"], lw=1.2, zorder=3)
            ax_lr.set_ylabel(r"$I_L$ (m)", color=TRANSPORT_COLORS["I_L"])
            ax_lr.tick_params(axis="y", labelcolor=TRANSPORT_COLORS["I_L"])
            ax_lr.set_xlim(xlim)
            ax_lr.set_ylim(ylim_g.get("iL") or (
                0.0, _padded_ylim([s["iL"]], pad_bottom=0.0, pad_top=0.14, min_span=0.5)[1]
            ))
            ax_lr.text(1.0, 1.02, rf"$\times 10^{{{TRANSPORT_IL_EXP}}}$",
                      transform=ax_l.transAxes, ha="right", va="bottom",
                      fontsize=exp_fs, color=TRANSPORT_COLORS["I_L"])
            ax_lr.grid(alpha=0.2)

      
            

            
            if np.isfinite(s["q"]).any() and np.nanmin(s["q"]) < 0.0:
                ax_r.axhline(0.0, color="#333333", lw=0.6)
            ax_r.plot(xs, s["q"], "-", color=TRANSPORT_COLORS["q_sL"], lw=1.25, zorder=3)
            ax_r.set(ylabel=r"$q_{s,L}$ ($\mathrm{m^2\,s^{-1}}$)", xlim=xlim)
            q_lim = ylim_g.get("q") or _padded_ylim([s["q"]], pad_bottom=0.08, pad_top=0.14, min_span=0.5)
            ax_r.set_ylim(min(0.0, q_lim[0]), q_lim[1])
            ax_r.text(1.0, 1.02, rf"$\times 10^{{{TRANSPORT_Q_EXP}}}$",
                      transform=ax_r.transAxes, ha="right", va="bottom",
                      fontsize=exp_fs, color=TRANSPORT_COLORS["q_sL"])
            ax_r.grid(alpha=0.2)

            # 3 mm 前锋竖线
            fx = fx_map.get(t, np.nan)
            if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
                ax_l.axvline(fx, color=TRANSPORT_COLORS["front"], ls=":", lw=1.15, zorder=5)
                ax_r.axvline(fx, color=TRANSPORT_COLORS["front"], ls=":", lw=1.15, zorder=5)

            for ax_y in (ax_l, ax_lr, ax_r):
                ax_y.yaxis.set_major_locator(MaxNLocator(nbins=4))
            for ax_x in (ax_l, ax_r):
                ax_x.xaxis.set_major_locator(MaxNLocator(nbins=5))

            ax_l.set_title(rf"({chr(97 + 2 * i)}) $t = {t:g}$ s", loc="left")
            ax_r.set_title(rf"({chr(98 + 2 * i)}) $t = {t:g}$ s", loc="left")
            if i == nrows - 1:
                ax_l.set_xlabel(r"Streamwise position $x$ (m)")
                ax_r.set_xlabel(r"Streamwise position $x$ (m)")

        handles = [
            Line2D([], [], color=TRANSPORT_COLORS["I_L"], ls="-", lw=1.2,
                   label=r"Storage $I_L$"),
            Line2D([], [], color=TRANSPORT_COLORS["u_sL"], ls="--", lw=1.15,
                   label=r"Mean velocity $\bar{u}_{s,L}$"),
            Line2D([], [], color=TRANSPORT_COLORS["q_sL"], ls="-", lw=1.25,
                   label=r"Solid flux $q_{s,L} = I_L\bar{u}_{s,L}$"),
            Line2D([], [], color=TRANSPORT_COLORS["front"], ls=":", lw=1.15,
                   label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front"),
        ]
        fig.legend(
            handles, [h.get_label() for h in handles],
            loc="lower center", bbox_to_anchor=(0.5, 0.004),
            ncol=4, frameon=False, handlelength=1.6, columnspacing=1.0,
            fontsize=rc_grid["font.size"],
        )
        fig.align_ylabels(axes[:, 0])
        fig.align_ylabels(axes[:, 1])
        fig.align_ylabels(axes_lr)
        save_plot(
            fig, f"fig4_12_sheetflow_transport_{nrows}panel.png", out,
            tight_kw={"pad": 0.30, "h_pad": 0.32, "w_pad": 0.45, "rect": [0, rect_bottom, 1, 1]},
        )
# ==============================================================================
# 新增：双追赶过程轨迹与相对间距验证 (x_f, x_L, x_q, x_M) + 主次峰切换诊断
# ==============================================================================
CATCHUP_RHO_S = 1530.0          # 与 config.py 中 rho_s 保持一致 (kg/m^3)，用于动量通量量级核验
CATCHUP_TMIN = 4.0              # 仅追赶轨迹图从 4 s 起画（避开 t=2 s 尚在入口剔除区 x<0.30 m 内）
CATCHUP_PEAK_MIN_SEP_M = 0.15   # 主次局部峰的最小间距 (m)
CATCHUP_SECONDARY_RATIO = 0.50  # 次峰 >= 主峰此比例时在图 (a) 用空心符号标出，提示潜在峰切换
CATCHUP_COLORS = {
    "xf": "#15445E",   # 深海蓝：Current head x_f
    "xL": "#b0101a",   # 正深红：3 mm sheet-flow front x_L
    "xq": "#e08232",   # 深松绿：Max solid flux x_q
    "xM": "#659aba",   # 暖赭黄：Max momentum flux x_M
}


def _find_top_local_peaks(xs: np.ndarray, vals: np.ndarray, min_sep_m: float = 0.15):
    """返回 (x1, v1, x2, v2)：主峰与间距 >= min_sep_m 的最强次局部峰。"""
    good = np.isfinite(xs) & np.isfinite(vals)
    if np.count_nonzero(good) < 3:
        return np.nan, np.nan, np.nan, np.nan
    xx, vv = xs[good], vals[good]
    # 找所有局部极大值（含边界点以防峰值紧贴窗口边缘）
    cand = []
    if vv[0] > vv[1] and vv[0] > 0.0:
        cand.append(0)
    mid = np.flatnonzero((vv[1:-1] >= vv[:-2]) & (vv[1:-1] > vv[2:]) & (vv[1:-1] > 0.0)) + 1
    cand.extend(mid.tolist())
    if vv[-1] > vv[-2] and vv[-1] > 0.0:
        cand.append(len(vv) - 1)
    if not cand:
        idx = int(np.argmax(vv))
        return (float(xx[idx]), float(vv[idx]), np.nan, np.nan) if vv[idx] > 0.0 else (np.nan,) * 4

    cand.sort(key=lambda k: vv[k], reverse=True)
    x1, v1 = float(xx[cand[0]]), float(vv[cand[0]])
    x2, v2 = np.nan, np.nan
    for k in cand[1:]:
        if abs(float(xx[k]) - x1) >= min_sep_m:
            x2, v2 = float(xx[k]), float(vv[k])
            break
    return x1, v1, x2, v2


def export_catchup_trajectories(tables, times, fx_map, out: Path):
    """2×1 双追赶验证图：(a) x_f, x_L, x_q, x_M 随 t 演化；(b) x_f-x_L, x_L-x_q, x_L-x_M 随 t 演化。"""
    if not any(has_col_any(tb, ("M_sL_N_m",)) and has_col_any(tb, ("q_sL_m2_s", "F_L_m2_s")) for tb in tables):
        print("提示：CSV 缺少 M_sL_N_m 或 q_sL_m2_s 列，跳过双追赶轨迹图。")
        return

    records = []
    print(f"[动量通量与峰值切换自检 | rho_s = {CATCHUP_RHO_S:g} kg/m^3]")
    for t, tb in zip(times, tables):
        t = float(t)
        if t < CATCHUP_TMIN - 1e-9:
            continue
        x_raw = col(tb, "x_m")
        order = np.argsort(x_raw, kind="stable")
        x_all = x_raw[order]
        xf = head_x_of(tb)
        xL = fx_map.get(t, np.nan)

        xmax = xf if np.isfinite(xf) else float(np.nanmax(x_all))
        m = np.isfinite(x_all) & (x_all >= INLET_EXCLUDE_X_M - 1e-9) & (x_all <= xmax + 1e-9)
        xs = x_all[m]

        q_m2s = col_any(tb, ("q_sL_m2_s", "F_L_m2_s"))[order][m]
        M_Nm = col(tb, "M_sL_N_m")[order][m]
        iL_m = col(tb, "I_L_m")[order][m]

        xq, q1, xq2, q2 = _find_top_local_peaks(xs, q_m2s, CATCHUP_PEAK_MIN_SEP_M)
        xM, M1, xM2, M2 = _find_top_local_peaks(xs, M_Nm, CATCHUP_PEAK_MIN_SEP_M)

        # Cauchy-Schwarz 动量修正系数核验: beta_M = M / (rho_s * q^2 / I_L) >= 1
        beta_M = np.nan
        if np.isfinite(xM):
            kM = int(np.argmin(np.abs(xs - xM)))
            if iL_m[kM] > 1e-9 and abs(q_m2s[kM]) > 1e-12:
                beta_M = float(M_Nm[kM] / (CATCHUP_RHO_S * (q_m2s[kM] ** 2) / iL_m[kM]))

        q_ratio = (q2 / q1) if (np.isfinite(q1) and q1 > 0 and np.isfinite(q2)) else np.nan
        M_ratio = (M2 / M1) if (np.isfinite(M1) and M1 > 0 and np.isfinite(M2)) else np.nan
        records.append(dict(
            time_s=t, x_f_m=xf, x_L_m=xL, x_q_m=xq, x_M_m=xM,
            xf_minus_xL_m=xf - xL, xL_minus_xq_m=xL - xq, xL_minus_xM_m=xL - xM,
            q_max_cm2_s=q1 * 1e4 if np.isfinite(q1) else np.nan,
            x_q2_m=xq2, q2_over_q1=q_ratio,
            M_max_N_m=M1, x_M2_m=xM2, M2_over_M1=M_ratio,
            beta_M_at_peak=beta_M,
        ))
        print(
            f"  t={t:4.0f}s | x_f={xf:.3f}, x_L={xL:.3f}, x_q={xq:.3f} (2nd:{xq2:.3f}, r={q_ratio:.2f}), "
            f"x_M={xM:.3f} (2nd:{xM2:.3f}, r={M_ratio:.2f}) | M_max={M1:.4f} N/m, beta_M={beta_M:.2f}"
        )

    write_records(out / "catchup_peak_tracking.csv", records)

    tt = np.array([r["time_s"] for r in records])
    xf = np.array([r["x_f_m"] for r in records])
    xL = np.array([r["x_L_m"] for r in records])
    xq = np.array([r["x_q_m"] for r in records])
    xM = np.array([r["x_M_m"] for r in records])
    xq2 = np.array([r["x_q2_m"] if (np.isfinite(r["q2_over_q1"]) and r["q2_over_q1"] >= CATCHUP_SECONDARY_RATIO) else np.nan for r in records])
    xM2 = np.array([r["x_M2_m"] if (np.isfinite(r["M2_over_M1"]) and r["M2_over_M1"] >= CATCHUP_SECONDARY_RATIO) else np.nan for r in records])

    with plt.rc_context(FONT_RC):
        fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_IN, sharex=True)

        # (a) 四个特征位置随时间演化
        ax = axes[0]
        ax.plot(tt, xf, "o-", color=CATCHUP_COLORS["xf"], lw=1.45, ms=3.8, label=r"Current head $x_f$")
        ax.plot(tt, xL, "s-", color=CATCHUP_COLORS["xL"], lw=1.45, ms=3.8, label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front $x_L$")
        ax.plot(tt, xq, "^-", color=CATCHUP_COLORS["xq"], lw=1.35, ms=4.0, label=r"Max solid flux $x_q$")
        ax.plot(tt, xM, "d-", color=CATCHUP_COLORS["xM"], lw=1.35, ms=3.6, label=r"Max momentum flux $x_M$")
        # if np.isfinite(xq2).any():
        #     ax.plot(tt, xq2, "^", mfc="none", mec=CATCHUP_COLORS["xq"], mew=0.85, ms=3.8, alpha=0.65,
        #             label=r"Secondary $x_q$ ($\geq 0.5\,q_{\max}$)")
        # if np.isfinite(xM2).any():
        #     ax.plot(tt, xM2, "d", mfc="none", mec=CATCHUP_COLORS["xM"], mew=0.85, ms=3.5, alpha=0.65,
        #             label=r"Secondary $x_M$ ($\geq 0.5\,M_{\max}$)")
        ax.set(ylabel=r"Streamwise position $x$ (m)")
        ax.set_title("(a)", loc="left")
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                  loc="upper left", ncol=2, handlelength=1.7, columnspacing=1.0)
        ax.grid(alpha=0.22)

        # (b) 相对间距随时间演化
        ax = axes[1]
        d_fL = xf - xL
        d_Lq = xL - xq
        d_LM = xL - xM
        ax.axhline(0.0, color="#333333", lw=0.75)
        ax.plot(tt, d_fL, "o-", color=CATCHUP_COLORS["xf"], lw=1.45, ms=3.8, label=r"$x_f - x_L$")
        ax.plot(tt, d_Lq, "^-", color=CATCHUP_COLORS["xq"], lw=1.35, ms=4.0, label=r"$x_L - x_q$")
        ax.plot(tt, d_LM, "d-", color=CATCHUP_COLORS["xM"], lw=1.35, ms=3.6, label=r"$x_L - x_M$")
        ax.set(xlabel=r"$t$ (s)", ylabel=r"Relative lag $\Delta x$ (m)")
        ax.set_ylim(_padded_ylim([d_fL, d_Lq, d_LM], pad_bottom=0.10, pad_top=0.22, min_span=0.2))
        ax.set_xlim(float(tt[0]) - 0.5, float(tt[-1]) + 0.5)
        ax.set_title("(b)", loc="left")
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                  loc="upper right", ncol=3, handlelength=1.7, columnspacing=1.0)
        ax.grid(alpha=0.22)

        fig.align_ylabels(axes)
        save_plot(fig, "fig4_13_catchup_trajectories.png", out, tight_kw={"pad": 0.5, "h_pad": 0.55})
def export_budget_and_erosion(tables, times, front_rows, fx_map, case_dir: Path, base_dir: Path):
    out = base_dir / "interface_budget"
    spatial_dir = out / "spatial_budget"
    spatial_dir.mkdir(parents=True, exist_ok=True)

    # 1. 全局控制体收支时序图（速率 + 方案 B 累积体积）
    plot_control_volume_budget(case_dir, out)

    # 2. 沿程累积控制体通量 Q_k(x; t_mid)、多帧累积/分段空间解剖与水平通量分配 F_k(x)
    if len(tables) >= 2 and all(_has_cumulative_budget_columns(tb) for tb in tables):
        intervals = []
        for i in range(len(tables) - 1):
            prof = _compute_cumulative_budget_profile(tables[i], tables[i + 1], float(times[i]), float(times[i + 1]))
            intervals.append(prof)
            if EXPORT_ALL_INTERVAL_PROFILES:
                with plt.rc_context(FONT_RC):
                    fig, axes = plt.subplots(2, 1, figsize=FIG_SIZE_IN, sharex=True)
                    _draw_spatial_budget_pair(
                        axes[0], axes[1], prof,
                        fx_map.get(prof["t0"], np.nan), fx_map.get(prof["t1"], np.nan),
                        compact=False,
                    )
                    axes[0].set_title(rf"(a) Storage & bed depletion at $t = {prof['t1']:g}$ s", loc="left")
                    axes[1].set_title(rf"(b) Cumulative interfacial flux over $t \in [{prof['t0']:g}, {prof['t1']:g}]$ s", loc="left")
                    save_plot(fig, f"spatial_budget_t{prof['t0']:g}_to_{prof['t1']:g}.png", spatial_dir)

        # 2a. 单步速率空间解剖拼图
        if BUDGET_PANEL_TMIDS and intervals:
            picked = []
            for target_tm in BUDGET_PANEL_TMIDS:
                best = min(intervals, key=lambda p: abs(p["t_mid"] - target_tm))
                if abs(best["t_mid"] - target_tm) <= 1.05 and best not in picked:
                    picked.append(best)

            if picked:
                for prof in picked:
                    fx0 = fx_map.get(prof["t0"], np.nan)
                    res_arr = np.abs(prof["residual"])
                    behind = prof["x"] <= fx0 if np.isfinite(fx0) else np.ones_like(prof["x"], dtype=bool)
                    r_beh = float(np.max(res_arr[behind])) if np.any(behind) else np.nan
                    r_all = float(np.max(res_arr))
                    r_end = float(res_arr[-1])
                    print(
                        f"[沿程残差自检 t={prof['t0']:g}->{prof['t1']:g} s] "
                        f"前锋后方 max|R(x)|={r_beh:.3f}, 全程 max|R(x)|={r_all:.3f}, "
                        f"右端闭合 |R(x1)|={r_end:.4f} cm^2/s"
                    )

                rc_grid = FONT_RC_4ROW if len(picked) >= 4 else FONT_RC_3ROW
                with plt.rc_context(rc_grid):
                    fig, axes = plt.subplots(len(picked), 2, figsize=FIG_SIZE_IN)
                    axes = np.atleast_2d(axes)
                    leg_stor, leg_q, leg_extra = [], [], []
                    for i, prof in enumerate(picked):
                        ls, lq, le = _draw_spatial_budget_pair(
                            axes[i, 0], axes[i, 1], prof,
                            fx_map.get(prof["t0"], np.nan), fx_map.get(prof["t1"], np.nan),
                            show_legend=False, show_xlabel=(i == len(picked) - 1), compact=True,
                        )
                        axes[i, 0].set_title(
                            rf"({chr(97 + 2 * i)}) $t = {prof['t1']:g}$ s", loc="left"
                        )
                        axes[i, 1].set_title(
                            rf"({chr(98 + 2 * i)}) $t \in [{prof['t0']:g}, {prof['t1']:g}]$ s ($t_{{\mathrm{{mid}}}} = {prof['t_mid']:g}$ s)",
                            loc="left",
                        )
                        if i == 0:
                            leg_stor, leg_q = ls, lq
                        if len(le) > len(leg_extra):
                            leg_extra = le

                    handles = leg_stor + leg_q + leg_extra
                    fig.legend(
                        handles, [h.get_label() for h in handles],
                        loc="lower center", bbox_to_anchor=(0.5, 0.004),
                        ncol=4 if len(handles) >= 7 else 3,
                        frameon=False, handlelength=1.5, columnspacing=0.9,
                    )
                    save_plot(
                        fig, f"fig4_11_spatial_budget_{len(picked)}panel.png", out,
                        tight_kw={"pad": 0.30, "h_pad": 0.32, "w_pad": 0.45, "rect": [0, 0.085, 1, 1]},
                    )

                # 配套诊断图：三层水平固相通量沿程分配
                with plt.rc_context(rc_grid):
                    fig, axes = plt.subplots(len(picked), 1, figsize=FIG_SIZE_IN)
                    axes = np.atleast_1d(axes)
                    for i, prof in enumerate(picked):
                        _draw_horizontal_flux_panel(
                            axes[i], prof, fx_map.get(prof["t1"], np.nan),
                            show_legend=(i == 0), show_xlabel=(i == len(picked) - 1),
                        )
                        axes[i].set_title(rf"({chr(97 + i)}) Horizontal solid-flux partition at $t = {prof['t1']:g}$ s", loc="left")
                    save_plot(
                        fig, f"horizontal_flux_partition_{len(picked)}panel.png", out,
                        tight_kw={"pad": 0.35, "h_pad": 0.40},
                    )

        # 2b. 方案 1：自 t0=2 s 起算的沿程累积交换体积（对齐 10, 14, 16, 24 s）
        idx0 = _find_time_index(times, TIME_MIN)
        if idx0 is not None and CUM_SPATIAL_TIMES:
            profs_cum, tl_cum, tr_cum = [], [], []
            for k, t_target in enumerate(CUM_SPATIAL_TIMES):
                idx_b = _find_time_index(times, t_target)
                if idx_b is not None and idx_b > idx0:
                    p = _compute_window_budget_profile(tables, times, idx0, idx_b)
                    profs_cum.append(p)
                    tl_cum.append(rf"({chr(97 + 2 * k)}) $t = {p['tb']:g}$ s")
                    tr_cum.append(rf"({chr(98 + 2 * k)}) $t \in [{p['ta']:g}, {p['tb']:g}]$ s")
            _plot_window_spatial_grid(
                profs_cum, tl_cum, tr_cum, fx_map,
                "fig4_11a_cumulative_spatial_4panel.png", out,
                mode="cumulative", show_sweep=False,
            )

        # 2c. 方案 2：按 Fig. 4.10 四物理阶段的分段空间收支
        if STAGE_SPATIAL_WINDOWS:
            profs_st, tl_st, tr_st = [], [], []
            for k, (ta, tb, name) in enumerate(STAGE_SPATIAL_WINDOWS):
                ia, ib = _find_time_index(times, ta), _find_time_index(times, tb)
                if ia is not None and ib is not None and ib > ia:
                    p = _compute_window_budget_profile(tables, times, ia, ib)
                    profs_st.append(p)
                    tl_st.append(rf"({chr(97 + 2 * k)}) {name}: $t \in [{p['ta']:g}, {p['tb']:g}]$ s")
                    tr_st.append(rf"({chr(98 + 2 * k)}) $t \in [{p['ta']:g}, {p['tb']:g}]$ s")
            _plot_window_spatial_grid(
                profs_st, tl_st, tr_st, fx_map,
                "fig4_11b_stage_spatial_4panel.png", out,
                mode="stage", show_sweep=SHOW_STAGE_SWEEP_BAND,
            )
    else:
        print(
            "提示：e_comparison_t*.csv 缺少沿程累积通量所需列（需包含 I_L_m, I_U_all_m, "
            "F_bed_m2_s, F_L_m2_s, F_U_all_m2_s 及 E_bed_cum_m/I_bed_m），跳过沿程 Q_k(x) 拼图。"
        )

    # 3. E_bed_cum 时空热图（及可选的旧版局地冲淤率）
    if any("E_bed_cum_m" in tb[1] for tb in tables):
        dist = np.linspace(0, HEATMAP_DIST_MAX, HEATMAP_NX)
        e_grid = 1e3 * np.array([
            interpolate_valid(col(tb, "distance_behind_head_m"), col(tb, "E_bed_cum_m"), dist) for tb in tables
        ])
        draw_heatmap_grid(
            e_grid, dist, times, "E_bed_cum_heatmap.png", "RdBu_r",
            r"$E_{\mathrm{bed,cum}}$ (mm)",
            r"Cumulative bed-layer depletion $E_{\mathrm{bed,cum}} = I_{\mathrm{bed,ref}} - I_{\mathrm{bed}}$",
            out, symmetric=True, front_rows=front_rows,
        )
        if EXPORT_LEGACY_LOCAL_RATE:
            j_bed_list = [_local_bed_erosion_rate(tables, times, i) for i in range(len(tables))]
            j_grid = 1e3 * np.array([
                interpolate_valid(col(tb, "distance_behind_head_m"), jb, dist)
                for tb, jb in zip(tables, j_bed_list)
            ])
            draw_heatmap_grid(
                j_grid, dist, times, "J_bed_local_rate_heatmap.png", "RdBu_r",
                r"$\overline{J}_{\mathrm{bed}}$ ($\mathrm{mm\,s^{-1}}$)",
                r"Local bed storage-change rate $-\Delta I_{\mathrm{bed}}/\Delta t$ (includes $\partial_x F_{\mathrm{bed}}$)",
                out, symmetric=True, front_rows=front_rows,
            )

    if EXPORT_STRESS_PARTITION:
        export_interfacial_stress(tables, times, front_rows, fx_map, out)
    
    export_storage_shear_4panel(tables, times, fx_map, out)    
    export_storage_shear_4panel(tables, times, fx_map, out)
    export_sheetflow_transport_panel(tables, times, fx_map, out)


# ==============================================================================
# 主入口
# ==============================================================================

def main():
    global INPUT_DIR, TIME_MIN, TIME_MAX, PANEL_TIMES, Q_S0_CM2_S, BUDGET_PANEL_TMIDS
    parser = argparse.ArgumentParser(description="Section 4.4 浓度结构与控制体收支绘图")
    parser.add_argument("--input-dir", help="包含 e_comparison_t*.csv 与 control_volume_solid_budget.csv 的目录")
    parser.add_argument("--time-min", type=float)
    parser.add_argument("--time-max", type=float)
    parser.add_argument("--qs0", type=float, help="入流固相通量参考线 (cm^2/s)，<=0 关闭")
    parser.add_argument("--panel-times", nargs="+", type=float, help="Fig. 4.9 浓度拼图时刻，如 10 14 16 24")
    parser.add_argument("--budget-tmids", nargs="+", type=float, help="Fig. 4.11 空间解剖代表时段中点，如 9 13 15 23")
    args = parser.parse_args()

    if args.input_dir:
        INPUT_DIR = args.input_dir
    if args.time_min is not None:
        TIME_MIN = args.time_min
    if args.time_max is not None:
        TIME_MAX = args.time_max
    if args.qs0 is not None:
        Q_S0_CM2_S = args.qs0 if args.qs0 > 0 else None
    if args.panel_times is not None:
        PANEL_TIMES = tuple(args.panel_times)
    if args.budget_tmids is not None:
        BUDGET_PANEL_TMIDS = tuple(args.budget_tmids)

    case_dir = Path(INPUT_DIR)
    base_dir = case_dir / "band_front"
    tables, times = load_tables(INPUT_DIR, TIME_MIN, TIME_MAX)
    if not tables:
        raise SystemExit(f"{INPUT_DIR} 中没有 {TIME_MIN:g}-{TIME_MAX:g} s 的 {CSV_PATTERN}")

    front_rows = locate_front_rows(tables, times)
    fx_map, fxi_map = front_lookups(tables, times, front_rows)

    export_concentration_structure(tables, times, front_rows, fx_map, fxi_map, base_dir)
    export_budget_and_erosion(tables, times, front_rows, fx_map, case_dir, base_dir)
    export_storage_shear_4panel(tables, times, fx_map, base_dir)
    export_sheetflow_transport_panel(tables, times, fx_map, base_dir)
    export_catchup_trajectories(tables, times, fx_map, base_dir)
    print("Section 4.4 全部图表输出完成。")


if __name__ == "__main__":
    main()