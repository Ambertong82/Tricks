#!/usr/bin/env python3
"""Section 4.3 方案 1 紧凑型 2x2 三联块论文拼图（Two-layer 几何 + R_rho + R_B）。

版面结构：
  2 行 x 2 列宏观块对应 4 个时刻 (10, 14, 16, 24 s)；
  每块内紧贴堆叠 3 个共享 x 轴的子图（几何包络 / R_rho / R_B），全图底部统一共享图例。
  横轴窗口 (x >= 0.30 m) 与 3 mm 前锋口径和 Fig. 4.9 完全一致。

用法示例：
  python3 plot_sec43_stratification_4panel.py
  python3 plot_sec43_stratification_4panel.py --input-dir /path/to/output_dir
  python3 plot_sec43_stratification_4panel.py --input-dir /path/to/output_dir --panel-times 10 14 16 24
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
import numpy as np

# ==============================================================================
# 配置区（日常只需修改此处或用命令行覆盖）
# ==============================================================================
INPUT_DIR = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3118"
CSV_PATTERN = "e_comparison_t*.csv"
PANEL_TIMES = (10.0, 14.0, 16.0, 24.0)

# 与 Fig. 4.9 / Plan A 完全对齐的窗口与前锋参数
BAND_COLUMN = "band_thickness_zero_vel_m"
FRONT_EDGE_LEVEL_MM = 3.0
FRONT_SEARCH_MAX_M = 1.50
FLOW_AHEAD_M = 0.05
INLET_EXCLUDE_X_M = 0.30

# 统一纵轴范围与分层阈值
YLIM_GEO = (-0.045, 0.255)
YLIM_R_RHO = (0.0, 0.48)
YLIM_R_B = (-0.05, 1.08)
R_RHO_CRIT = 0.4
R_B_CRIT = 0.5
R_B_LOW = 0.3

# 可选视觉开关
SHADE_BASAL_ENRICHMENT = True   # 仅在 3 mm 前锋后方对 R_B < 0.3 填色，呼应 Fig. 4.8(b)
MASK_R_RHO_AHEAD = False        # True=在 3 mm 前锋下游屏蔽 R_rho
MASK_R_B_AHEAD = False          # False=保留前锋前方稀疏主导区 R_B≈0.9（推荐）

FONT_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11.5,
    "axes.labelsize": 12.0,
    "axes.titlesize": 12.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.5,
    "pdf.fonttype": 42,
}


# ==============================================================================
# 基础读写、插值与前锋定位
# ==============================================================================

def time_from_filename(path: str) -> float:
    m = re.search(r"_t([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\.csv$", Path(path).name)
    if m is None:
        raise ValueError(f"文件名不含时间: {path}")
    return float(m.group(1))


def load_selected_tables(directory: str, target_times: tuple[float, ...]) -> dict[float, tuple]:
    wanted = {float(t) for t in target_times}
    loaded = {}
    for p in glob.glob(os.path.join(directory, CSV_PATTERN)):
        try:
            t = time_from_filename(p)
        except ValueError:
            continue
        if t not in wanted:
            continue
        with open(p, encoding="utf-8-sig", newline="") as f:
            header = [h.strip() for h in next(csv.reader(f))]
        data = np.genfromtxt(p, delimiter=",", skip_header=1, ndmin=2, encoding="utf-8-sig")
        if data.size:
            loaded[t] = (p, header, data)
    return loaded


def col(table, name: str) -> np.ndarray:
    _, header, data = table
    return data[:, header.index(name)] if name in header else np.full(len(data), np.nan)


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


def head_x_of(table) -> float:
    h = col(table, "head_x_m")
    if not np.isfinite(h).any():
        h = col(table, "x_m") + col(table, "distance_behind_head_m")
    f = h[np.isfinite(h)]
    return float(np.median(f)) if f.size else np.nan


def head_window_of(table) -> tuple[float, float]:
    """与 Fig. 4.9 一致的流向窗口（剔除 x < 0.30 m 近入口冲刷区）。"""
    xs = col(table, "x_m")
    fx = xs[np.isfinite(xs)]
    xmin = max(float(np.min(fx)), INLET_EXCLUDE_X_M)
    xmax = float(np.max(fx))
    hx = head_x_of(table)
    win = FRONT_SEARCH_MAX_M + FLOW_AHEAD_M
    if np.isfinite(hx) and xmax - xmin >= win:
        left = max(hx - FRONT_SEARCH_MAX_M, xmin)
        return (left, min(left + win, hx + FLOW_AHEAD_M))
    return (xmin, xmax)


def locate_3mm_front(table) -> tuple[float, float]:
    """返回 (front_x_m, front_xi_m)；未形成 3 mm 前锋时返回 (nan, inf)。"""
    dist = col(table, "distance_behind_head_m")
    delta = np.where(col(table, BAND_COLUMN) >= 0, col(table, BAND_COLUMN), np.nan)
    inside = (dist > 0) & (dist < FRONT_SEARCH_MAX_M)
    order = np.argsort(dist[inside])
    xi = np.r_[0.0, dist[inside][order], FRONT_SEARCH_MAX_M]
    ep = interpolate_valid(dist, delta, xi[[0, -1]])
    vals = np.r_[ep[0], delta[inside][order], ep[1]]

    finite = np.isfinite(vals)
    thr = FRONT_EDGE_LEVEL_MM / 1000.0
    above = finite & (vals >= thr)
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    if not len(starts):
        return np.nan, np.inf

    j = int(starts[0])
    if j == 0:
        edge_xi = 0.0
    elif not finite[j - 1]:
        return np.nan, float(xi[j])
    else:
        edge_xi = float(xi[j - 1] + (thr - vals[j - 1]) * (xi[j] - xi[j - 1]) / (vals[j] - vals[j - 1]))

    hx = head_x_of(table)
    fx = float(hx - edge_xi) if np.isfinite(hx) else np.nan
    return fx, edge_xi


# ==============================================================================
# 方案 1：紧凑 2x2 三联块主绘图函数
# ==============================================================================

def plot_stratification_plan1(tables_by_t: dict[float, tuple], times_order: tuple[float, ...], out_dir: Path) -> None:
    picked = [float(t) for t in times_order if float(t) in tables_by_t]
    missing = [float(t) for t in times_order if float(t) not in tables_by_t]
    if missing:
        print(f"警告：以下时刻未找到对应 CSV，将跳过: {missing}")
    if not picked:
        raise SystemExit("没有可绘制的时刻，请检查 --input-dir 与 --panel-times")

    nrows = int(np.ceil(len(picked) / 2))
    with plt.rc_context(FONT_RC):
        fig = plt.figure(figsize=(9.6, 4.35 * nrows + 0.55))
        outer = fig.add_gridspec(nrows, 2, wspace=0.10, hspace=0.26)

        for idx, t in enumerate(picked):
            r, c = divmod(idx, 2)
            inner = outer[r, c].subgridspec(3, 1, height_ratios=(0.95, 0.72, 1.0), hspace=0.06)

            ax_geo = fig.add_subplot(inner[0])
            ax_rr = fig.add_subplot(inner[1], sharex=ax_geo)
            ax_rb = fig.add_subplot(inner[2], sharex=ax_geo)

            tb = tables_by_t[t]
            xlim = head_window_of(tb)
            fx, fxi = locate_3mm_front(tb)

            x = col(tb, "x_m")
            order = np.argsort(x, kind="stable")
            x = x[order]
            m = np.isfinite(x) & (x >= xlim[0]) & (x <= xlim[1])

            xs = x[m]
            xi_m = col(tb, "distance_behind_head_m")[order][m]
            y057 = col(tb, "eta_m_a057")[order][m]
            y008 = col(tb, "eta_m_a008")[order][m]
            ydil = col(tb, "dilute_top_y_m")[order][m]
            r_rho = col(tb, "R_rho")[order][m].astype(float, copy=True)
            r_b = col(tb, "R_B")[order][m].astype(float, copy=True)

            behind_front = (
                np.isfinite(xi_m) & (xi_m >= fxi - 1e-12)
                if np.isfinite(fxi)
                else np.zeros_like(xs, dtype=bool)
            )
            if MASK_R_RHO_AHEAD:
                r_rho[~behind_front] = np.nan
            if MASK_R_B_AHEAD:
                r_b[~behind_front] = np.nan

            # ---- (1) 双层几何包络 ----
            ax_geo.fill_between(
                xs, y057, y008, where=np.isfinite(y057) & np.isfinite(y008),
                color="#c86d51", alpha=0.55,
            )
            ax_geo.fill_between(
                xs, y008, ydil, where=np.isfinite(y008) & np.isfinite(ydil),
                color="#5b8db8", alpha=0.28,
            )
            ax_geo.plot(xs, y057, "-", color="#643b11", lw=1.1)
            ax_geo.plot(xs, y008, "--", color="#b84a9b", lw=1.1)
            ax_geo.plot(xs, ydil, ":", color="#2a9d8f", lw=1.2)
            ax_geo.set(xlim=xlim, ylim=YLIM_GEO, yticks=[0.0, 0.1, 0.2])
            ax_geo.set_title(rf"({chr(97 + idx)}) $t = {t:g}$ s", loc="left", pad=4)
            ax_geo.tick_params(labelbottom=False)
            ax_geo.grid(alpha=0.18)

            # ---- (2) 局部动态密度比 R_rho ----
            ax_rr.plot(xs, r_rho, "-", color="#264653", lw=1.5)
            # ax_rr.axhline(R_RHO_CRIT, color="#c1121f", ls="--", lw=1.1)
            ax_rr.set(xlim=xlim, ylim=YLIM_R_RHO, yticks=[0.0, 0.2, 0.4])
            ax_rr.tick_params(labelbottom=False)
            ax_rr.grid(alpha=0.18)

            # ---- (3) 局部静浮力分配比 R_B ----
            ax_rb.plot(xs, r_b, "-", color="#1d3557", lw=1.5)
            ax_rb.axhline(R_B_CRIT, color="#c1121f", ls="--", lw=1.1)
            ax_rb.axhline(R_B_LOW, color="#ca9309", ls="-.", lw=1.1)
            if SHADE_BASAL_ENRICHMENT:
                enrich = behind_front & np.isfinite(r_b) & (r_b < R_B_LOW)
                ax_rb.fill_between(xs, r_b, R_B_LOW, where=enrich, color="#f4a261", alpha=0.40, interpolate=True)
            ax_rb.set(xlim=xlim, ylim=YLIM_R_B, yticks=[0.0, 0.5, 1.0])
            ax_rb.grid(alpha=0.18)

            # ---- 贯穿 3 mm 前锋红点线 ----
            if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
                for ax in (ax_geo, ax_rr, ax_rb):
                    ax.axvline(fx, color="#E70936", ls=":", lw=1.4)

            # ---- 左列显示 y 轴标签，右列隐藏重复刻度 ----
            if c == 0:
                ax_geo.set_ylabel(r"$y$ (m)")
                ax_rr.set_ylabel(r"$R_\rho$")
                ax_rb.set_ylabel(r"$R_B$")
            else:
                for ax in (ax_geo, ax_rr, ax_rb):
                    ax.tick_params(labelleft=False)

            if r == nrows - 1:
                ax_rb.set_xlabel(r"Streamwise position $x$ (m)")

        # ---- 底部统一共享图例（两行清爽排布） ----
        legend_handles = [
            Patch(facecolor="#c86d51", alpha=0.55, edgecolor="#643b11", lw=0.8, label="Dense layer"),
            Patch(facecolor="#5b8db8", alpha=0.30, edgecolor="#2a9d8f", lw=0.8, label="Dilute layer"),
            Line2D([], [], color="#643b11", ls="-", lw=1.2, label=r"$\eta_{0.57}$"),
            Line2D([], [], color="#b84a9b", ls="--", lw=1.2, label=r"$\eta_{0.08}$"),
            Line2D([], [], color="#2a9d8f", ls=":", lw=1.3, label=r"$\eta_{10^{-5}}$"),
            Line2D([], [], color="#E70936", ls=":", lw=1.5, label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front"),
            Line2D([], [], color="#c1121f", ls="--", lw=1.2, label=rf"$ R_B = {R_B_CRIT:g}$"),
            Line2D([], [], color="#ca9309", ls="-.", lw=1.2, label=rf"$R_B = {R_B_LOW:g}$"),
        ]
        if SHADE_BASAL_ENRICHMENT:
            legend_handles.append(
                Patch(facecolor="#f4a261", alpha=0.45, label=rf"$R_B < {R_B_LOW:g}$ (behind front)")
            )

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.51, 0.0),
            ncol=5,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.25,
            handletextpad=0.5,
        )

        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.965)
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            path = out_dir / f"fig4_7_stratification_2x2_plan1.{ext}"
            fig.savefig(path, dpi=300)
            print(f"图: {path}")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 4.3 方案 1 紧凑型 2x2 三联块拼图")
    parser.add_argument("--input-dir", default=INPUT_DIR, help="含新版 e_comparison_t*.csv 的目录")
    parser.add_argument("--panel-times", nargs="+", type=float, default=list(PANEL_TIMES),
                        help="4 个展示时刻（显示时间），默认 10 14 16 24")
    args = parser.parse_args()

    times_order = tuple(args.panel_times)
    tables_by_t = load_selected_tables(args.input_dir, times_order)
    out_dir = Path(args.input_dir) / "band_front" / "stratification"
    plot_stratification_plan1(tables_by_t, times_order, out_dir)


if __name__ == "__main__":
    main()