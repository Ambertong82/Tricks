#!/usr/bin/env python3
"""Section 4.2 专用 2x2 论文拼图脚本：Current head 与 Sheet-flow front (3 mm) 四工况对比。

特点：
  1. 统一在 t <= 30 s（动床未触底窗口）内先截断再做中心差分，避免 t=32 s 触底液化污染 t=30 s 速度；
  2. 优先读取 <case_dir>/band_front/front_by_time*.csv，缺失时自动从 e_comparison_t*.csv 定位 3 mm 前锋；
  3. 同步输出速度版 (velocity) 与位置版 (position) 2x2 共享坐标拼图（600 DPI PNG + 矢量 PDF）。

用法示例：
  python3 plot_sec42_front_4panel.py
"""

import csv
import glob
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# 配置区：填写 4 个工况的输出目录（含 band_front/front_by_time.csv 或 e_comparison_t*.csv）
# ==============================================================================
CASES = [
    {"label": r"$q_0 = 65\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3114"},
    {"label": r"$q_0 = 70\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3116"},
    {"label": r"$q_0 = 75\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3118"},
    {"label": r"$q_0 = 80\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3119"},
]

OUTPUT_DIR = Path("/home/amber/postpro/Scour/vanTC/shields/multicase_figures")
TIME_MIN, TIME_MAX = 24.0, 40.0          # 与全章一致的未触底自由发展窗口

FIG_WIDTH_CM, FIG_HEIGHT_CM = 16.0, 12.0
FIG_SIZE_IN = (FIG_WIDTH_CM / 2.54, FIG_HEIGHT_CM / 2.54)
EXPORT_DPI = 600

FRONT_DEF = "a057"                  # "zero_vel"（默认零速下界）或 "a057"（0.57 等值面下界）
LEVEL_MM = 3.0                          # 追踪的片流前锋厚度阈值 (mm)
FRONT_SEARCH_MAX_M = 1.50               # 回退读取单帧 CSV 时的搜索窗口
PLOT_MODES = ("velocity", "position")   # 可只留 ("velocity",) 或 ("position",)
SHADE_LAG_GAP = True                    # 位置版中是否在两曲线之间淡色填充滞后距离

# 配色与版式（低饱和蓝 + 暖橙，适配学术期刊白底排版）
COLOR_HEAD = "#5786a5"
COLOR_FRONT = "#e08e45"
FONT_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11.5,
    "axes.labelsize": 12.0,
    "axes.titlesize": 12.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 11.5,
    "pdf.fonttype": 42,
}


# ==============================================================================
# 数据读取与前锋计算（兼容 front_by_time.csv 与单帧 e_comparison_t*.csv）
# ==============================================================================

def _to_float(val) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return np.nan


def _centred_speed(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    """严格与原脚本一致的中心差分速度（端点用单侧差分，跳过 NaN）。"""
    speed = np.full(v.shape, np.nan, dtype=float)
    good = np.isfinite(v)
    for i in range(len(v)):
        if not good[i]:
            continue
        if 0 < i < len(v) - 1 and good[i - 1] and good[i + 1]:
            speed[i] = (v[i + 1] - v[i - 1]) / (t[i + 1] - t[i - 1])
        elif i + 1 < len(v) and good[i + 1]:
            speed[i] = (v[i + 1] - v[i]) / (t[i + 1] - t[i])
        elif i > 0 and good[i - 1]:
            speed[i] = (v[i] - v[i - 1]) / (t[i] - t[i - 1])
    return speed


def _interpolate_valid(x: np.ndarray, y: np.ndarray, target: np.ndarray) -> np.ndarray:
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
            out[m] = np.interp(target[m], xx[s:e], yy[s:e])
    return out


def _load_from_front_csv(csv_path: Path) -> dict[str, np.ndarray]:
    rows = []
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            lvl = _to_float(r.get("level_mm"))
            t = _to_float(r.get("time_s"))
            if not (np.isclose(lvl, LEVEL_MM) and TIME_MIN - 1e-9 <= t <= TIME_MAX + 1e-9):
                continue
            hx = _to_float(r.get("head_x_m"))
            fx = _to_float(r.get("front_x_m")) if r.get("status") in ("crossing", "at_head") else np.nan
            rows.append((t, hx, fx))
    rows.sort(key=lambda item: item[0])
    t = np.array([r[0] for r in rows], dtype=float)
    hx = np.array([r[1] for r in rows], dtype=float)
    fx = np.array([r[2] for r in rows], dtype=float)
    return {"t": t, "head_x": hx, "front_x": fx,
            "head_u": _centred_speed(t, hx), "front_u": _centred_speed(t, fx)}


def _load_from_frame_csvs(case_dir: Path) -> dict[str, np.ndarray]:
    band_col = "band_thickness_zero_vel_m" if FRONT_DEF == "zero_vel" else "band_thickness_m"
    thr = LEVEL_MM / 1000.0
    items = []
    for p in glob.glob(os.path.join(case_dir, "e_comparison_t*.csv")):
        m = re.search(r"_t([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\.csv$", Path(p).name)
        if m is None:
            continue
        t = float(m.group(1))
        if not (TIME_MIN - 1e-9 <= t <= TIME_MAX + 1e-9):
            continue
        with open(p, encoding="utf-8-sig", newline="") as f:
            hdr = [h.strip() for h in next(csv.reader(f))]
        data = np.genfromtxt(p, delimiter=",", skip_header=1, ndmin=2, encoding="utf-8-sig")
        if data.size == 0 or band_col not in hdr:
            continue
        col = lambda name: data[:, hdr.index(name)] if name in hdr else np.full(len(data), np.nan)
        dist = col("distance_behind_head_m")
        hx_arr = col("head_x_m")
        if not np.isfinite(hx_arr).any():
            hx_arr = col("x_m") + dist
        hx = float(np.nanmedian(hx_arr)) if np.isfinite(hx_arr).any() else np.nan

        delta = np.where(col(band_col) >= 0, col(band_col), np.nan)
        inside = (dist > 0) & (dist < FRONT_SEARCH_MAX_M)
        order = np.argsort(dist[inside])
        xi = np.r_[0.0, dist[inside][order], FRONT_SEARCH_MAX_M]
        ep = _interpolate_valid(dist, delta, xi[[0, -1]])
        vals = np.r_[ep[0], delta[inside][order], ep[1]]
        finite = np.isfinite(vals)
        starts = np.flatnonzero(finite & (vals >= thr) & ~np.r_[False, (finite & (vals >= thr))[:-1]])

        fx = np.nan
        if len(starts):
            j = int(starts[0])
            if j == 0:
                fx = hx
            elif finite[j - 1]:
                edge_xi = xi[j - 1] + (thr - vals[j - 1]) * (xi[j] - xi[j - 1]) / (vals[j] - vals[j - 1])
                fx = hx - edge_xi
        items.append((t, hx, fx))

    items.sort(key=lambda item: item[0])
    t = np.array([r[0] for r in items], dtype=float)
    hx = np.array([r[1] for r in items], dtype=float)
    fx = np.array([r[2] for r in items], dtype=float)
    return {"t": t, "head_x": hx, "front_x": fx,
            "head_u": _centred_speed(t, hx), "front_u": _centred_speed(t, fx)}


def load_case_tracks(case_dir: str) -> dict[str, np.ndarray]:
    root = Path(case_dir)
    suffix = "" if FRONT_DEF == "zero_vel" else "_a057"
    # front_csv = root / "band_front" / f"front_by_time{suffix}.csv"
    # if front_csv.is_file():
    #     return _load_from_front_csv(front_csv)
    return _load_from_frame_csvs(root)


# ==============================================================================
# 2x2 四面板绘图
# ==============================================================================

def plot_2x2(tracks: list[tuple[str, dict[str, np.ndarray]]], mode: str, out_dir: Path) -> None:
    is_vel = (mode == "velocity")
    k_head, k_front = ("head_u", "front_u") if is_vel else ("head_x", "front_x")
    ylabel = r"Front speed $u$ ($\mathrm{m\,s^{-1}}$)" if is_vel else r"Streamwise position $x$ (m)"

    # 统一 4 个面板的纵轴范围，便于跨工况直接对比
    all_vals = np.concatenate([
        np.r_[d[k_head], d[k_front]] for _, d in tracks if len(d["t"])
    ])
    finite = all_vals[np.isfinite(all_vals)]
    if not finite.size:
        print(f"跳过 {mode}: 没有有效数据")
        return
    ymin = 0.0 if float(finite.min()) >= 0.0 else float(finite.min()) * 1.12
    ymax = float(finite.max()) * 1.12

    with plt.rc_context(FONT_RC):
        fig, axes = plt.subplots(2, 2, figsize=FIG_SIZE_IN, sharex=True, sharey=True, dpi=EXPORT_DPI)
        axes_flat = axes.ravel()

        for idx, (ax, (label, d)) in enumerate(zip(axes_flat, tracks)):
            t = d["t"]
            vh, vf = d[k_head], d[k_front]

            ax.plot(t, vh, "o-", color=COLOR_HEAD, lw=1.7, ms=4.2, label="Current head")
            ax.plot(t, vf, "s-", color=COLOR_FRONT, lw=1.7, ms=4.0,
                    label=rf"Sheet-flow front ($\delta_{{\mathrm{{sf}}}} = {LEVEL_MM:g}$ mm)")

            if (not is_vel) and SHADE_LAG_GAP:
                both = np.isfinite(vh) & np.isfinite(vf)
                ax.fill_between(t, vf, vh, where=both, color=COLOR_FRONT, alpha=0.14, interpolate=True)

            ax.set_title(f"({chr(97 + idx)}) {label}", loc="left", pad=5)
            ax.set_xlim(max(0.0, TIME_MIN - 1.0), TIME_MAX + 1.0)
            ax.set_ylim(ymin, ymax)
            ax.grid(alpha=0.22, linestyle="-", linewidth=0.6)

            if idx % 2 == 0:
                ax.set_ylabel(ylabel)
            if idx >= 2:
                ax.set_xlabel(r" $t$ (s)")

        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="lower center", bbox_to_anchor=(0.52, 0.01),
            ncol=2, frameon=False, handlelength=2.4, columnspacing=2.0,
        )
        fig.tight_layout(rect=(0.0, 0.075, 1.0, 1.0), h_pad=1.0, w_pad=1.0)

        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if FRONT_DEF == "zero_vel" else "_a057"
        stem = f"fig4_4_front_{mode}_2x2{suffix}"
        for ext in ("png", "pdf"):
            path = out_dir / f"{stem}.{ext}"
            fig.savefig(path, dpi=EXPORT_DPI)
            print(f"图: {path}")
        plt.close(fig)


def main() -> None:
    tracks = []
    for cfg in CASES:
        d = load_case_tracks(cfg["dir"])
        print(f"{cfg['label']}: 读取 {len(d['t'])} 帧 (t={d['t'].min():g}–{d['t'].max():g} s)"
              if len(d["t"]) else f"警告: {cfg['label']} 未找到数据 ({cfg['dir']})")
        tracks.append((cfg["label"], d))

    for mode in PLOT_MODES:
        plot_2x2(tracks, mode, OUTPUT_DIR)


if __name__ == "__main__":
    main()