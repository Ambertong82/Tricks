#!/usr/bin/env python3
"""Section 4.x 专用 4x2 论文拼图脚本：四工况 alpha_s 流场对比（t = 30 s 与 t = 38 s）。

仿照 frontvel_4p.py 的版式（16 x 12 cm、600 DPI PNG + PDF、底部共享图例、面板标题 (a)-(h)）。
内容与 band_front/flow_fields/alpha_t*.png 一致：
  - alpha.a 流场（viridis，0 <= alpha_s <= 0.05）
  - 叠加 alpha_s = 0.08（粉虚线）与 alpha_s = 0.57（棕实线）等值面
  - 窗口沿用 station_extract.export_flow_frame（头部前 0.05 m 到头部后 1.50 m）

用法：
  python3 alpha_flow_4p.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
import numpy as np

# 复用 station_extract 的算例解析、流场采样与窗口口径（Euler/vanTC/station_extract.py）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import station_extract as se  # noqa: E402

# ==============================================================================
# 配置区：四个工况输出目录（含 e_comparison_t*.csv 与 two_surfaces_parameters.json）
# ==============================================================================
CASES = [
    {"label": r"$q_0 = 65\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3114"},
    {"label": r"$q_0 = 70\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3116"},
    {"label": r"$q_0 = 75\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3118"},
    {"label": r"$q_0 = 80\ \mathrm{cm^2\,s^{-1}}$", "dir": "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3119"},
]

OUTPUT_DIR = Path("/home/amber/postpro/Scour/vanTC/shields/multicase_figures")
TIMES = (30.0, 36.0)                    # 显示时间 t (s)，列方向
OUTPUT_STEM = "fig4_alpha_fields_4x2"

FIG_WIDTH_CM, FIG_HEIGHT_CM = 16.0, 12.0
FIG_SIZE_IN = (FIG_WIDTH_CM / 2.54, FIG_HEIGHT_CM / 2.54)
EXPORT_DPI = 600

ALPHA_VMAX = 0.05
CURVES = (
    ("eta_m_a008", r"$\alpha_s = 0.08$", "--", "#ED89F8"),
    ("eta_m_a057", r"$\alpha_s = 0.57$", "-", "#643b11"),
)

# 版式与字体（与 frontvel_4p.py 一致的低饱和论文风格）
FONT_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.labelsize": 11.0,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 10.5,
    "pdf.fonttype": 42,
}


# ==============================================================================
# 数据读取：直接采样 OpenFOAM alpha.a 场（与 flow_fields/alpha_t*.png 同源同窗口）
# ==============================================================================

def load_case_panels(case_dir: str, times: tuple[float, ...]) -> dict[float, dict]:
    root = Path(case_dir)
    source, params, status = se.front_velocity_source(root, None, False)
    if source is None:
        print(f"警告: {root} 找不到原始流场 ({status})")
        return {}
    try:
        sampler = se.FoamPairSampler(source, "U.a", "U.b")
    except Exception as exc:  # noqa: BLE001
        print(f"警告: {root} 流场读取失败: {exc}")
        return {}
    summary_times = se.front_field_times(root)
    window = se.FRONT_SEARCH_MAX_M + se.FLOW_AHEAD_M
    xmin, xmax = float(sampler.x[0]), float(sampler.x[-1])

    panels: dict[float, dict] = {}
    for t in times:
        csv_path = root / f"e_comparison_t{t:g}.csv"
        if not csv_path.is_file():
            print(f"警告: {csv_path} 不存在，跳过 t={t:g} s")
            continue
        table = (str(csv_path), *se.read_csv_table(csv_path))
        raw_time, _ = se.front_field_time(t, table, None, summary_times, params)
        alpha_field = sampler.read_scalar(raw_time, se.ALPHA_FIELD)
        if alpha_field is None:
            print(f"警告: {root} t={t:g} s (场 {raw_time:g} s) 缺少 {se.ALPHA_FIELD}")
            continue
        head_x = se.front_head_x(table)
        if np.isfinite(head_x) and xmax - xmin >= window:
            left = min(max(head_x - se.FRONT_SEARCH_MAX_M, xmin), xmax - window)
            x_limits = (left, left + window)
        else:
            x_limits = (xmin, xmax)
        try:
            grid = se.flow_grid(sampler, alpha_field, *x_limits, y_limits=None)
        except ValueError as exc:
            print(f"警告: {root} t={t:g} s 流场采样失败: {exc}")
            continue

        x_csv = se.col(table, "x_m")
        order = np.argsort(x_csv, kind="stable")
        x_csv = x_csv[order]
        curves = []
        for col_name, lbl, ls, color in CURVES:
            eta = se.col(table, col_name)[order]
            if np.isfinite(eta).any():
                curves.append((x_csv, eta, lbl, ls, color))
        panels[t] = {"grid": grid, "curves": curves, "raw_time": raw_time}
    return panels


# ==============================================================================
# 4 x 2 拼图
# ==============================================================================

def plot_4x2(tracks: list[tuple[str, dict[float, dict]]], out_dir: Path) -> None:
    nrows, ncols = len(tracks), len(TIMES)
    with plt.rc_context(FONT_RC):
        fig = plt.figure(figsize=FIG_SIZE_IN, dpi=EXPORT_DPI)
        gs = fig.add_gridspec(
            nrows, ncols + 1,
            width_ratios=[1.0, 1.0, 0.045],
            hspace=0.42, wspace=0.10,
        )
        axes = [[fig.add_subplot(gs[i, j]) for j in range(ncols)] for i in range(nrows)]
        cax = fig.add_subplot(gs[:, -1])

        mesh = None
        leg_handles, leg_labels = [], []
        for i, (label, panels) in enumerate(tracks):
            for j, t in enumerate(TIMES):
                ax = axes[i][j]
                panel = panels.get(t)
                if panel is None:
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                            ha="center", va="center", color="#888888")
                    ax.set_title(rf"({chr(97 + i * ncols + j)}) {label}, $t = {t:g}$ s",
                                 loc="left", pad=3)
                    continue
                x, y, comp = panel["grid"]
                x_edges, y_edges = se.centres_to_edges(x), se.centres_to_edges(y)
                mesh = ax.pcolormesh(
                    x_edges, y_edges, np.ma.masked_invalid(comp[0]),
                    cmap="viridis", vmin=0.0, vmax=ALPHA_VMAX, shading="flat", rasterized=True,
                )
                xlim = (float(x_edges[0]), float(x_edges[-1]))
                ylim = (float(y_edges[0]), float(y_edges[-1]))
                ratio = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
                ax.set_aspect("auto" if ratio < 0.12 else "equal", adjustable="box")
                for xs, eta, lbl, ls, color in panel["curves"]:
                    line, = ax.plot(xs, eta, ls, color=color, lw=1.4, label=lbl)
                    line.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground="white")])
                ax.set_title(rf"({chr(97 + i * ncols + j)}) {label}, $t = {t:g}$ s",
                             loc="left", pad=3)
                if j == 0:
                    ax.set_ylabel("y (m)")
                else:
                    ax.tick_params(labelleft=False)
                if i == nrows - 1:
                    ax.set_xlabel(r"Streamwise position $x$ (m)")
                if not leg_handles:
                    leg_handles, leg_labels = ax.get_legend_handles_labels()

        if mesh is not None:
            cb = fig.colorbar(mesh, cax=cax)
            cb.set_ticks(np.linspace(0.0, ALPHA_VMAX, 6))
            cb.set_label(r"$\alpha_s$")
            cb.ax.tick_params(labelsize=FONT_RC["ytick.labelsize"])

        if leg_handles:
            fig.legend(
                leg_handles, leg_labels,
                loc="lower center", bbox_to_anchor=(0.5, 0.012),
                ncol=len(leg_handles), frameon=False, handlelength=2.2, columnspacing=2.0,
            )
        fig.tight_layout(rect=(0.0, 0.075, 1.0, 1.0))

        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            path = out_dir / f"{OUTPUT_STEM}.{ext}"
            fig.savefig(path, dpi=EXPORT_DPI)
            print(f"图: {path}")
        plt.close(fig)


def main() -> None:
    tracks = []
    for cfg in CASES:
        panels = load_case_panels(cfg["dir"], TIMES)
        got = ", ".join(f"{t:g} s (场 {panels[t]['raw_time']:g} s)" for t in TIMES if t in panels)
        print(f"{cfg['label']}: {got if got else '无数据'}")
        tracks.append((cfg["label"], panels))
    plot_4x2(tracks, OUTPUT_DIR)


if __name__ == "__main__":
    main()
