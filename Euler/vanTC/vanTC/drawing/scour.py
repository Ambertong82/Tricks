#!/usr/bin/env python3
"""从逐时刻 CSV 用床面坡度识别入口坑右壁坡肩，并绘制其与片流前缘的位置历程。

在下方改 INPUT_DIR 可直接运行。也可使用 --input-dir 指定解压后的四工况父目录，
或单独指定一个包含逐时刻 CSV 的目录。文件名的时间就是入流后时间，无需减 15 s。
依赖 numpy 和 matplotlib。在原图和 CSV 的基础上，另绘 δ≥3 mm 区域和最下游 3 mm 前缘的 Θ₀.₀₈。
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------- 用户配置 --------------------------------------
INPUT_DIR = Path("/home/amber/postpro/Scour/vanTC/shields")
# 目录名与单宽入流量 q0 (cm²/s)；若改了目录名，请在这里同步。
CASES = {
    "alpha_band_shear_shields3114": 65,
    "alpha_band_shear_shields3116": 70,
    "alpha_band_shear_shields3118": 75,
    "alpha_band_shear_shields3119": 80,
}
TIME_MIN, TIME_MAX = 2.0, 30.0
SLOPE_THRESHOLD = 0.020                    # dη0.57/dx，m/m，右壁回落至此值
SLOPE_WINDOW = 5                           # 中心局部线性拟合，奇数个网格中心
CONFIRM_CELLS = 3                          # 连续低于或等于判据，排除单列波动
PIT_SEARCH_MAX_M = 0.30                    # 入口坑与其右壁主峰搜索范围，肩点可超出
X_LIMITS_M = None  # 两图共用。None 自动覆盖全部头部，也可设为 (0.0, 5.0)。
THICKNESS_M = 0.003
THETA_MAX, THETA_STEP = 0.05, 0.005
OVER_COLOR, AHEAD_COLOR, MISSING_COLOR = "#9e8a82", "#eceff2", "#a3afbd"
INFER_MISSING_BED = True                   # 无 0.57 列时用 η0.08 − 层厚估算
# ---------------------------------------------------------------------------
NAN = float("nan")
TEAL, RED, BLUE, SLATE, GOLD = "#70afa6", "#ad3150", "#164f9c", "#3d4e60", "#a4580d"
FRAME_NAME = re.compile(r"e_comparison_t([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\.csv$")

# 成图物理尺寸 16 cm × 12 cm；保存时不使用 bbox_inches="tight"，保证输出就是该尺寸。
FIG_WIDTH_CM, FIG_HEIGHT_CM = 16.0, 12.0
FIG_SIZE_IN = (FIG_WIDTH_CM / 2.54, FIG_HEIGHT_CM / 2.54)
EXPORT_DPI = 600

# 论文用字体与字号：Times New Roman + STIX 数学符号；按 16×12 cm 版面缩放。
# 本脚本独立运行，直接更新全局 rcParams，所有输出图统一生效。
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "figure.titlesize": 11.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
})


def time_files(directory, tmin, tmax):
    frames = {}
    for path in directory.glob("e_comparison_t*.csv"):
        match = FRAME_NAME.fullmatch(path.name)
        if match:
            t = float(match.group(1))
            if tmin <= t <= tmax:
                if t in frames:
                    raise ValueError(f"{directory} 有两个时间为 {t:g} s 的文件")
                frames[t] = path
    if not frames:
        raise ValueError(f"{directory} 找不到 {tmin:g}–{tmax:g} s 的逐时刻 CSV")
    return sorted(frames.items())


def interpolate_x(x, values, i, level):
    """在第 i、i+1 两个已知跨过阈值的相邻点之间插值。"""
    fraction = (level - values[i]) / (values[i + 1] - values[i])
    return float(x[i] + fraction * (x[i + 1] - x[i]))


def local_slope(x, bed, window):
    """在中心窗口对 eta=a+G*x 拟合。边界和缺测窗口不给出坡度。"""
    gradient = np.full(len(x), np.nan)
    if len(x) < window:
        return gradient
    xs = np.lib.stride_tricks.sliding_window_view(x, window)
    ys = np.lib.stride_tricks.sliding_window_view(bed, window)
    dx = xs - xs.mean(axis=1, keepdims=True)
    dy = ys - ys.mean(axis=1, keepdims=True)
    half = window // 2
    gradient[half:len(x)-half] = (dx * dy).sum(axis=1) / (dx * dx).sum(axis=1)
    return gradient


def shoulder_crossing(x, slope, peak, threshold):
    """峰后从 >threshold 降至 <=threshold 的交点，后续连续三列确认。"""
    for j in range(peak + 1, len(x) - CONFIRM_CELLS + 1):
        if not np.isfinite(slope[j]):
            break
        if slope[j-1] > threshold and np.all(slope[j:j+CONFIRM_CELLS] <= threshold):
            return interpolate_x(x, slope, j-1, threshold)
    return NAN


def scour_shoulder(x, bed, threshold, window):
    near = np.flatnonzero((x >= 0) & (x <= PIT_SEARCH_MAX_M) & np.isfinite(bed))
    result = dict(pit_min_x_m=NAN, wall_peak_x_m=NAN, wall_peak_slope=NAN,
                  scour_edge_x_m=NAN, edge_slope_001_x_m=NAN, edge_slope_003_x_m=NAN,
                  slope_threshold=threshold, slope_window_cells=window,
                  scour_status="no_inlet_bed")
    if not near.size:
        return result
    pit = near[np.argmin(bed[near])]
    result["pit_min_x_m"] = x[pit]
    slope = local_slope(x, bed, window)
    # 限于入口坑右侧的首段上升壁。遇到连续三列非正坡度或缺测就停止找峰。
    start = max(pit, window // 2)
    end = start
    seen_rise = False
    for j in range(start, len(x)):
        if x[j] > PIT_SEARCH_MAX_M or not np.isfinite(slope[j]):
            break
        if seen_rise and j + CONFIRM_CELLS <= len(x) and np.all(slope[j:j+CONFIRM_CELLS] <= 0):
            break
        seen_rise |= slope[j] > 0
        end = j + 1
    if not seen_rise:
        result["scour_status"] = "no_rising_wall"
        return result
    peak = start + int(np.argmax(slope[start:end]))
    result.update(wall_peak_x_m=x[peak], wall_peak_slope=slope[peak])
    for key, cutoff in (("scour_edge_x_m", threshold),
                        ("edge_slope_001_x_m", 0.01), ("edge_slope_003_x_m", 0.03)):
        if slope[peak] > cutoff:
            result[key] = shoulder_crossing(x, slope, peak, cutoff)
    if slope[peak] <= threshold:
        result["scour_status"] = "wall_too_gentle"
    elif np.isfinite(result["scour_edge_x_m"]):
        result["scour_status"] = "crossing"
    else:
        result["scour_status"] = "no_confirmed_flattening"
    return result


def thickness_front(x, h, level, head):
    """从头部向上游找最下游达标段的右端。缺测不跨越插值。"""
    above = np.flatnonzero(h >= level)
    if not above.size:
        return NAN
    i = above[-1]
    if not np.isfinite(h[i:]).all():
        return NAN
    if i == len(x) - 1:
        return float(x[i]) if np.isclose(x[i], head, atol=1e-9, rtol=0) else NAN
    return interpolate_x(x, h, i, level)


def read_frame(path, time, threshold, window, infer, *, return_shields=False):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float,
                         encoding="utf-8-sig", ndmin=1)
    names = set(data.dtype.names or ())
    required = {"x_m", "head_x_m", "band_thickness_m"}
    if required - names:
        raise ValueError(f"{path} 缺列 {sorted(required - names)}")
    hf = data["head_x_m"][np.isfinite(data["head_x_m"])]
    if not hf.size or not np.allclose(hf, hf[0], rtol=0, atol=1e-8):
        raise ValueError(f"{path} 的 head_x_m 缺失或不一致")
    head = float(hf[0])
    data = np.sort(data[np.isfinite(data["x_m"]) & (data["x_m"] <= head + 1e-9)],
                   order="x_m")
    x, h = data["x_m"], data["band_thickness_m"]
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError(f"{path} 需要至少两个不同的流向位置，且每列只能出现一次")
    if "eta_m_a057" in names and np.isfinite(data["eta_m_a057"]).any():
        bed, source = data["eta_m_a057"], "eta057"
    elif infer and "eta_m_a008" in names:
        bed, source = data["eta_m_a008"] - h, "eta008_minus_thickness"
    else:
        bed, source = np.full_like(h, np.nan), "unavailable"
    shoulder = scour_shoulder(x, bed, threshold, window)

    # 绿线覆盖所有中心层厚 ≥3 mm 的单元，包括与入口分开的下游小段。
    mid = (x[:-1] + x[1:]) / 2
    faces = np.r_[x[0] - (mid[0] - x[0]), mid, x[-1] + (x[-1] - mid[-1])]
    change = np.diff(np.r_[False, h >= THICKNESS_M, False].astype(int))
    starts, stops = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    segments = [[(faces[a], time), (faces[b], time)] for a, b in zip(starts, stops)]
    record = dict(time_s=time, head_x_m=head,
                  front_2mm_x_m=thickness_front(x, h, .002, head),
                  front_3mm_x_m=thickness_front(x, h, THICKNESS_M, head),
                  bed_source=source, **shoulder)
    n_cells = int(stops[-1] - starts[-1]) if starts.size else 0
    record["last_3mm_segment_n_cells"] = n_cells
    record["last_3mm_segment_length_mm"] = 5.0 * n_cells if np.isfinite(h).any() else np.nan
    if return_shields:
        # 始终读取明确标注为 α_s=0.08 的列。老格式缺列时仍可输出原有床面结果。
        key = "shields_tangent_a008"
        theta = data[key] if key in names else np.full(len(x), np.nan)
        theta = np.where(np.isfinite(theta), theta, np.nan)
        if key not in names:
            print(f"{path}: 缺少 {key} 列，本帧 Θ 记为 NaN。")
        front = record["front_3mm_x_m"]
        # 插值保留完整的流向数组。相邻端点缺测时不会跨缺测区补值。
        front_theta = (float(np.interp(front, x, theta, left=np.nan, right=np.nan))
                       if np.isfinite(front) else np.nan)
        record["theta_a008_at_3mm_front"] = front_theta
        selected = np.isfinite(h) & (h >= THICKNESS_M)
        field_row = dict(missing_h=np.column_stack((faces[:-1], faces[1:]))[~np.isfinite(h)],
                         time_s=time, head_x_m=head, front_3mm_x_m=front,
                         theta_front=front_theta, x_left=faces[:-1][selected],
                         x_right=faces[1:][selected], x=x[selected],
                         thickness_mm=1000.0*h[selected], theta=theta[selected])
        return record, segments, field_row
    return record, segments


def common_x_limits(table):
    """将所有工况的最远头部向上取到整刻度。两张图共用一次计算结果。"""
    xmax = max(row["head_x_m"] for row in table)
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(0, max(1.02*xmax, 0.01))
    return (0.0, float(ticks[-1]))


def draw_markers(ax, rows):
    """坑、坡肩、片流前端、浊流头部和最大间距在两张图中均取自同一组记录。"""
    def column(name):
        return np.asarray([r[name] for r in rows])

    t, head, front = column("time_s"), column("head_x_m"), column("front_3mm_x_m")
    source = column("bed_source")
    ax.plot(head, t, "--", color=SLATE, lw=1.0, zorder=4)
    ax.plot(front, t, "D", ms=3.8, mfc="none", mec=BLUE, mew=0.9, zorder=6)
    pit = np.where(source == "eta057", column("pit_min_x_m"), np.nan)
    ax.plot(pit, t, "v", ms=2.7, color="#916415", zorder=5)
    for src, style in (("eta057", "-"), ("eta008_minus_thickness", "--")):
        edge = np.where(source == src, column("scour_edge_x_m"), np.nan)
        ax.plot(edge, t, style, marker="s", ms=2.3, color=GOLD, lw=1.1, zorder=7)
    gap = head - front
    if np.isfinite(gap).any():
        j = np.nanargmax(gap)
        x_gap = float(front[j])
        ax.axvline(x_gap, color=RED, ls=(0, (5, 3)), lw=0.9, zorder=3.5)
        ax.scatter(front[j], t[j], s=62, facecolors="none", edgecolors=RED, lw=0.9, zorder=8)
        # 在该竖线的底端标出对应的 x 值（放在竖线右侧，避免压线）。
        ax.annotate(f"x = {x_gap:.3f} m", xy=(x_gap, 0.0),
                    xycoords=("data", "axes fraction"), xytext=(8, 2),
                    textcoords="offset points", rotation=0, ha="left", va="bottom",
                    fontsize=8.0, color=RED, fontweight="bold", zorder=9)


def draw_shields_cells(ax, fields, half_height, xmax, cmap, norm):
    """逐个单元绘色。条带高度仅供显示，不在输出时刻之间插值。"""
    polygons, values = [], []
    for field in fields:
        t = field["time_s"]
        y0, y1 = t - half_height, t + half_height
        head = field["head_x_m"]
        if head < xmax:
            ax.fill_betweenx([y0, y1], head, xmax, color=AHEAD_COLOR, lw=0, zorder=0.5)
        for left, right in field["missing_h"]:
            ax.fill_betweenx([y0, y1], left, right, color=MISSING_COLOR, lw=0, zorder=1)
        for left, right in zip(field["x_left"], field["x_right"]):
            polygons.append(((left, y0), (right, y0), (right, y1), (left, y1)))
        values.extend(field["theta"])
    cells = PolyCollection(polygons, cmap=cmap, norm=norm, edgecolors="none",
                           antialiaseds=False, zorder=2)
    cells.set_array(np.ma.masked_invalid(np.asarray(values, dtype=float)))
    ax.add_collection(cells)


def plot_cases(results, threshold, path, *, xlim, fields_by_case=None):
    """同一布局绘制 scour 图及叠加局部 Shields 数的图，坐标及叠加要素严格对齐。"""
    shields = fields_by_case is not None
    n = len(results)
    cols = min(2, n)
    nrows = (n + cols - 1) // cols
    times = np.unique([r["time_s"] for _, _, rows, _ in results for r in rows])
    dt = np.min(np.diff(times)) if times.size > 1 else 1.0
    half_height = 0.32 * dt
    fig, axes = plt.subplots(nrows, cols, squeeze=False, sharex=True, sharey=True,
                             figsize=FIG_SIZE_IN)
    # 两图都保留右侧色标槽，保证输出 PNG 内坐标框的像素位置也一致。
    fig.subplots_adjust(left=.075 if cols == 2 else .10, right=.884,
                        bottom=.19 if nrows > 1 else .35, top=.86 if nrows > 1 else .81,
                        hspace=.28, wspace=.12)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_over(OVER_COLOR)
    cmap.set_bad(MISSING_COLOR)
    norm = Normalize(0.0, THETA_MAX, clip=False)
    for i, (name, q, rows, segments) in enumerate(results):
        ax = axes.flat[i]
        if shields:
            draw_shields_cells(ax, fields_by_case[name], half_height, xlim[1], cmap, norm)
        if segments:
            lines = np.asarray(segments, dtype=float).copy()
            if shields:
                # 在色带下边沿画出原图的绿色达标区段，不覆盖格点中心的 Θ 颜色。
                lines[:, :, 1] -= half_height
            ax.add_collection(LineCollection(lines, colors=TEAL, linewidths=.85 if shields else 2.0,
                                             capstyle="butt", zorder=3))
        draw_markers(ax, rows)
        panel = name if q is None else rf"$q_0={q:g}\ \mathrm{{cm^2/s}}$"
        ax.set_title(rf"({chr(97 + i)}) {panel}", loc="left", pad=4)
        ax.set_xlim(*xlim)
        ax.set_ylim(times[0] - .55*dt, times[-1] + .55*dt)
        ax.set_axisbelow(True)
        ax.grid(color="#e4e9ee", lw=.55)
        ax.spines[["top", "right"]].set_visible(False)
        if i % cols == 0:
            ax.set_ylabel(r"$t$ (s)")
        if i + cols >= n:
            ax.set_xlabel("Streamwise position (m)")
    stride = max(1, int(np.ceil(len(times) / 13)))
    axes.flat[0].set_yticks(np.unique(np.r_[times[::stride], times[-1]]))
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    handles = [
        Line2D([], [], marker="D", mfc="none", mec=BLUE, ls="none", label="3 mm front"),
        Line2D([], [], color=TEAL, lw=2 if shields else 2.0, label="Layer ≥ 3 mm"),
        Line2D([], [], color=SLATE, ls="--", label="Current head"),
        Line2D([], [], color="#916415", marker="v", ls="none", label="Near-inlet bed minimum"),
        Line2D([], [], mec=RED, mfc="none", marker="o", ms=6, ls="none",
               label="Maximum 3 mm front–head gap"),
        Line2D([], [], color=GOLD, marker="s", ms=3, label="Scour shoulder"),
    ]
    if any(r["bed_source"] == "eta008_minus_thickness" for _, _, rows, _ in results for r in rows):
        handles.append(Line2D([], [], color=GOLD, ls="--", marker="s", ms=3,
                              label="Shoulder (inferred bed)"))
    title = "Sheet-flow fronts and the inlet scour shoulder"
    # subtitle = f"Downstream shoulder where the bed slope falls to {threshold:g} m/m."
    if shields:
        title = "Shields number at the sheet-flow upper interface"
        subtitle = r"Cell colors show $\Theta_{0.08}$ where layer thickness reaches 3 mm. Green lines mark the extent of each segment."
        handles.extend([
            Patch(facecolor="white", edgecolor="#c4cbd1", label="Layer < 3 mm"),
            Patch(facecolor=AHEAD_COLOR, label="Ahead of current head"),
            Patch(facecolor=OVER_COLOR, label=rf"$\Theta_{{0.08}} > {THETA_MAX:g}$"),
        ])
        if any(len(f["missing_h"]) or not np.isfinite(f["theta"]).all()
               for fields in fields_by_case.values() for f in fields):
            handles.append(Patch(facecolor=MISSING_COLOR, label="Missing thickness or Shields value"))
        cax = fig.add_axes([.904, .34 if nrows > 1 else .31, .013, .40])
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max")
        ticks = np.arange(round(THETA_MAX / THETA_STEP) + 1) * THETA_STEP
        cbar.set_ticks(ticks, labels=[f"{v:.3f}" for v in ticks])
        cbar.ax.tick_params(labelsize=7.5, length=3)
        cbar.set_label(r"Shields number $\Theta_{0.08}$", fontsize=8.5)
        cbar.outline.set_linewidth(.5)
    # fig.text(fig.subplotpars.left, .975, title, va="top", fontsize=11.0, weight="semibold", color="#1b3347")
    # fig.text(fig.subplotpars.left, .925 if nrows > 1 else .90, subtitle, va="top", fontsize=7.5, color=SLATE)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.49, .019),
               ncol=4 if cols == 2 else 2, frameon=False, fontsize=7.0)
    fig.savefig(path, dpi=EXPORT_DPI, facecolor="white")
    plt.close(fig)


def plot_front_shields(results, path):
    """Compare the interpolated Shields number at the downstream 3 mm front."""
    fig, ax = plt.subplots(figsize=FIG_SIZE_IN, constrained_layout=True)
    colors = ["#28659a", "#c35e25", "#19846b", "#8253a1"]
    markers = ["o", "s", "^", "D"]
    all_times = sorted({row["time_s"] for _, _, rows, _ in results for row in rows})
    for i, (name, q, rows, _) in enumerate(results):
        by_time = {row["time_s"]: row["theta_a008_at_3mm_front"] for row in rows}
        y = [by_time.get(t, np.nan) for t in all_times]
        label = name if q is None else rf"$q_0={q:g}$"
        ax.plot(all_times, y, lw=1.2, marker=markers[i % len(markers)],
                markersize=3.0, color=colors[i % len(colors)], label=label)
    ax.set_title("Shields number at the downstream 3 mm front", loc="left", pad=12,
                 weight="semibold", color="#20394d")
    ax.set_xlabel(r"$t$ (s)")
    ax.set_ylabel(r"Shields number $\Theta_{0.08}$")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(title=r"Inflow discharge (cm$^2$/s)", frameon=False, ncol=min(2,len(results)),
              fontsize=7.0, title_fontsize=7.0)
    fig.savefig(path, dpi=EXPORT_DPI, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="四工况父目录或单工况 CSV 目录")
    parser.add_argument("--output-dir", type=Path, help="默认在输入目录下建立 scour_slope_history/")
    parser.add_argument("--time-min", type=float, default=TIME_MIN)
    parser.add_argument("--time-max", type=float, default=TIME_MAX)
    parser.add_argument("--slope", type=float, default=SLOPE_THRESHOLD, help="坑右壁坡肩阈值，单位 m/m")
    parser.add_argument("--window", type=int, default=SLOPE_WINDOW, help="坡度拟合窗口，至少 3 个点的奇数")
    parser.add_argument("--no-inferred-bed", action="store_true", help="缺少 0.57 界面时不估算坑缘")
    parser.add_argument("--xlim", type=float, nargs=2, metavar=("XMIN", "XMAX"), default=X_LIMITS_M,
                        help="两张时空图共用的绝对 x 范围，单位 m。默认按所有工况确定。")
    args = parser.parse_args()
    if args.xlim is not None and (not np.isfinite(args.xlim).all() or args.xlim[0] >= args.xlim[1]):
        parser.error("--xlim 需要两个有限且递增的数值")
    if args.time_min > args.time_max or not np.isfinite([args.time_min,args.time_max,args.slope]).all():
        parser.error("时间范围或坡度阈值无效")
    if args.slope <= 0 or args.window < 3 or args.window % 2 == 0:
        parser.error("坡度阈值须为正，窗口须为不小于 3 的奇数")
    root = args.input_dir.expanduser()
    if any(root.glob("e_comparison_t*.csv")):
        cases = [(root, CASES.get(root.name))]
    else:
        cases = [(root / name, q) for name, q in CASES.items()
                 if (root / name).is_dir()]
    if not cases:
        parser.error(f"{root} 中找不到 e_comparison_t*.csv 或配置的工况子目录")
    results, table, shields_rows = [], [], []
    for directory, q in cases:
        rows, segments = [], []
        for t, path in time_files(directory, args.time_min, args.time_max):
            row, parts, field_row = read_frame(path, t, args.slope, args.window,
                                               INFER_MISSING_BED and not args.no_inferred_bed,
                                               return_shields=True)
            shields_rows.append(dict(case=directory.name, q0_cm2_s=q, **field_row))
            rows.append(row)
            segments.extend(parts)
            table.append(dict(case=directory.name, q0_cm2_s=q, **row))
        results.append((directory.name, q, rows, segments))
        hits = sum(row["scour_status"] == "crossing" for row in rows)
        print(f"{directory.name}: {hits}/{len(rows)} 帧识别到坑缘")
    out = (args.output_dir or root / "scour_slope_history").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scour_slope_history.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    # 宽表：一行一个时间，每个 q 一列，写入该时刻 ≥3 mm 层（最下游段）的长度。
    def length_key(directory, q):
        return (f"q{q:g}_3mm_length_mm" if q is not None
                else f"{directory.name}_3mm_length_mm")

    all_times = sorted({row["time_s"] for row in table})
    wide = {t: {"Time": t} for t in all_times}
    for (directory, q), (_, _, rows, _) in zip(cases, results):
        key = length_key(directory, q)
        for row in rows:
            wide[row["time_s"]][key] = row["last_3mm_segment_length_mm"]
    fieldnames = ["Time"] + [length_key(directory, q) for directory, q in cases]
    with (out / "scour_3mm_length_by_time.csv").open(
            "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="")
        writer.writeheader()
        for t in all_times:
            writer.writerow(wide[t])
    print(f"3 mm 长度宽表: {out / 'scour_3mm_length_by_time.csv'}")

    xlim = tuple(args.xlim) if args.xlim is not None else common_x_limits(table)
    print(f"两张时空图共用 x 范围 {xlim[0]:g}–{xlim[1]:g} m")
    # 四个工况拼成一张 2×2 主图（每格左上角标注 (a)–(d) 与 q0）。
    plot_cases(results, args.slope,
               out / "sheet_flow_scour_slope_history.png", xlim=xlim)
    with (out / "shields_a008_cells_ge3mm.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "q0_cm2_s", "time_s", "x_m", "thickness_mm", "shields_tangent_a008"])
        for field in shields_rows:
            prefix = [field["case"], field["q0_cm2_s"], field["time_s"]]
            for x, thickness, theta in zip(field["x"], field["thickness_mm"], field["theta"]):
                writer.writerow([*prefix, x, thickness, theta])
    fields_by_case = {name: [] for name, _, _, _ in results}
    for field in shields_rows:
        fields_by_case[field["case"]].append(field)
    plot_cases(results, args.slope, out / "shields_a008_3mm_zones.png",
               xlim=xlim, fields_by_case=fields_by_case)
    plot_front_shields(results, out / "shields_a008_3mm_front.png")
    print(f"输出目录 {out.resolve()}")


if __name__ == "__main__":
    main()