#!/usr/bin/env python3
"""同 scour.py，但片流层判据为 2.5 mm（3 mm 版本的副本）。
从逐时刻 CSV 用床面坡度识别入口坑右壁坡肩，并绘制其与片流前缘的位置历程。

在下方改 INPUT_DIR 可直接运行。也可使用 --input-dir 指定解压后的四工况父目录，
或单独指定一个包含逐时刻 CSV 的目录。文件名的时间就是入流后时间，无需减 15 s。
依赖 numpy 和 matplotlib。输出 PNG 和逐时刻位置 CSV。
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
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
TIME_MIN, TIME_MAX = 2.0, 30.0             # 与原图相同；可改为 34 s
SLOPE_THRESHOLD = 0.020                    # dη0.57/dx，m/m，右壁回落至此值
SLOPE_WINDOW = 5                           # 中心局部线性拟合，奇数个网格中心
CONFIRM_CELLS = 3                          # 连续低于或等于判据，排除单列波动
PIT_SEARCH_MAX_M = 0.30                    # 入口坑与其右壁主峰搜索范围，肩点可超出
INFER_MISSING_BED = True                   # 无 0.57 列时用 η0.08 − 层厚估算
LAYER_LEVEL_MM = 2.5                       # 片流层厚度判据 (mm)
LAYER_LEVEL_M = LAYER_LEVEL_MM / 1000.0
LAYER_TAG = "2p5mm"                        # 用于 CSV 列名和输出文件名
# 成图物理尺寸 16 cm × 12 cm；保存时不使用 bbox_inches="tight"，保证输出就是该尺寸。
FIG_WIDTH_CM, FIG_HEIGHT_CM = 16.0, 12.0
FIG_SIZE_IN = (FIG_WIDTH_CM / 2.54, FIG_HEIGHT_CM / 2.54)
EXPORT_DPI = 600
# 按 16×12 cm 版面缩放后的字号（pt）
FONT_RC = {
    "font.size": 8.0,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
}
plt.rcParams.update(FONT_RC)
# ---------------------------------------------------------------------------
NAN = float("nan")
TEAL, RED, BLUE, SLATE, GOLD = "#70afa6", "#ad3150", "#164f9c", "#3d4e60", "#a4580d"
FRAME_NAME = re.compile(r"e_comparison_t([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\.csv$")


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


def read_frame(path, time, threshold, window, infer):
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

    # 绿线覆盖所有中心层厚 ≥2.5 mm 的单元，包括与入口分开的下游小段。
    mid = (x[:-1] + x[1:]) / 2
    faces = np.r_[x[0] - (mid[0] - x[0]), mid, x[-1] + (x[-1] - mid[-1])]
    change = np.diff(np.r_[False, h >= LAYER_LEVEL_M, False].astype(int))
    starts, stops = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    segments = [[(faces[a], time), (faces[b], time)] for a, b in zip(starts, stops)]
    record = dict(time_s=time, head_x_m=head,
                  front_2mm_x_m=thickness_front(x, h, .002, head),
                  front_2p5mm_x_m=thickness_front(x, h, LAYER_LEVEL_M, head),
                  bed_source=source, **shoulder)
    n_cells = int(stops[-1] - starts[-1]) if starts.size else 0
    record["last_2p5mm_segment_n_cells"] = n_cells
    record["last_2p5mm_segment_length_mm"] = 5.0 * n_cells if np.isfinite(h).any() else np.nan
    return record, segments


def plot_cases(results, threshold, path):
    n = len(results)
    cols = min(2, n)
    nr = (n + cols - 1) // cols
    fig, axes = plt.subplots(nr, cols, figsize=FIG_SIZE_IN,
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.085, right=.975, top=.85, bottom=.22, hspace=.23, wspace=.12)
    has_proxy = False
    for i, (case_name, q, rows, segments) in enumerate(results):
        ax = axes.flat[i]
        def values(key):
            return np.asarray([row[key] for row in rows])
        t, head = values("time_s"), values("head_x_m")
        front_layer, edge = values("front_2p5mm_x_m"), values("scour_edge_x_m")
        source = values("bed_source")
        has_proxy |= np.any(source == "eta008_minus_thickness")
        ax.add_collection(LineCollection(segments, colors=TEAL, linewidths=3.9, zorder=2))
        ax.plot(head, t, "--", color=SLATE, lw=1.5)
        # ax.plot(values("front_2mm_x_m"), t, "D", ms=6.3, mfc="none", mec=BLUE, zorder=5)
        ax.plot(front_layer, t, "D", ms=6.3, mfc="none", mec=BLUE, zorder=5)
        direct = source == "eta057"
        ax.plot(np.where(direct, values("pit_min_x_m"), np.nan), t, "v", ms=3.7,
                color="#916415", zorder=4)
        # 保留 NaN，无法识别时断开。浅色带给出 0.01 和 0.03 两个坡度判据之间的位置范围。
        # ax.fill_betweenx(t, values("edge_slope_001_x_m"), values("edge_slope_003_x_m"),
        #                  color=GOLD, alpha=.15, lw=0, zorder=1)
        for src, style in (("eta057", "-"), ("eta008_minus_thickness", "--")):
            ax.plot(np.where(source == src, edge, np.nan), t, style, marker="s",
                    ms=3.2, color=GOLD, lw=1.6, zorder=7)
        gap = head - front_layer
        if np.isfinite(gap).any():
            j = np.nanargmax(gap)
            ax.scatter(front_layer[j], t[j], s=146, facecolors="none", edgecolors=RED, lw=1.1)
        ax.set_title(case_name if q is None else rf"$q_0={q:g}$ cm$^2$/s", loc="left", pad=5)
        ax.grid(color="#e4e9ee", lw=.6)
        ax.spines[["top","right"]].set_visible(False)
        if i % cols == 0:
            ax.set_ylabel("Time since inflow (s)")
        if i + cols >= n:
            ax.set_xlabel("Streamwise distance from inlet (m)")
    saved_times = np.unique([row["time_s"] for _, _, rows, _ in results for row in rows])
    stride = max(1, int(np.ceil(len(saved_times) / 13)))
    axes.flat[0].set_yticks(np.unique(np.r_[saved_times[::stride], saved_times[-1]]))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    handles = [
        # Line2D([], [], marker="D", mfc="none", mec=BLUE, ls="none", label="2 mm front"),
        Line2D([], [], marker="D", mfc="none", mec=BLUE, ls="none", label="2.5 mm front"),
        Line2D([], [], color=TEAL, lw=4, label="Layer ≥ 2.5 mm"),
        Line2D([], [], color=SLATE, ls="--", label="Current head"),
        Line2D([], [], color="#916415", marker="v", ls="none", label="Near-inlet bed minimum"),
        Line2D([], [], mec=RED, mfc="none", marker="o", ms=10, ls="none", label="Maximum 2.5 mm front–head gap"),
        Line2D([], [], color=GOLD, marker="s", ms=4, label="Scour shoulder"),
    ]
    # handles.append(Patch(facecolor=GOLD, alpha=.15, label="Slope sensitivity (0.01–0.03)"))
    if has_proxy:
        handles.append(Line2D([], [], color=GOLD, ls="--", marker="s", ms=4,
                              label="Shoulder (inferred bed)"))
    fig.text(.085,.952,"Sheet-flow fronts and the inlet scour shoulder",
             fontsize=9.5 if n == 1 else 11.0, weight="semibold", color="#1b3347")
    fig.text(.085,.908,f"Downstream shoulder where the bed slope falls to {threshold:g} m/m.",
             fontsize=7.5, color=SLATE)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52,.02),
               ncol=4 if cols==2 else 3, frameon=False, fontsize=7.0)
    fig.savefig(path, dpi=EXPORT_DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="四工况父目录或单工况 CSV 目录")
    parser.add_argument("--output-dir", type=Path, help="默认在输入目录下建立 scour_slope_history_2p5mm/")
    parser.add_argument("--time-min", type=float, default=TIME_MIN)
    parser.add_argument("--time-max", type=float, default=TIME_MAX)
    parser.add_argument("--slope", type=float, default=SLOPE_THRESHOLD, help="坑右壁坡肩阈值，单位 m/m")
    parser.add_argument("--window", type=int, default=SLOPE_WINDOW, help="坡度拟合窗口，至少 3 个点的奇数")
    parser.add_argument("--no-inferred-bed", action="store_true", help="缺少 0.57 界面时不估算坑缘")
    args = parser.parse_args()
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
    results, table = [], []
    for directory, q in cases:
        rows, segments = [], []
        for t, path in time_files(directory, args.time_min, args.time_max):
            row, parts = read_frame(path, t, args.slope, args.window, INFER_MISSING_BED and not args.no_inferred_bed)
            rows.append(row)
            segments.extend(parts)
            table.append(dict(case=directory.name, q0_cm2_s=q, **row))
        results.append((directory.name, q, rows, segments))
        hits = sum(row["scour_status"] == "crossing" for row in rows)
        print(f"{directory.name}: {hits}/{len(rows)} 帧识别到坑缘")
    out = (args.output_dir or root / "scour_slope_history_2p5mm").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scour_slope_history.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    # 宽表：一行一个时间，每个 q 一列，写入该时刻 ≥2.5 mm 层（最下游段）的长度。
    def length_key(directory, q):
        return (f"q{q:g}_{LAYER_TAG}_length_mm" if q is not None
                else f"{directory.name}_{LAYER_TAG}_length_mm")

    all_times = sorted({row["time_s"] for row in table})
    wide = {t: {"Time": t} for t in all_times}
    for (directory, q), (_, _, rows, _) in zip(cases, results):
        key = length_key(directory, q)
        for row in rows:
            wide[row["time_s"]][key] = row["last_2p5mm_segment_length_mm"]
    fieldnames = ["Time"] + [length_key(directory, q) for directory, q in cases]
    with (out / f"scour_{LAYER_TAG}_length_by_time.csv").open(
            "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="")
        writer.writeheader()
        for t in all_times:
            writer.writerow(wide[t])
    print(f"{LAYER_LEVEL_MM:g} mm 长度宽表: {out / f'scour_{LAYER_TAG}_length_by_time.csv'}")

    plot_cases(results, args.slope, out / f"sheet_flow_scour_slope_history_{LAYER_TAG}.png")
    print(f"输出目录 {out.resolve()}")


if __name__ == "__main__":
    main()