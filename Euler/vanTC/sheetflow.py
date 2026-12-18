#!/usr/bin/env python3
"""沙相片流层速度：按每列 eta_057、eta_008 定位，在物理 x-y 网格中插值。

放在 station_sheet_front_flow.py 同目录；其余文件名可由 --base-script 指定。
python3 plot_sheet_layer_velocity.py --time-min 18 --time-max 18 --foam-time-offset 15

层内背景为沙相网格 y 分量 (m/s)，箭头为实验室系的 (Ux, Uy)。
默认画给定时间范围内、具有上下界面的全部 CSV 位置。每帧共用一条对称色标，
--uy-limit 可固定全部时刻的色标。图存放在 CSV 目录的 band_front/flow_fields。
"""

import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sheet_ribbon(base, sampler, solid_xy, table, x_limits=None):
    """Sample the native sediment velocity across the observed layer; do not extrapolate."""
    columns = table[1]
    for surface in ("eta_m_a057", "eta_m_a008"):
        if surface not in columns:
            raise ValueError(f"CSV 缺少 {surface}，需要同时导出 0.57 和 0.08 两个界面")
    x = base.col(table, "x_m").copy()
    if not np.isfinite(x).all():
        recovered = base.front_head_x(table) - base.col(table, "distance_behind_head_m")
        x = np.where(np.isfinite(x), x, recovered)
    if not np.isfinite(x).all():
        raise ValueError("CSV 中含无法定位的 x 坐标，请检查 x_m 或 head_x_m 及 distance_behind_head_m")
    lower = base.col(table, "eta_m_a057")
    upper = base.col(table, "eta_m_a008")
    # Use the observed spacing of CSV stations; some exports sample every few mesh columns.
    all_x = np.unique(x)
    steps = np.diff(all_x)
    if x_limits is not None:
        keep = (x >= x_limits[0]) & (x <= x_limits[1])
        x, lower, upper = x[keep], lower[keep], upper[keep]
    if not len(x):
        raise ValueError("指定 x 范围内没有 CSV 测点")
    x, first, counts = np.unique(x, return_index=True, return_counts=True)
    lower, upper = lower[first].copy(), upper[first].copy()
    valid = (counts == 1) & np.isfinite(lower) & np.isfinite(upper) & (upper > lower)
    lower[~valid] = np.nan
    upper[~valid] = np.nan

    brackets = [base.cell_bracket(sampler.x, value) for value in x]
    # Leave a break for a dropped station on a locally regular sequence. Uniformly
    # downsampled CSVs still support interpolation between their adjacent stations.
    gaps = []
    for i in range(1, len(x)):
        left, right = brackets[i-1], brackets[i]
        if not left or not right or right[0][0] - left[-1][0] <= 1:
            continue
        k = np.searchsorted(all_x, x[i-1])
        neighbours = np.r_[steps[max(0, k-2):k], steps[k+1:k+3]]
        if neighbours.size and steps[k] > 1.6 * np.median(neighbours):
            gaps.append(i)
    if gaps:
        positions = np.asarray(gaps)
        x = np.insert(x, positions, (x[positions-1] + x[positions]) / 2)
        lower, upper = (np.insert(values, positions, np.nan) for values in (lower, upper))
        for i in reversed(gaps):
            brackets.insert(i, ())

    # These are display samples, not additional CFD cells. Always retain the exact midpoint.
    fraction = np.linspace(0., 1., 33)
    velocity = np.full((2, fraction.size, len(x)), np.nan)
    if solid_xy is None or solid_xy.shape != (2, sampler.n_cells):
        raise ValueError("缺少有效的二维沙相速度分量 (Ux, Uy)")
    for i, bracket in enumerate(brackets):
        if not bracket or not np.isfinite(lower[i]):
            continue
        target = lower[i] + fraction * (upper[i] - lower[i])
        sampled = np.zeros((2, fraction.size))
        for j, weight in bracket:
            native_y, ids = sampler.columns[j]
            for component in range(2):
                source = solid_xy[component, ids]
                source = np.where(np.isfinite(source), source, np.nan)
                # np.interp returns NaN in intervals touching NaN, but preserves exact valid centres.
                sampled[component] += weight * np.interp(
                    target, native_y, source, left=np.nan, right=np.nan)
        velocity[:, :, i] = sampled
    return x, lower, upper, fraction, velocity[0], velocity[1]


def draw_sheet_layer(x, lower, upper, fraction, ux_grid, uy_grid, t, raw_time, path,
                     *, uy_limit=None, head_x=np.nan, arrow_count=36):
    """Colour the physical layer by signed sediment Uy; anchor sampled vectors to its midpoint."""
    if uy_limit is not None and not (np.isfinite(uy_limit) and uy_limit > 0):
        raise ValueError("uy_limit must be a positive finite speed in m/s")
    if arrow_count < 1:
        raise ValueError("arrow_count must be positive")
    mid_rows = np.flatnonzero(np.isclose(fraction, 0.5, rtol=0, atol=1e-12))
    if len(mid_rows) != 1:
        raise ValueError("Layer sampling must include its midpoint")
    mid = mid_rows[0]
    geometry = np.isfinite(x) & np.isfinite(lower) & np.isfinite(upper) & (upper > lower)
    finite = np.isfinite(uy_grid) & geometry[None, :]
    if not finite.any():
        return False

    values = uy_grid[finite]
    peak = float(np.max(np.abs(values)))
    limit = uy_limit if uy_limit is not None else (peak or 1.0)
    norm = matplotlib.colors.Normalize(vmin=-limit, vmax=limit)
    cmap = plt.get_cmap("RdBu_r")
    fig = plt.figure(figsize=(10.5, 4.4), constrained_layout=True)
    layout = fig.add_gridspec(2, 2, height_ratios=[1, 0.10], width_ratios=[1, 0.032])
    ax = fig.add_subplot(layout[0, 0])
    cax = fig.add_subplot(layout[0, 1])
    key_ax = fig.add_subplot(layout[1, :])
    key_ax.axis("off")
    try:
        y = lower[None, :] + fraction[:, None] * (upper - lower)[None, :]
        # Only colour cells enclosed by four finite samples within consecutive valid columns.
        edges = np.flatnonzero(np.diff(np.r_[False, geometry, False].astype(int)))
        for first, stop in zip(edges[::2], edges[1::2]):
            sl = slice(first, stop)
            xs, ys, vals = x[sl], y[:, sl], uy_grid[:, sl]
            good = finite[:, sl]
            drawn = np.zeros_like(good)
            if len(xs) > 1:
                faces = good[:-1, :-1] & good[:-1, 1:] & good[1:, :-1] & good[1:, 1:]
                if faces.any():
                    # Extend each measured node's colour to its neighbours only within the layer.
                    face_vals = np.full(faces.shape, np.nan)
                    face_vals[faces] = (vals[:-1, :-1][faces] + vals[:-1, 1:][faces] +
                                        vals[1:, :-1][faces] + vals[1:, 1:][faces]) * 0.25
                    ax.pcolormesh(np.broadcast_to(xs, ys.shape), ys, np.ma.masked_invalid(face_vals),
                                  cmap=cmap, norm=norm, shading="flat", rasterized=True)
                    drawn[:-1, :-1] |= faces
                    drawn[1:, :-1] |= faces
                    drawn[:-1, 1:] |= faces
                    drawn[1:, 1:] |= faces
            # Isolated finite samples have no supported area on either side.
            iy, ix = np.nonzero(good & ~drawn)
            if len(ix):
                ax.scatter(xs[ix], ys[iy, ix], c=vals[iy, ix], cmap=cmap, norm=norm,
                           s=9, linewidths=0, zorder=2)

        for heights, level, colour, style in ((lower, "0.57", "#634623", "-"),
                                               (upper, "0.08", "#285671", "--")):
            marked = np.where(geometry, heights, np.nan)
            ax.plot(x, marked, ls=style, color=colour, lw=1.15,
                    label=rf"$\alpha_s={level}$", zorder=3)

        paired = geometry & np.isfinite(ux_grid[mid]) & np.isfinite(uy_grid[mid])
        ids = np.flatnonzero(paired)
        if ids.size:
            tx = np.linspace(x[ids[0]], x[ids[-1]], min(arrow_count, len(ids)))
            # Select actual stations closest to evenly spaced targets.
            right = np.clip(np.searchsorted(x[ids], tx), 0, len(ids) - 1)
            left = np.maximum(0, right - 1)
            choose_left = np.abs(tx - x[ids[left]]) < np.abs(x[ids[right]] - tx)
            pick = ids[np.unique(np.where(choose_left, left, right))]
            speed = np.hypot(ux_grid[mid, pick], uy_grid[mid, pick])
            pick = pick[speed > 0]
            if pick.size:
                reference = float(f"{np.max(speed):.2g}")
                quiver = ax.quiver(x[pick], y[mid, pick], ux_grid[mid, pick], uy_grid[mid, pick],
                                   color="#182731", edgecolors="white", linewidths=0.45,
                                   angles="uv", pivot="mid", scale_units="width",
                                   scale=reference * max(20, arrow_count), width=0.0032,
                                   minlength=0, zorder=5)
                ax.quiverkey(quiver, 0.84, 1.035, reference, f"{reference:g} m/s",
                             coordinates="axes", labelpos="E", fontproperties={"size": 9})
        finite_x = x[np.isfinite(x)]
        if np.isfinite(head_x) and finite_x.min() <= head_x <= finite_x.max():
            ax.axvline(head_x, ls=":", lw=1, color="#393745", label="Current head")
        if len(finite_x) > 1:
            ax.set_xlim(finite_x.min(), finite_x.max())
        else:
            ax.set_xticks(finite_x)
        bottom, top = float(lower[geometry].min()), float(upper[geometry].max())
        pad = 0.13 * (top - bottom)
        ax.set_ylim(bottom - pad, top + pad)
        ax.set_xlabel("Streamwise position x (m)")
        ax.set_ylabel("y (m)")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.tick_params(labelsize=11)
        ax.set_title("Midpoint arrows show physical velocity angles", loc="left", fontsize=10)
        fig.suptitle(f"Sediment velocity in the sheet-flow layer   |   t = {t:g} s"
                     f"   (field time {raw_time:g} s)", fontsize=14)
        handles, labels = ax.get_legend_handles_labels()
        key_ax.legend(handles, labels, loc="center", ncol=len(labels), frameon=False, fontsize=10)
        lo_clipped, hi_clipped = values.min() < -limit, values.max() > limit
        extend = {(False, False): "neither", (True, False): "min",
                  (False, True): "max", (True, True): "both"}[(lo_clipped, hi_clipped)]
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                          cax=cax, extend=extend)
        cb.set_label(r"Sediment $u_{s,y}$ (m/s)", fontsize=11)
        cb.ax.tick_params(labelsize=9)
        if peak == 0 and uy_limit is None:
            cb.set_ticks([0.0])
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        return True
    finally:
        plt.close(fig)


def load_base(path):
    """载入用户正在用的网格/时间读取函数，并沿用脚本内配置的工况目录。"""
    if not path.is_file():
        raise ValueError(f"找不到 {path}；请与 station_sheet_front_flow.py 放在一起，"
                         "或通过 --base-script 指定该脚本")
    spec = importlib.util.spec_from_file_location("sheet_front_base", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载 {path}，请提供后缀为 .py 的后处理脚本")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    if not hasattr(getattr(base, "FoamPairSampler", None), "_read_xy"):
        raise ValueError("需要能够绘制二维速度箭头的 station_sheet_front_flow.py 版本")
    return base


def solid_field_at_time(sampler, raw_time, field):
    """仅打开匹配保存时刻的沙相场，保留非整数时刻目录的实际名称。"""
    names = [name for value, name in sampler.times if abs(value - raw_time) <= 1e-9]
    if len(names) != 1:
        return None, "未找到唯一匹配的 OpenFOAM 保存时刻"
    vectors = sampler._read_xy(names[0], field)
    if vectors is None:
        return None, f"{names[0]}/{field} 缺失"
    return vectors, ""


def run(args):
    base = load_base(args.base_script)
    directory = args.input_dir if args.input_dir is not None else Path(base.output_dir)
    t_min = base.TIME_MIN if args.time_min is None else args.time_min
    t_max = base.TIME_MAX if args.time_max is None else args.time_max
    if t_min > t_max or not np.isfinite([t_min, t_max]).all():
        raise ValueError("时间范围需要两个有限秒数，且下限不能大于上限")
    tables, times = base.load_tables(directory, t_min, t_max)
    if not tables:
        raise ValueError(f"{directory} 在显示时间 {t_min:g} 至 {t_max:g} s 没有逐帧 CSV")
    source, params, _ = base.front_velocity_source(directory, args.foam_case or base.FRONT_FOAM_CASE, False)
    if source is None:
        raise ValueError("找不到原始 OpenFOAM 算例。请用 --foam-case 指定含 constant/polyMesh "
                         "和沙相速度场的算例目录")
    sampler = base.FoamPairSampler(source, solid_field=args.solid_field)
    summary_times = base.front_field_times(directory) if args.foam_time_offset is None else {}
    output = directory / "band_front" / "flow_fields"
    output.mkdir(parents=True, exist_ok=True)
    generated = 0
    for t, table in zip(times, tables):
        tag = np.format_float_positional(float(t), trim="-")
        path = output / f"sheet_layer_velocity_t{tag}.png"
        missing = [c for c in ("eta_m_a057", "eta_m_a008") if c not in table[1]]
        if missing:
            reason = "CSV 缺列 " + ", ".join(missing) + "，请同时导出两个界面"
        else:
            raw_time, _ = base.front_field_time(t, table, args.foam_time_offset, summary_times, params)
            solid_xy, reason = solid_field_at_time(sampler, raw_time, args.solid_field)
            if solid_xy is not None:
                try:
                    samples = sheet_ribbon(base, sampler, solid_xy, table, x_limits=args.x_limits)
                except ValueError as exc:
                    reason = str(exc)
                else:
                    if draw_sheet_layer(*samples, t, raw_time, path, uy_limit=args.uy_limit,
                                        head_x=base.front_head_x(table), arrow_count=args.arrows):
                        generated += 1
                        print(f"显示 {t:g} s，原始场 {raw_time:g} s -> {path}")
                        continue
                    reason = "所选区域没有可绘制的有效层内速度；请核对两界面、网格及 x 范围"
            else:
                reason = f"原始场 {raw_time:g} s：{reason}"
        path.unlink(missing_ok=True)
        print(f"跳过显示 {t:g} s：{reason}")
    print(f"生成 {generated}/{len(times)} 帧层内速度图")
    return generated


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-script", type=Path, default=Path(__file__).resolve().with_name("station_extract.py"),
                   help="带涡量图的原后处理脚本，默认在同目录")
    p.add_argument("--input-dir", type=Path, help="逐帧 e_comparison CSV 目录，默认沿用原脚本")
    p.add_argument("--foam-case", type=Path, help="原始重构网格和沙相速度场目录，默认沿用原脚本或 CSV 元数据")
    p.add_argument("--solid-field", default="U.a", help="沙相速度场，默认 U.a")
    p.add_argument("--foam-time-offset", type=float, help="原始场时间减去 CSV 显示时间（s）")
    p.add_argument("--time-min", type=float, help="最早 CSV 显示时间（s）")
    p.add_argument("--time-max", type=float, help="最晚 CSV 显示时间（s）")
    p.add_argument("--x-limits", nargs=2, type=float, metavar=("XMIN", "XMAX"), help="实验室系流向范围（m）")
    p.add_argument("--uy-limit", type=float, help="固定全部图的对称色标上限（m/s）")
    p.add_argument("--arrows", type=int, default=20, help="目标箭头数，默认 36")
    args = p.parse_args()
    if args.uy_limit is not None and not (np.isfinite(args.uy_limit) and args.uy_limit > 0):
        p.error("--uy-limit 应为正的有限值（m/s）")
    if args.foam_time_offset is not None and not np.isfinite(args.foam_time_offset):
        p.error("--foam-time-offset 应为有限值（s）")
    if args.x_limits is not None and not (np.isfinite(args.x_limits).all() and args.x_limits[0] < args.x_limits[1]):
        p.error("--x-limits 需要两个递增的有限坐标（m）")
    if args.arrows < 1:
        p.error("--arrows 必须大于零")
    try:
        generated = run(args)
    except (ValueError, ImportError, OSError) as exc:
        p.exit(1, f"{exc}\n")
    if not generated:
        p.exit(1)


if __name__ == "__main__":
    main()