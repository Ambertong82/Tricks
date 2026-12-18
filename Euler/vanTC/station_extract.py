#!/usr/bin/env python3
"""Band-front 追踪、流场可视化、双层分层（R_rho / R_B / R_F）、
层内浓度与相对厚度结构以及双界面固相通量收支后处理脚本。

运行示例：
  python3 band_front_stratification.py
  python3 band_front_stratification.py --input-dir /path/to/csv
  python3 band_front_stratification.py --input-dir /path/to/csv --stratification-only
  python3 band_front_stratification.py --input-dir /path/to/csv --budget-only
  python3 band_front_stratification.py --input-dir /path/to/csv --no-flow-maps

说明：
1. 保留原脚本完整的 band_front 模块：
  - 两种带厚下界定义（zero_vel 与 a057）的前缘识别、速度区间、到达时间、前缘 Shields 与热图
  - OpenFOAM 原始场采样与流场图（vorticity / velocity_vectors / alpha / alpha_paper）
2. 保留双层局地动态分层分析（输出至 band_front/stratification/）：
  - R_rho、R_B、R_F 时空热图（叠加 3 mm 前缘与临界等值线）
  - 与流场图同窗口的逐时刻双层包络 + R_rho / R_B 三联沿程剖面图
  - 固定流向断面 x 与 3 mm 前缘处的时间演化曲线及 CSV
  - R_rho - R_B 双密度分层流态相图与演化轨迹
3. 新增层内浓度/厚度结构分析（输出至 band_front/concentration_structure/，统一采用速度加权均浓）：
  - 逐时刻双联剖面：(a) 下层致密层（仅屏蔽 3 mm 前锋下游未起动区，前锋后方保持连续）与上层稀疏层速度加权均浓同图对比；(b) 相对厚度占比 h_L/(h_L+h_U) 与绝对厚度 delta_sf
  - 相对厚度占比 h_L/(h_L+h_U) 与致密层速度加权均浓（前锋后方）的 (xi, t) 时空热图
  - 全流场（3 mm 前锋后方，剔除近入口冲刷区，不切分头部/主体）整体速度加权均浓、相对厚度占比及 Plan A 低 R_B 长度演化曲线与 CSV
4. 新增双界面固相通量收支与界面剪应力分配（输出至 band_front/interface_budget/）：
  - 逐时刻双界面固相通量沿程剖面：J_bed = 0.57*e_057、-J_int = -0.08*e_008 与净垂向源项 J_net
  - J_bed、-J_int、J_net 的 (xi, t) 时空热图（叠加 3 mm 前缘轨迹）
  - 区间积分固相通量收支时序图与 CSV（冲刷/淤积/沉降/扬沙四分项 + 净供沙来源切换）
  - alpha_s = 0.08 界面水相/沙相切向剪应力与颗粒剪应力占比时空图及沿程剖面
"""
import argparse
import csv
import glob
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

# ---- 基础路径与时间范围配置 ----
output_dir = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3118"
CSV_PATTERN = "e_comparison_t*.csv"
TIME_MIN, TIME_MAX = 2.0, 40.0  # 文件名中的显示时间

# ---- band_front 配置（沿用原脚本） ----
HEATMAP_COLUMN = "shields_tangent_a008"
HEATMAP_DIST_MAX, HEATMAP_NX = 3.0, 201
BAND_COLUMN = "band_thickness_zero_vel_m"  # 主前缘定位/速度基于零速下界定义
BAND_VMIN, BAND_VMAX = 0.0, 0.03
BAND_ZERO_VEL_VMIN, BAND_ZERO_VEL_VMAX = 0.0, None
FRONT_LEVELS_MM = (2.5, 3.0, 5.0)
FRONT_DEFINITIONS = (
    ("zero_vel", BAND_COLUMN, "band_zero_vel_lower_m", "", "zero-velocity lower bound"),
    ("a057", "band_thickness_m", "eta_m_a057", "_a057", "alpha 0.57 lower bound"),
)
FRONT_EDGE_LEVEL_MM = 3.0
FRONT_SEARCH_MAX_M = 1.50
FRONT_HEAD_TOL_M = 0.015
FRONT_FOAM_CASE = None
FLOW_AHEAD_M = 0.05
VORTICITY_VMAX = 10.0
SOLID_VORTICITY_FIELD = "vorticity.gz_Ua"
WATER_VORTICITY_FIELD = "vorticity.gz_Ub"
VORTICITY_PHASE = "solid"
VELOCITY_MAX = 0.2
VELOCITY_CMAP = "RdBu_r"
FLOW_FIG_SIZE_IN = (10.0, 4.8)
ALPHA_FIELD = "alpha.a"
ALPHA_VMAX = 0.05
ALPHA_BAND_COLUMN = "mean_alpha_057_008"
ALPHA_TOP_COLUMN = "mean_alpha_008_top"
BAND_CMAP_COLORS = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
    "#184f95", "#104281", "#0d366b",
]

# ---- 双层分层（R_rho / R_B / R_F）绘图配置 ----
SHOW_DILUTE_TOP_ON_FLOW = True  # 在速度/涡量流场图上叠加 dilute_top_y_m 包络线
STRAT_R_RHO_CRIT = 0.4          # 强分层抗混合参考线（Gladstone et al., 2004; Dai, 2017）
STRAT_R_B_CRIT = 0.5            # 上下层浮力势均等参考线（>0.5-0.6 上层占优，<0.5 下层占优）
STRAT_R_B_LOW = 0.3             # Dai (2017) 下层富集参考线
STRAT_R_RHO_VMAX = 0.6          # R_rho 热图上限
STRAT_PROBE_X_M = (1.5, 2.0, 2.5)  # 固定流向断面（m），追踪自发分层随时间演化
STRAT_PROFILE_TIMES = None      # None=绘制全部时刻三联剖面；也可填列表如 (10.0, 14.0, 16.0, 24.0)

# ---- 新增：层内浓度结构与双界面固相通量收支配置 ----
INTERFACE_ALPHA_LOWER = 0.57    # 致密层下界面浓度（床面界面）
INTERFACE_ALPHA_UPPER = 0.08    # 致密层上界面浓度（跃层界面）
# 致密层均浓屏蔽模式：
#   "behind_front" -> 仅屏蔽 FRONT_EDGE_LEVEL_MM (3 mm) 前锋下游（x > x_front / xi < edge_xi），前锋后方连续保留（推荐）
#   "thickness"    -> 逐点按 DENSE_ALPHA_MIN_THICKNESS_M 截断（主体变薄区会断开）
#   "none"         -> 不屏蔽
DENSE_ALPHA_MASK_MODE = "none"
DENSE_ALPHA_MIN_THICKNESS_M = 0.003  # 仅在 DENSE_ALPHA_MASK_MODE="thickness" 时生效
CONC_PROFILE_LOG_Y = False      # False=浓度剖面子图(a)用双纵轴；True=共用对数纵轴
DILUTE_ALPHA_AXIS_EXP = -2      # 右轴稀疏层均浓科学计数指数：-2 表示 ×10^-2（1%=1，刻度 0,1,2,3）；-3 表示 ×10^-3（0.1%=1）
DENSE_THICKNESS_AXIS_EXP = -2   # 右轴致密层厚度 δ_sf 的科学计数指数：-2 表示 ×10^-2（刻度 2 = 0.02 m），单位 m
INLET_EXCLUDE_X_M = 0.30        # 全流场全局统计时剔除近入口射流冲刷区 x < 0.30 m（不切分头部/主体）
FLUX_BUDGET_BEHIND_MAX_M = 2.5  # 沿程积分窗口 xi in [0, behind_max]，与 summary 一致
FLUX_PROFILE_TIMES = None       # None=绘制全部时刻；也可指定如 (10.0, 14.0, 16.0, 20.0, 24.0)
FLUX_HEATMAP_VMAX = None        # None=按98分位自动对称定标；也可手设如 0.002 (m/s)
EXPORT_STRESS_PARTITION = True  # 是否同步输出 alpha_s=0.08 界面水/沙剪应力分配图

# ---- 字体样式 ----
PAPER_FONT_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}
FLOW_FONT_RC = {
    **PAPER_FONT_RC,
    "font.size": 12.5,
    "axes.labelsize": 12.5,
    "axes.titlesize": 12.5,
    "figure.titlesize": 12.5,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "legend.fontsize": 12.5,
}
STRAT_FONT_RC = {
    **PAPER_FONT_RC,
    "font.size": 14,
    "axes.labelsize": 20,
    "axes.titlesize": 20,
    "figure.titlesize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
}
plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "figure.titlesize": 20,
    "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
})


# ==============================================================================
# 基础读写与插值工具
# ==============================================================================

def time_from_filename(path):
    match = re.search(r"_t([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\.csv$", Path(path).name)
    if match is None:
        raise ValueError(f"文件名里没有时间: {path}")
    return float(match.group(1))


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


def load_tables(directory, time_min=TIME_MIN, time_max=TIME_MAX):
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
    tables = [table for table in tables if len(table[2])]
    return tables, np.array([time_from_filename(p) for p, _, _ in tables])


def write_records(path, records, fields):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval=np.nan)
        writer.writeheader()
        writer.writerows(records)


def col(table, name):
    _, header, data = table
    return data[:, header.index(name)] if name in header else np.full(len(data), np.nan)


def interpolate_valid(x, y, target):
    """不跨越 NaN 缺口外推；不足两个点只匹配原有位置。"""
    x, y = np.asarray(x), np.asarray(y)
    good_x = np.isfinite(x)
    order = np.argsort(x[good_x])
    xx, yy = x[good_x][order], y[good_x][order]
    if len(xx) > 1 and np.any(np.diff(xx) == 0):
        raise ValueError("插值坐标重复，请先核对 CSV 的 x/距离列")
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


def heatmap_grid(tables, dist_grid, column_name=HEATMAP_COLUMN):
    return np.array([
        interpolate_valid(col(table, "distance_behind_head_m"), col(table, column_name), dist_grid)
        for table in tables
    ])


def heatmap_grid_from_func(tables, dist_grid, value_fn):
    """基于自定义列组合函数 value_fn(table) -> 1D array 构建 (nt, nxi) 网格。"""
    return np.array([
        interpolate_valid(col(table, "distance_behind_head_m"), value_fn(table), dist_grid)
        for table in tables
    ])


def centres_to_edges(values, default_width=2.0):
    if len(values) == 1:
        return np.array([values[0] - default_width / 2, values[0] + default_width / 2])
    mid = (values[1:] + values[:-1]) / 2
    return np.r_[values[0] - (mid[0] - values[0]), mid, values[-1] + (values[-1] - mid[-1])]


def save_plot(fig, filename, directory=None, dpi=300):
    path = Path(directory or output_dir) / filename
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"图: {path}")


def surface_label(name):
    match = re.search(r"_a(\d{3})$", name)
    return f" at alpha_s={int(match.group(1)) / 100:g}" if match else ""


def integrate_signed_profile(x, values, valid_mask):
    """对有效段上的 values 正/负部分分别按梯形积分，不跨越 NaN 或零点。"""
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


def draw_heatmap_grid(
    grid, distance, times, filename, cmap, label, title,
    vmin=None, vmax=None, symmetric=False,
    front_rows=None, directory=None, contour_levels=None,
    robust_percentile=None,
):
    """通用论文字体时空热图绘制器。"""
    with plt.rc_context(FLOW_FONT_RC):
        if not np.isfinite(grid).any():
            print(f"跳过 {filename}: 没有有效数据")
            return
        if symmetric:
            if vmax is None:
                finite_abs = np.abs(grid[np.isfinite(grid)])
                if robust_percentile is not None and finite_abs.size:
                    vmax = float(np.percentile(finite_abs, robust_percentile))
                else:
                    vmax = float(np.nanmax(finite_abs))
            vmax = vmax if (vmax is not None and vmax > 0) else 1.0
            vmin = -vmax
        fig, ax = plt.subplots(figsize=(10, 5.5))
        time_edges = centres_to_edges(np.asarray(times), default_width=2.0)
        distance_edges = centres_to_edges(distance)
        mesh = ax.pcolormesh(
            distance_edges, time_edges, np.ma.masked_invalid(grid),
            cmap=cmap, shading="flat", vmin=vmin, vmax=vmax,
        )
        ax.set_facecolor("#f0efec")
        fig.colorbar(mesh, ax=ax, pad=0.02).set_label(label)
        if contour_levels is not None and len(times) >= 2:
            finite_vals = grid[np.isfinite(grid)]
            gmin, gmax = float(np.min(finite_vals)), float(np.max(finite_vals))
            valid_levels = [lvl for lvl in contour_levels if gmin < lvl < gmax]
            if valid_levels:
                cs = ax.contour(
                    distance, times, np.ma.masked_invalid(grid),
                    levels=valid_levels, colors="#111111", linestyles="--", linewidths=1.5,
                )
                ax.clabel(cs, fmt="%g", fontsize=12, inline=True)
        ax.set(xlabel=r"$\xi$ (m)", ylabel=r"$t$ (s)", title=title, xlim=(0, HEATMAP_DIST_MAX))
        if front_rows is not None:
            draw_front_tracks(ax, times, front_rows)
        save_plot(fig, filename, directory)


def draw_heatmap(
    tables, times, column_name, filename, cmap, label, title,
    vmin=None, vmax=None, scale=1.0, symmetric=False,
    front_rows=None, directory=None, contour_levels=None,
):
    """按 CSV 单列绘制统一论文字体热图。"""
    distance = np.linspace(0, HEATMAP_DIST_MAX, HEATMAP_NX)
    grid = scale * heatmap_grid(tables, distance, column_name)
    draw_heatmap_grid(
        grid, distance, times, filename, cmap, label, title,
        vmin=vmin, vmax=vmax, symmetric=symmetric,
        front_rows=front_rows, directory=directory, contour_levels=contour_levels,
    )


# ==============================================================================
# band_front 与原始流场图模块（保留原逻辑）
# ==============================================================================

def front_profile(table, column=BAND_COLUMN):
    """保留原始空间采样点和 NaN，仅在搜索窗边界补插值点。"""
    distance = col(table, "distance_behind_head_m")
    delta = col(table, column)
    inside = (distance > 0) & (distance < FRONT_SEARCH_MAX_M)
    order = np.argsort(distance[inside])
    xi = np.r_[0.0, distance[inside][order], FRONT_SEARCH_MAX_M]
    delta = np.where(delta >= 0, delta, np.nan)
    endpoints = interpolate_valid(distance, delta, xi[[0, -1]])
    values = np.r_[endpoints[0], delta[inside][order], endpoints[1]]
    return xi, values


def find_band_front(xi, delta, level_mm):
    """从头部向后找第一个超阈区，返回其靠头一侧边缘，不跨空间缺测插值。"""
    level = level_mm / 1000.0
    finite = np.isfinite(delta)
    above = finite & (delta >= level)
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    row = dict(
        level_mm=level_mm, status="below_threshold", edge_xi_m=np.nan,
        edge_upper_bound_m=np.nan, n_patches=len(starts), missing_ahead=False,
        within_head_tol=np.nan,
    )
    if not len(starts):
        if not finite.all():
            row["status"] = "partial_coverage" if finite.any() else "no_data"
        tol_end = np.searchsorted(xi, FRONT_HEAD_TOL_M)
        if finite[: tol_end + 1].all():
            row["within_head_tol"] = 0
        return row
    j = starts[0]
    gap = not finite[:j].all()
    row["missing_ahead"] = gap
    if j == 0:
        edge = 0.0
        row["status"] = "at_head"
    elif not finite[j - 1]:
        row.update(status="upper_bound", edge_upper_bound_m=xi[j])
        if xi[j] <= FRONT_HEAD_TOL_M:
            row["within_head_tol"] = 1
        return row
    else:
        edge = xi[j - 1] + (level - delta[j - 1]) * (xi[j] - xi[j - 1]) / (delta[j] - delta[j - 1])
        row["status"] = "crossing"
    row["edge_xi_m"] = edge
    if edge <= FRONT_HEAD_TOL_M:
        row["within_head_tol"] = 1
    elif not gap:
        row["within_head_tol"] = 0
    return row


def draw_front_tracks(ax, times, rows):
    for i, level in enumerate(FRONT_LEVELS_MM):
        style = "-" if level == 3.0 else (":", "--")[i % 2]
        colour = "#E70936" if level == 3.0 else ("#ac7600" if level < 3 else "#193283")
        selected = [r for r in rows if r["level_mm"] == level]
        edge = [r["edge_xi_m"] for r in selected]
        bounds = [r["edge_upper_bound_m"] for r in selected]
        ax.plot(
            edge, times, linestyle=style, marker=".", color=colour,
            lw=2.0 if level == 3.0 else 1.3, label=f"{level:g} mm",
        )
        ax.scatter(bounds, times, marker="<", s=20, facecolors="none", edgecolors=colour)
    if any(np.isfinite(r["edge_upper_bound_m"]) for r in rows):
        ax.scatter([], [], marker="<", facecolors="none", edgecolors="black", label=r"$\xi$ upper bound")
    ax.legend(loc="lower right", fontsize=12, framealpha=0.9)


def cell_bracket(axis, value):
    if not np.isfinite(value):
        return ()
    j = int(np.searchsorted(axis, value))
    tol = 1e-11
    for k in (j, j - 1):
        if 0 <= k < len(axis) and abs(axis[k] - value) <= tol:
            return ((k, 1.0),)
    if j == 0 or j == len(axis):
        return ()
    weight = (value - axis[j - 1]) / (axis[j] - axis[j - 1])
    return ((j - 1, 1.0 - weight), (j, weight))


def read_saved_vorticity(sampler, time_name, field):
    import shutil
    import tempfile

    location = sampler.path / time_name / field
    if not location.is_file():
        location = Path(str(location) + ".gz")
        if not location.is_file():
            return None
    with location.open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    if compressed == location.name.endswith(".gz"):
        data = sampler.readvector(str(sampler.path), time_name, location.name)
    else:
        with tempfile.TemporaryDirectory(prefix="foam_omega_") as tmp:
            folder = Path(tmp) / time_name
            folder.mkdir()
            alias = folder / ("omega.gz" if compressed else "omega")
            try:
                alias.symlink_to(location.resolve())
            except OSError:
                shutil.copyfile(location, alias)
            data = sampler.readvector(tmp, time_name, alias.name)
    data = np.asarray(data, dtype=float)
    if data.size == 3:
        return np.full(sampler.n_cells, data.ravel()[2])
    if data.shape == (3, sampler.n_cells):
        return data[2]
    if data.shape == (sampler.n_cells, 3):
        return data[:, 2]
    raise ValueError(f"{location}: 涡量场 shape={data.shape} 与 {sampler.n_cells} 个 cell 不符")


class FoamPairSampler:
    """Velocity components on a static, one-z-layer, column-aligned x-y mesh."""

    def __init__(self, path, solid_field="U.a", water_field="U.b"):
        try:
            from fluidfoam import readmesh, readvector
        except ImportError as exc:
            raise ImportError("直接读取两相速度场需要安装 fluidfoam") from exc
        self.path = Path(path)
        if not (self.path / "constant" / "polyMesh").is_dir():
            raise ValueError(f"未找到重构网格 constant/polyMesh: {self.path}")
        self.readvector = readvector
        self.fields = (solid_field, water_field)
        self.times = []
        for entry in self.path.iterdir():
            if entry.is_dir():
                try:
                    value = float(entry.name)
                except ValueError:
                    continue
                if np.isfinite(value):
                    self.times.append((value, entry.name))
        if not self.times:
            raise ValueError(f"找不到重构算例的数值时间目录: {self.path}")
        for _, name in self.times:
            mesh_dir = self.path / name / "polyMesh"
            if mesh_dir.is_dir() and any(
                (p.stem if p.suffix == ".gz" else p.name) in ("points", "faces", "owner", "neighbour")
                for p in mesh_dir.iterdir()
            ):
                raise ValueError(f"{mesh_dir} 包含几何或拓扑更新；速度插值需要静止网格")
        x, y, z = (np.asarray(v, dtype=float).ravel() for v in readmesh(str(self.path)))
        if not len(x) or not (len(x) == len(y) == len(z)) or not all(np.isfinite(v).all() for v in (x, y, z)):
            raise ValueError("OpenFOAM 网格中心坐标无效")
        if np.ptp(z) > 1e-9:
            raise ValueError("当前速度插值需要 z 方向单层的二维 x-y 网格")
        order = np.argsort(x, kind="stable")
        breaks = np.flatnonzero(np.diff(x[order]) > 1e-9) + 1
        self.columns = []
        centres = []
        for ids in np.split(order, breaks):
            ids = ids[np.argsort(y[ids])]
            if len(ids) > 1 and np.any(np.diff(y[ids]) <= 1e-11):
                raise ValueError("同一网格列存在重合的 cell 中心")
            self.columns.append((y[ids], ids))
            centres.append(float(np.mean(x[ids])))
        if len(centres) < 2 or max(len(ids) for _, ids in self.columns) < 2:
            raise ValueError("未识别到二维 x-y 列网格，请检查网格方向")
        self.x = np.array(centres)
        self.n_cells = len(x)

    def _read_xy(self, time_name, field):
        location = self.path / time_name / field
        if not (location.is_file() or Path(str(location) + ".gz").is_file()):
            return None
        data = np.asarray(self.readvector(str(self.path), time_name, field), dtype=float)
        if data.size == 3:
            return np.broadcast_to(data.reshape(3, 1)[:2], (2, self.n_cells))
        if data.shape == (3, self.n_cells):
            return data[:2]
        if data.shape == (self.n_cells, 3):
            return data[:, :2].T
        raise ValueError(f"{location}: 向量场 shape={data.shape} 与 {self.n_cells} 个 cell 不符")

    def time_directory(self, time_s):
        names = [name for value, name in self.times if abs(value - time_s) <= 1e-9]
        if len(names) != 1:
            return None, "foam_time_missing" if not names else "foam_time_ambiguous"
        return names[0], "ok"

    def read_frame(self, time_s):
        name, status = self.time_directory(time_s)
        if name is None:
            return (None, None), status
        return tuple(self._read_xy(name, field) for field in self.fields), status

    def read_scalar(self, time_s, field=ALPHA_FIELD):
        from fluidfoam import readscalar
        name, _ = self.time_directory(time_s)
        if name is None:
            return None
        location = self.path / name / field
        if not (location.is_file() or Path(str(location) + ".gz").is_file()):
            return None
        data = np.asarray(readscalar(str(self.path), name, field), dtype=float).ravel()
        if data.size == 1:
            return np.full(self.n_cells, data[0])
        if data.size != self.n_cells:
            raise ValueError(f"{location}: 标量场大小 {data.size} 与 {self.n_cells} 个 cell 不符")
        return data

    def read(self, time_s):
        return self.point_sampler(*self.read_frame(time_s))

    def point_sampler(self, vectors, status):
        if status != "ok":
            return lambda x, y: (np.nan, np.nan, status)
        fields = [None if vector is None else vector[0] for vector in vectors]

        def sample(x, y):
            xb = cell_bracket(self.x, x)
            if not xb:
                return np.nan, np.nan, "outside_x_centres"
            ids, weights = [], []
            for j, x_weight in xb:
                column_y, cell_ids = self.columns[j]
                yb = cell_bracket(column_y, y)
                if not yb:
                    return np.nan, np.nan, "outside_y_centres"
                for k, y_weight in yb:
                    ids.append(cell_ids[k])
                    weights.append(x_weight * y_weight)
            values, reasons = [], []
            for phase, field in zip(("solid", "water"), fields):
                if field is None:
                    values.append(np.nan)
                    reasons.append(phase + "_field_missing")
                elif not np.isfinite(field[ids]).all():
                    values.append(np.nan)
                    reasons.append(phase + "_cell_nonfinite")
                else:
                    values.append(float(np.dot(weights, field[ids])))
            return values[0], values[1], "+".join(reasons) or "ok"

        return sample


def front_head_x(table):
    head = col(table, "head_x_m")
    if not np.isfinite(head).any():
        head = col(table, "x_m") + col(table, "distance_behind_head_m")
    finite = head[np.isfinite(head)]
    return float(np.median(finite)) if finite.size else np.nan


def front_sample_location(table, row, head_x, lower_column="eta_m_a057"):
    row.update(
        head_x_m=head_x, front_x_m=np.nan, eta_057_m=np.nan, eta_008_m=np.nan,
        band_lower_m=np.nan, sample_y_m=np.nan, interface_spacing_m=np.nan,
        layer_mean_solid_x_csv_m_s=np.nan, foam_time_s=np.nan,
        u_s_x_m_s=np.nan, u_f_x_m_s=np.nan, slip_f_minus_s_m_s=np.nan,
        sample_status="edge_unresolved",
    )
    if row["status"] not in ("crossing", "at_head"):
        return
    distance = col(table, "distance_behind_head_m")
    edge = row["edge_xi_m"]

    def at_edge(column):
        return float(interpolate_valid(distance, col(table, column), np.array([edge]))[0])

    lower, upper = at_edge(lower_column), at_edge("eta_m_a008")
    row["front_x_m"] = head_x - edge
    row["eta_057_m"] = at_edge("eta_m_a057")
    row["eta_008_m"] = upper
    row["band_lower_m"] = lower
    row["interface_spacing_m"] = upper - lower
    row["layer_mean_solid_x_csv_m_s"] = at_edge("mean_Uax_m_s")
    if not np.isfinite(row["front_x_m"]):
        row["sample_status"] = "head_x_missing"
    elif not (np.isfinite(lower) and np.isfinite(upper) and upper > lower):
        row["sample_status"] = "interfaces_unresolved"
    else:
        row["sample_y_m"] = (lower + upper) / 2
        row["sample_status"] = "csv_only"


def write_front_intervals(rows, times, directory, max_dt=None, suffix=""):
    steps = np.diff(times)
    if (steps <= 0).any():
        raise ValueError("前缘速度要求每个 CSV 显示时间唯一且严格递增")
    if max_dt is None and len(steps) > 1:
        max_dt = 1.5 * np.median(steps)
    intervals = []
    for level in FRONT_LEVELS_MM:
        track = [r for r in rows if r["level_mm"] == level]
        for a, b in zip(track, track[1:]):
            t0, t1 = a["time_s"], b["time_s"]
            dt = t1 - t0
            head_speed = (b["head_x_m"] - a["head_x_m"]) / dt
            item = dict(
                level_mm=level, time_start_s=t0, time_end_s=t1, time_mid_s=(t0 + t1) / 2,
                dt_s=dt, start_status=a["status"], end_status=b["status"],
                multiple_patches=max(a["n_patches"], b["n_patches"]) > 1,
                head_speed_m_s=head_speed, front_speed_m_s=np.nan,
                closing_speed_m_s=np.nan, status="ok",
            )
            if max_dt is not None and dt > max_dt:
                item["status"] = "time_gap"
            elif a["missing_ahead"] or b["missing_ahead"]:
                item["status"] = "incomplete_headward_coverage"
            elif "at_head" in (a["status"], b["status"]):
                item["status"] = "head_boundary"
            elif a["status"] != "crossing" or b["status"] != "crossing":
                item["status"] = "edge_unresolved"
            else:
                item["closing_speed_m_s"] = (a["edge_xi_m"] - b["edge_xi_m"]) / dt
                item["front_speed_m_s"] = (b["front_x_m"] - a["front_x_m"]) / dt
                if not np.isfinite(head_speed):
                    item["status"] = "head_x_missing"
            intervals.append(item)
    fields = [
        "level_mm", "time_start_s", "time_end_s", "time_mid_s", "dt_s",
        "start_status", "end_status", "multiple_patches", "head_speed_m_s",
        "front_speed_m_s", "closing_speed_m_s", "status",
    ]
    write_records(directory / f"front_velocity_intervals{suffix}.csv", intervals, fields)
    return intervals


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


def plot_front_speeds(rows, intervals, directory, suffix="", label=""):
    level = 3.0 if 3.0 in FRONT_LEVELS_MM else FRONT_LEVELS_MM[0]
    track = sorted((r for r in rows if r["level_mm"] == level), key=lambda r: r["time_s"])
    t = np.array([r["time_s"] for r in track], dtype=float)
    head = np.array([r["head_x_m"] for r in track], dtype=float)
    front = np.array([r["front_x_m"] for r in track], dtype=float)
    head_speed = centred_speed(t, head)
    front_speed = centred_speed(t, front)
    with plt.rc_context(FLOW_FONT_RC):
        fig, ax = plt.subplots(figsize=(9, 5))
        if np.isfinite(head_speed).any():
            ax.plot(t, head_speed, "o-", lw=1.6, ms=4, color="#423f3f", label="Current head")
        if np.isfinite(front_speed).any():
            ax.plot(t, front_speed, "o-", lw=1.6, ms=4, label=r"$\delta = 3$ mm", color="#E78E09")
        if ax.lines:
            title = f"Current head and {level:g} mm front speeds"
            ax.set(xlabel="t (s)", ylabel="Velocity (m/s)", title=title)
            ax.legend(frameon=False)
            ax.grid(alpha=0.2)
            save_plot(fig, f"front_velocity{suffix}.png", directory)
        else:
            plt.close(fig)
            (directory / f"front_velocity{suffix}.png").unlink(missing_ok=True)


def plot_front_edge(rows, directory, level_mm=None, suffix="", label=""):
    level = FRONT_EDGE_LEVEL_MM if level_mm is None else level_mm
    track = [r for r in rows if r["level_mm"] == level]
    if not track:
        print(f"前缘 edge: 没有 {level:g} mm 的数据，跳过")
        return
    t = np.array([r["time_s"] for r in track], dtype=float)
    edge = np.array([r["edge_xi_m"] for r in track], dtype=float)
    bound = np.array([r["edge_upper_bound_m"] for r in track], dtype=float)
    with plt.rc_context(STRAT_FONT_RC):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(t, edge, "o-", lw=1.6, ms=5, color="#E70936", label=rf"Front edge ($\delta = {level:g}$ mm)")
        unresolved = np.isfinite(bound)
        if unresolved.any():
            ax.scatter(
                t[unresolved], bound[unresolved], marker="<", s=55,
                facecolors="none", edgecolors="#E70936", label="Upper bound (edge unresolved)",
            )
        ax.axhline(FRONT_HEAD_TOL_M, color="#555555", lw=1.0, ls="-.", label="Head-arrival tolerance")
        title = f"Headward edge of the {level:g} mm thickness contour"
        title += f" ({label})" if label else ""
        ax.set(xlabel="Time (s)", ylabel=r"$\xi$ (m)", title=title, ylim=(0, 1.0))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        save_plot(fig, f"front_edge_{level:g}mm{suffix}.png", directory)


def plot_front_shields(tables, times, rows, directory, level_mm=None, suffix="", label=""):
    level = FRONT_EDGE_LEVEL_MM if level_mm is None else level_mm
    track = {r["time_s"]: r for r in rows if r["level_mm"] == level}
    records = []
    for t, table in zip(times, tables):
        row = track.get(t)
        if row is None:
            continue
        edge = row["edge_xi_m"]
        shields = np.nan
        if row["status"] in ("crossing", "at_head") and np.isfinite(edge):
            distance = col(table, "distance_behind_head_m")
            shields = float(interpolate_valid(distance, col(table, HEATMAP_COLUMN), np.array([edge]))[0])
        records.append(dict(
            time_s=float(t), level_mm=level, edge_xi_m=edge,
            status=row["status"], shields_at_front=shields,
        ))
    write_records(
        directory / f"front_shields_{level:g}mm{suffix}.csv", records,
        ["time_s", "level_mm", "edge_xi_m", "status", "shields_at_front"],
    )
    if not records:
        return
    t = np.array([r["time_s"] for r in records], dtype=float)
    theta = np.array([r["shields_at_front"] for r in records], dtype=float)
    if not np.isfinite(theta).any():
        return
    with plt.rc_context(STRAT_FONT_RC):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(t, theta, "o-", lw=1.6, ms=5, color="#1c5cab", label=rf"at the {level:g} mm front")
        title = rf"Shields number at the {level:g} mm thickness front" + surface_label(HEATMAP_COLUMN)
        title += f" ({label})" if label else ""
        ax.set(xlabel="Time (s)", ylabel=r"Shields number $\Theta$", title=title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        save_plot(fig, f"front_shields_{level:g}mm{suffix}.png", directory)


def front_velocity_source(case_directory, foam_case, csv_only):
    if csv_only:
        return None, {}, "csv_only"
    directory = Path(case_directory).resolve()
    metadata = directory / "two_surfaces_parameters.json"
    params = json.loads(metadata.read_text(encoding="utf-8-sig")) if metadata.is_file() else {}
    if foam_case is not None:
        return Path(foam_case).expanduser(), params, "explicit"
    recorded = params.get("case")
    if isinstance(recorded, str) and recorded.strip():
        path = directory / Path(recorded).expanduser()
        if (path / "constant" / "polyMesh").is_dir():
            return path, params, "metadata"
        print(f"元数据中的算例路径在此机器上不可用: {path}")
    for path in (directory, *directory.parents):
        if (path / "constant" / "polyMesh").is_dir():
            return path, params, "case_ancestor"
    return None, params, "foam_case_unavailable"


def front_field_times(case_directory):
    path = Path(case_directory) / "two_surfaces_summary.csv"
    result = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    display, raw = float(row["time_display_s"]), float(row["time_field_s"])
                except (KeyError, TypeError, ValueError):
                    continue
                if np.isfinite(display) and np.isfinite(raw):
                    if display in result and result[display] != raw:
                        raise ValueError(f"{path}: 同一显示时间 {display} 对应多个场时间")
                    result[display] = raw
    return result


def front_field_time(t, table, override, summary_times, params):
    if override is not None:
        return t + override, "explicit_offset"
    raw = col(table, "time_field_s")
    raw = raw[np.isfinite(raw)]
    if raw.size:
        if not np.allclose(raw, raw[0], rtol=0, atol=1e-9):
            raise ValueError(f"{table[0]}: 同一 CSV 有多个原始场时间")
        return float(raw[0]), "frame_csv"
    if t in summary_times:
        return summary_times[t], "summary_csv"
    if "time_offset_s" in params:
        return t + float(params["time_offset_s"]), "metadata_offset"
    return t, "display_time"


def flow_window(axis, lower, upper, name):
    start = 0 if lower is None else int(np.searchsorted(axis, lower, side="left"))
    stop = len(axis) if upper is None else int(np.searchsorted(axis, upper, side="right"))
    if stop - start < 2:
        raise ValueError(f"{name} 绘图范围内不足两个网格中心，请放宽范围")
    left, right = max(0, start - 1), min(len(axis), stop + 1)
    return slice(left, right), slice(start - left, stop - left)


def flow_grid(sampler, field, x_left, x_right, y_limits=None):
    components = np.atleast_2d(field)
    if components.shape[1] != sampler.n_cells:
        raise ValueError("单元场与绘图网格大小不一致")
    x_slice, x_show = flow_window(sampler.x, x_left, x_right, "x")
    x = sampler.x[x_slice]
    columns = sampler.columns[x_slice]
    middle = (len(columns) - 1) / 2
    ref = max(range(len(columns)), key=lambda j: (len(columns[j][0]), -abs(j - middle)))
    y_ref = columns[ref][0]
    lowest = min(columns, key=lambda column: column[0][0])[0]
    highest = max(columns, key=lambda column: column[0][-1])[0]
    y = np.r_[lowest[lowest < y_ref[0] - 1e-11], y_ref, highest[highest > y_ref[-1] + 1e-11]]
    ymin, ymax = (None, None) if y_limits is None else y_limits
    y_slice, y_show = flow_window(y, ymin, ymax, "y")
    y = y[y_slice]
    mapped = np.empty((len(components), len(y), len(x)), dtype=float)
    for j, (native_y, ids) in enumerate(columns):
        same_grid = len(native_y) == len(y_ref) and np.array_equal(native_y, y_ref)
        if same_grid and y[0] >= native_y[0] and y[-1] <= native_y[-1]:
            start = int(np.searchsorted(native_y, y[0]))
            mapped[:, :, j] = components[:, ids[start : start + len(y)]]
        else:
            for i, component in enumerate(components):
                values = np.where(np.isfinite(component[ids]), component[ids], np.nan)
                mapped[i, :, j] = np.interp(y, native_y, values, left=np.nan, right=np.nan)
    mapped = mapped[:, y_show, x_show]
    mapped[~np.isfinite(mapped)] = np.nan
    if not np.any(np.all(np.isfinite(mapped), axis=0)):
        raise ValueError("绘图窗口内没有有效场值，请核对场和坐标范围")
    return x[x_show], y[y_show], mapped


def plot_alpha_paper(grids, table, t, directory, xlim, ylim):
    from matplotlib import patheffects
    from matplotlib.ticker import FuncFormatter

    x, y, components = grids["solid"]
    xs = col(table, "x_m")
    idx = np.flatnonzero(np.isfinite(xs) & (xs >= xlim[0]) & (xs <= xlim[1]))
    idx = idx[np.argsort(xs[idx], kind="stable")]
    xs = xs[idx]
    band = col(table, ALPHA_BAND_COLUMN)[idx]
    top = col(table, ALPHA_TOP_COLUMN)[idx]
    if not (np.isfinite(band).any() and np.isfinite(top).any()):
        print(f"跳过组合图 t={t:g}: 窗口内缺少分层平均值")
        return

    style = {
        **PAPER_FONT_RC,
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 14,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig = plt.figure(figsize=(FLOW_FIG_SIZE_IN[0], 7.4), constrained_layout=True)
        gs = fig.add_gridspec(5, 1, height_ratios=(2.15, 1.15, 1.15, 0.22, 0.16))
        field = fig.add_subplot(gs[0, 0])
        middle = fig.add_subplot(gs[1, 0], sharex=field)
        lower = fig.add_subplot(gs[2, 0], sharex=field)
        legend_ax = fig.add_subplot(gs[3, 0])
        cax = fig.add_subplot(gs[4, 0])
        try:
            mesh = field.pcolormesh(
                centres_to_edges(x), centres_to_edges(y),
                np.ma.masked_invalid(components[0]), cmap="viridis",
                vmin=0.0, vmax=ALPHA_VMAX, shading="flat", rasterized=True,
            )
            ratio = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
            field.set_aspect("auto" if ratio < 0.12 else "equal", adjustable="box")

            curves = [
                ("eta_m_a008", r"$\alpha_s=0.08$", "--", "#ED89F8"),
                ("eta_m_a057", r"$\alpha_s=0.57$", "-", "#643b11"),
            ]
            for col_name, lbl, ls, color in curves:
                vals = col(table, col_name)[idx]
                if np.isfinite(vals).any():
                    line, = field.plot(xs, vals, ls, color=color, lw=1.8, label=lbl)
                    line.set_path_effects([patheffects.withStroke(linewidth=2.4, foreground="white")])

            field.set(xlim=xlim, ylim=ylim, ylabel=r"$y$ (m)")
            field.set_title(f"(a)  Solid volume fraction,  $t={t:g}$ s", loc="left", pad=6)

            middle.plot(xs, band, color="#993e34", lw=1.4)
            middle.set_title(r"(b)  Sheet-flow layer ($0.08 \leq \alpha_s \leq 0.57$)", loc="left", pad=5)
            middle.set(ylabel=r"$\overline{\alpha}_s$", ylim=(0.0, max(0.6, np.nanmax(band) * 1.05)))

            lower.plot(xs, top, color="#205786", lw=1.4)
            lower.set_title("(c)  Upper interface to domain top", loc="left", pad=5)
            lower.set(ylabel=r"$\overline{\alpha}_s$", xlabel=r"Streamwise position $x$ (m)")
            lower.set_ylim(bottom=0.0)
            lower.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 1e3:g}"))
            lower.text(-0.008, 1.02, r"$\times 10^{-3}$", transform=lower.transAxes,
                       ha="right", va="bottom", fontsize=12)

            for ax in (middle, lower):
                ax.grid(axis="y", alpha=0.18)
            for ax in (field, middle):
                ax.tick_params(labelbottom=False)

            handles, labels = field.get_legend_handles_labels()
            legend_ax.axis("off")
            legend_ax.legend(handles, labels, loc="center", ncol=max(1, len(handles)),
                             frameon=False, handlelength=2.4, columnspacing=2.0)

            cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="neither")
            cb.set_ticks(np.linspace(0.0, ALPHA_VMAX, 6))
            cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
            cb.set_label(r"$\alpha_s$")

            for ext in ("pdf", "png"):
                fig.savefig(directory / f"alpha_paper_t{t:g}.{ext}", dpi=400)
        finally:
            plt.close(fig)


def plot_flow_map(kind, grids, table, t, directory, x_limits, y_limits=None):
    with plt.rc_context(FLOW_FONT_RC):
        _plot_flow_map(kind, grids, table, t, directory, x_limits, y_limits)


def _plot_flow_map(kind, grids, table, t, directory, x_limits, y_limits=None):
    from matplotlib import patheffects

    phases = [p for p in ("water", "solid") if p in grids]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tag = np.format_float_positional(float(t), trim="-")
    x, y = grids[phases[0]][:2]
    xlim = tuple(x_limits) if x_limits is not None else tuple(centres_to_edges(x)[[0, -1]])
    ylim = tuple(y_limits) if y_limits is not None else tuple(centres_to_edges(y)[[0, -1]])
    ratio = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    thin = ratio < 0.12 and kind != "vorticity"
    x_csv = col(table, "x_m")
    order = np.argsort(x_csv, kind="stable")
    x_csv = x_csv[order]
    interfaces = []
    curve_specs = [
        ("eta_m_a008", r"$\alpha_s=0.08$", "--", "#ED89F8", 1.8),
        ("eta_m_a057", r"$\alpha_s=0.57$", "-", "#643b11", 1.8),
    ]
    if SHOW_DILUTE_TOP_ON_FLOW and kind != "alpha" and "dilute_top_y_m" in table[1]:
        curve_specs.append(("dilute_top_y_m", r"$\alpha_s=10^{-5}$", "-.", "#005A32", 1.8))
    for col_name, lbl, style, color, lw in curve_specs:
        eta = col(table, col_name)[order]
        if np.any(np.isfinite(eta) & (x_csv >= xlim[0]) & (x_csv <= xlim[1])):
            interfaces.append((eta, lbl, style, color, lw))

    def arrow_indices(coords, count):
        targets = np.linspace(coords[0], coords[-1], min(len(coords), count))
        right = np.clip(np.searchsorted(coords, targets), 1, len(coords) - 1)
        nearest = np.where(targets - coords[right - 1] < coords[right] - targets, right - 1, right)
        return np.unique(nearest)

    if kind == "vorticity":
        fields = {phase: grids[phase][2][0] for phase in phases}
        cmap, label = "RdBu_r", r"$\omega_z$ (s$^{-1}$)"
        minimum, limit = -VORTICITY_VMAX, VORTICITY_VMAX
    elif kind == "alpha":
        fields = {phase: grids[phase][2][0] for phase in phases}
        cmap, label = "viridis", r"$\alpha_s$"
        minimum, limit = 0.0, ALPHA_VMAX
    else:
        fields = {phase: grids[phase][2][0] for phase in phases}
        cmap, label = VELOCITY_CMAP, r"$u_x$ (m/s)"
        minimum, limit = -VELOCITY_MAX, VELOCITY_MAX
    peak = max(float(np.nanmax(np.abs(a))) for a in fields.values())
    arrow_peak = (
        max(float(np.nanmax(np.hypot(*grids[phase][2]))) for phase in phases)
        if kind == "velocity_vectors"
        else 0.0
    )
    horizontal_bar = kind in ("velocity_vectors", "alpha")
    fig = plt.figure(figsize=FLOW_FIG_SIZE_IN, constrained_layout=True)
    if horizontal_bar:
        layout = fig.add_gridspec(len(phases) + 2, 1, height_ratios=[1] * len(phases) + [0.12, 0.07])
    else:
        layout = fig.add_gridspec(len(phases) + 1, 2, width_ratios=[1, 0.035], height_ratios=[1] * len(phases) + [0.10])
    heading = {"vorticity": "Vorticity", "velocity_vectors": "Velocity", "alpha": "Alpha"}[kind]
    note = ""
    if thin:
        note = "   (expanded y axis, arrows at physical angles)" if kind == "velocity_vectors" else "   (expanded y axis)"
    fig.suptitle(f"{heading}   |   t = {t:g} s{note}")
    axes = []
    for i, phase in enumerate(phases):
        ax = fig.add_subplot(layout[i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        x, y, components = grids[phase]
        values = fields[phase]
        mesh = ax.pcolormesh(
            centres_to_edges(x), centres_to_edges(y),
            np.ma.masked_invalid(values), shading="flat",
            cmap=cmap, vmin=minimum, vmax=limit, rasterized=True,
        )
        ax.set_facecolor("#efeeec")
        ax.set(xlim=xlim, ylim=ylim, ylabel="y (m)")
        ax.set_aspect("auto" if thin else "equal", adjustable="box")
        if kind == "velocity_vectors" and np.isfinite(arrow_peak) and arrow_peak > 0:
            u, v = components
            ix, iy = arrow_indices(x, 29), arrow_indices(y, 12)
            us, vs = u[np.ix_(iy, ix)], v[np.ix_(iy, ix)]
            mask = ~np.isfinite(us) | ~np.isfinite(vs) | ((us == 0) & (vs == 0))
            if not mask.all():
                quiver = ax.quiver(
                    x[ix], y[iy], np.ma.array(us, mask=mask), np.ma.array(vs, mask=mask),
                    angles="uv", scale_units="width", scale=30 * arrow_peak, width=0.0025,
                    pivot="mid", minlength=0, color="white", edgecolors="#26323b", linewidths=0.35,
                )
                reference = float(f"{arrow_peak:.2g}")
                ax.quiverkey(quiver, 0.78, 1.045, reference, f"{reference:g} m/s",
                             coordinates="axes", labelpos="E", fontproperties={"size": 14})
        for eta, legend, style, color, lw in interfaces:
            line, = ax.plot(x_csv, eta, style, color=color, lw=lw, label=legend)
            line.set_path_effects([patheffects.withStroke(linewidth=lw + 1.1, foreground="white")])
        if i + 1 == len(phases):
            ax.set_xlabel("Streamwise position x (m)")
        else:
            ax.tick_params(labelbottom=False)
    if np.isfinite(peak):
        if horizontal_bar:
            cax = fig.add_subplot(layout[-1, 0])
            cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
        else:
            cax = fig.add_subplot(layout[: len(phases), 1])
            cb = fig.colorbar(mesh, cax=cax)
        cb.set_label(label, fontsize=20)
        cb.ax.tick_params(labelsize=18)
        if peak == 0 and kind == "velocity_vectors":
            cb.set_ticks([0])
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        legend_ax = fig.add_subplot(layout[-2, :] if horizontal_bar else layout[-1, :])
        legend_ax.axis("off")
        legend_ax.legend(handles, labels, loc="center", ncol=4, fontsize=16, frameon=False)
    path = directory / f"{kind}_t{tag}.png"
    try:
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)
    print(f"图: {path}")
    if kind == "alpha":
        plot_alpha_paper(grids, table, t, directory, xlim, ylim)


def export_flow_frame(
    sampler, vectors, status, table, t, raw_time, head_x, main_front,
    directory, y_limits, vorticities, vorticity_names,
    vorticity_phase="solid", alpha_field=None,
):
    window = FRONT_SEARCH_MAX_M + FLOW_AHEAD_M
    xmin, xmax = float(sampler.x[0]), float(sampler.x[-1])
    if np.isfinite(head_x) and xmax - xmin >= window:
        left = min(max(head_x - FRONT_SEARCH_MAX_M, xmin), xmax - window)
        x_limits = (left, left + window)
    else:
        x_limits = (xmin, xmax)
    head_right = min(head_x + FLOW_AHEAD_M, xmax) if np.isfinite(head_x) else xmax
    vorticity_limits = (xmin, head_right) if head_right - xmin > 0 else x_limits

    phase_curls = [
        (phase, name, field)
        for phase, name, field in zip(("solid", "water"), vorticity_names, vorticities)
        if vorticity_phase in (phase, "both")
    ]
    solid_velocity = [("solid", sampler.fields[0], vectors[0])]
    solid_alpha = [("solid", ALPHA_FIELD, alpha_field)]
    tag = np.format_float_positional(float(t), trim="-")
    for kind, inputs in (
        ("vorticity", phase_curls),
        ("velocity_vectors", solid_velocity),
        ("alpha", solid_alpha),
    ):
        limits = vorticity_limits if kind == "vorticity" else x_limits
        grids = {}
        for phase, name, field in inputs:
            if field is None:
                reason = "field_missing" if status == "ok" else status
                print(f"显示 t={t:g} s（原始场 {raw_time:g} s），跳过 {name}: {reason}")
                continue
            try:
                grids[phase] = flow_grid(sampler, field, *limits, y_limits=y_limits)
            except ValueError as exc:
                print(f"跳过 {name} 流场图 t={t:g} s: {exc}")
        if grids:
            plot_flow_map(kind, grids, table, t, directory, limits, y_limits)
        else:
            (directory / f"{kind}_t{tag}.png").unlink(missing_ok=True)


def export_band_front(
    tables, times, case_directory, *, foam_case=None, foam_time_offset=None,
    solid_field="U.a", water_field="U.b", front_max_dt=None, csv_only=False,
    flow_maps=True, flow_y_limits=None, vorticity_phase=VORTICITY_PHASE,
    solid_vorticity_field=SOLID_VORTICITY_FIELD,
    water_vorticity_field=WATER_VORTICITY_FIELD,
):
    if not tables:
        return None
    if vorticity_phase not in ("solid", "water", "both"):
        raise ValueError("vorticity_phase 必须为 solid、water 或 both")
    vorticity_names = (solid_vorticity_field, water_vorticity_field)
    if not (0 <= FRONT_HEAD_TOL_M <= FRONT_SEARCH_MAX_M and FRONT_SEARCH_MAX_M > 0):
        raise ValueError("检查厚度前缘的搜索范围和到达容差")
    directory = Path(case_directory) / "band_front"
    directory.mkdir(parents=True, exist_ok=True)
    if front_max_dt is not None and not (np.isfinite(front_max_dt) and front_max_dt > 0):
        raise ValueError("front_max_dt 必须是正的有限秒数")
    sampler = None
    source, params, source_status = front_velocity_source(case_directory, foam_case, csv_only)
    summary_times = {}
    if source is not None:
        if solid_field == water_field:
            raise ValueError("请给两相指定不同的 OpenFOAM 速度场")
        if foam_time_offset is not None and not np.isfinite(foam_time_offset):
            raise ValueError("foam_time_offset 必须是有限的秒数")
        print(f"前缘速度场 ({source_status}): {source}，沙相 {solid_field}，水相 {water_field}")
        try:
            sampler = FoamPairSampler(source, solid_field, water_field)
        except ImportError:
            if foam_case is not None:
                raise
            source_status = "fluidfoam_unavailable"
            print("找到了原算例，但当前 Python 环境缺少 fluidfoam；已保留 CSV 前缘定位。")
        summary_times = front_field_times(case_directory) if foam_time_offset is None else {}
    elif not csv_only:
        print("找不到原始速度场。请设置 FRONT_FOAM_CASE 或用 --foam-case 指定含 constant/polyMesh 的算例目录。")

    def effective_lower(lower_column):
        return lower_column if all(lower_column in header for _, header, _ in tables) else "eta_m_a057"

    lower_columns = {tag: effective_lower(lc) for tag, _, lc, _, _ in FRONT_DEFINITIONS}
    for tag, _, lower_column, _, _ in FRONT_DEFINITIONS:
        if lower_columns[tag] != lower_column:
            print(f"CSV 缺少 {lower_column} 列，{tag} 采样点回退为 alpha=0.57-0.08 中点")

    rows_by_def = {tag: [] for tag, _, _, _, _ in FRONT_DEFINITIONS}
    for t, table in zip(times, tables):
        head_x = front_head_x(table)
        sample = None
        frame = None
        main_front = None
        raw_time, time_source = (np.nan, "")
        if sampler is not None:
            raw_time, time_source = front_field_time(t, table, foam_time_offset, summary_times, params)
            if flow_maps:
                frame = sampler.read_frame(raw_time)
                sample = sampler.point_sampler(*frame)
        for tag, column, lower_column, _, _ in FRONT_DEFINITIONS:
            xi, delta = front_profile(table, column)
            for level in FRONT_LEVELS_MM:
                row = dict(time_s=t, **find_band_front(xi, delta, level))
                front_sample_location(table, row, head_x, lower_columns[tag])
                row.update(foam_time_s=raw_time, foam_time_source=time_source)
                if row["sample_status"] == "csv_only":
                    if sampler is None:
                        row["sample_status"] = source_status
                    else:
                        if sample is None:
                            sample = sampler.read(raw_time)
                        us, uf, status = sample(row["front_x_m"], row["sample_y_m"])
                        row.update(
                            u_s_x_m_s=us, u_f_x_m_s=uf,
                            slip_f_minus_s_m_s=uf - us, sample_status=status,
                        )
                rows_by_def[tag].append(row)
                if tag == "zero_vel" and level == 3.0:
                    main_front = row
        if frame is not None:
            vectors, status = frame
            vorticities = [None, None]
            time_name, _ = sampler.time_directory(raw_time)
            if time_name is not None:
                for index, phase in enumerate(("solid", "water")):
                    if vorticity_phase in (phase, "both"):
                        field = vorticity_names[index]
                        try:
                            vorticities[index] = read_saved_vorticity(sampler, time_name, field)
                        except (ValueError, OSError, EOFError) as exc:
                            print(f"读取涡量失败 {sampler.path / time_name / field}: {exc}")
            alpha_field = None
            if time_name is not None:
                try:
                    alpha_field = sampler.read_scalar(raw_time)
                except (ValueError, OSError, EOFError) as exc:
                    print(f"读取 {ALPHA_FIELD} 失败: {exc}")
            export_flow_frame(
                sampler, vectors, status, table, t, raw_time, head_x, main_front,
                directory / "flow_fields", flow_y_limits, vorticities, vorticity_names,
                vorticity_phase, alpha_field=alpha_field,
            )

    rows = rows_by_def["zero_vel"]
    for tag, _, _, suffix, label in FRONT_DEFINITIONS:
        def_rows = rows_by_def[tag]
        write_records(directory / f"front_by_time{suffix}.csv", def_rows, list(def_rows[0]))
        for level in FRONT_LEVELS_MM:
            selected = [r for r in def_rows if r["level_mm"] == level]
            valid = sum(np.isfinite(r["u_s_x_m_s"]) for r in selected)
            reasons = [
                r["status"] if r["sample_status"] == "edge_unresolved" else r["sample_status"]
                for r in selected
            ]
            statuses, counts = np.unique(reasons, return_counts=True)
            print(f"[{tag}] {level:g} mm: 沙相中点有值 {valid}/{len(selected)} 帧，状态 {dict(zip(statuses.tolist(), counts.tolist()))}")
        intervals = write_front_intervals(def_rows, times, directory, front_max_dt, suffix)
        plot_front_speeds(def_rows, intervals, directory, suffix, label=label)
        plot_front_edge(def_rows, directory, suffix=suffix, label=label)
        plot_front_shields(tables, times, def_rows, directory, suffix=suffix, label=label)
        summary = []
        for level in FRONT_LEVELS_MM:
            hits = [r for r in def_rows if r["level_mm"] == level and r["within_head_tol"] == 1]
            first = hits[0] if hits else {}
            summary.append(dict(
                level_mm=level, search_max_m=FRONT_SEARCH_MAX_M, head_tol_m=FRONT_HEAD_TOL_M,
                first_observed_near_head_s=first.get("time_s", np.nan),
                first_status=first.get("status", "not_observed"),
            ))
        write_records(directory / f"front_arrival{suffix}.csv", summary, list(summary[0]))

    if sampler is not None:
        issues = {}
        for r in rows:
            if np.isfinite(r["sample_y_m"]) and r["sample_status"] != "ok":
                issues.setdefault(r["sample_status"], r)
        for cause, r in issues.items():
            print(
                f"  {cause}: 显示 t={r['time_s']:g} s，场时间 {r['foam_time_s']:g} s "
                f"({r['foam_time_source']})，目标 (x,y)=({r['front_x_m']:.8g}, {r['sample_y_m']:.8g}) m"
            )
            if cause == "foam_time_missing":
                closest = min(sampler.times, key=lambda item: abs(item[0] - r["foam_time_s"]))
                print(f"  最近保存时刻为 {closest[1]}；请核对时间映射。")

    cmap = LinearSegmentedColormap.from_list("band_front", BAND_CMAP_COLORS)
    draw_heatmap(
        tables, times, BAND_COLUMN, "band_front_heatmap_zero_vel.png", cmap,
        "Thickness (m)", "Headward edge of the zero-velocity band thickness",
        BAND_ZERO_VEL_VMIN, BAND_ZERO_VEL_VMAX, front_rows=rows, directory=directory,
    )
    draw_heatmap(
        tables, times, "band_thickness_m", "band_front_heatmap_a057.png", cmap,
        r"$\delta_{sf}$ (m)", "Headward edge of the band thickness",
        BAND_VMIN, BAND_VMAX, front_rows=rows_by_def["a057"], directory=directory,
    )
    print(f"厚度前缘: {directory}")
    return rows


# ==============================================================================
# 双层局地分层（R_rho / R_B / R_F）绘图与诊断模块
# ==============================================================================

def _head_window_for_table(table):
    """与流场图对齐的头部窗口 [x_left, x_right]。"""
    xs = col(table, "x_m")
    finite_x = xs[np.isfinite(xs)]
    if not finite_x.size:
        return None
    xmin, xmax = float(np.min(finite_x)), float(np.max(finite_x))
    head_x = front_head_x(table)
    window = FRONT_SEARCH_MAX_M + FLOW_AHEAD_M
    if np.isfinite(head_x) and xmax - xmin >= window:
        left = max(head_x - FRONT_SEARCH_MAX_M, xmin)
        right = min(left + window, head_x + FLOW_AHEAD_M)
        return (left, right)
    return (xmin, xmax)


def _front_x_lookup(tables, times, front_rows, level_mm=FRONT_EDGE_LEVEL_MM):
    """构建 {time_s: front_x_m} 查表字典，用于在沿程剖面上标出 3 mm 前锋位置。"""
    if not front_rows:
        return {}
    by_time = {float(r["time_s"]): r for r in front_rows if r["level_mm"] == level_mm}
    result = {}
    for t, table in zip(times, tables):
        row = by_time.get(float(t))
        if row is None or row["status"] not in ("crossing", "at_head"):
            continue
        edge_xi = row.get("edge_xi_m", np.nan)
        head_x = front_head_x(table)
        if np.isfinite(edge_xi) and np.isfinite(head_x):
            result[float(t)] = float(head_x - edge_xi)
    return result


def _front_xi_lookup(times, front_rows, level_mm=FRONT_EDGE_LEVEL_MM):
    """构建 {time_s: edge_xi_m} 查表字典；若该时刻未形成前锋，对应值为 np.inf（表示全段均在前锋之前）。"""
    if not front_rows:
        return {}
    by_time = {float(r["time_s"]): r for r in front_rows if r["level_mm"] == level_mm}
    result = {}
    for t in times:
        row = by_time.get(float(t))
        if row is None:
            result[float(t)] = np.inf
            continue
        if row["status"] in ("crossing", "at_head") and np.isfinite(row.get("edge_xi_m", np.nan)):
            result[float(t)] = float(row["edge_xi_m"])
        elif row["status"] == "upper_bound" and np.isfinite(row.get("edge_upper_bound_m", np.nan)):
            result[float(t)] = float(row["edge_upper_bound_m"])
        else:
            result[float(t)] = np.inf
    return result


def plot_stratification_profiles(tables, times, strat_dir):
    """逐时刻三联沿程剖面：(a) 双层几何包络；(b) R_rho(x)；(c) R_B(x)。"""
    profile_dir = strat_dir / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    selected_times = None if STRAT_PROFILE_TIMES is None else {float(v) for v in STRAT_PROFILE_TIMES}

    for t, table in zip(times, tables):
        if selected_times is not None and float(t) not in selected_times:
            continue
        xlim = _head_window_for_table(table)
        if xlim is None:
            continue
        x = col(table, "x_m")
        order = np.argsort(x, kind="stable")
        x = x[order]
        mask = np.isfinite(x) & (x >= xlim[0]) & (x <= xlim[1])
        if np.count_nonzero(mask) < 2:
            continue
        xs = x[mask]
        y057 = col(table, "eta_m_a057")[order][mask]
        y008 = col(table, "eta_m_a008")[order][mask]
        ydil = col(table, "dilute_top_y_m")[order][mask]
        r_rho = col(table, "R_rho")[order][mask]
        r_b = col(table, "R_B")[order][mask]
        if not (np.isfinite(r_rho).any() or np.isfinite(r_b).any()):
            continue

        with plt.rc_context(STRAT_FONT_RC):
            fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.6), sharex=True)
            ax0 = axes[0]
            ax0.fill_between(xs, y057, y008, color="#c86d51", alpha=0.45) #label="Dense layer (0.08–0.57)")
            ax0.fill_between(xs, y008, ydil, color="#5b8db8", alpha=0.30) #label="Dilute layer (top–0.08)")
            ax0.plot(xs, y057, "-", color="#643b11", lw=1.4, label=r"$\eta_{0.57}$")
            ax0.plot(xs, y008, "--", color="#b84a9b", lw=1.4, label=r"$\eta_{0.08}$")
            ax0.plot(xs, ydil, ":", color="#2a9d8f", lw=1.5, label=r"$\eta_{10^{-5}}$")
            ax0.set_ylabel(r"$y$ (m)")
            ax0.set_title(f" Two-layer geometry   |   $t = {t:g}$ s", loc="left")
            ax0.legend(frameon=False, ncol=3, loc="upper right", fontsize=18)
            ax0.grid(alpha=0.2)

            ax1 = axes[1]
            ax1.plot(xs, r_rho, "-", color="#264653", lw=1.8, label=r"$R_\rho = \overline{\alpha}_{sU} / \overline{\alpha}_{sL}$")
            ax1.axhline(STRAT_R_RHO_CRIT, color="#c1121f", ls="--", lw=1.2)
            ax1.set_ylabel(r"$R_\rho$")
            ax1.set_ylim(
                0.0,
                max(STRAT_R_RHO_VMAX, float(np.nanpercentile(r_rho[np.isfinite(r_rho)], 98)) * 1.1)
                if np.isfinite(r_rho).any() else STRAT_R_RHO_VMAX,
            )
            ax1.set_title(r" Local dynamic density ratio $R_\rho(x,t)$", loc="left")
            ax1.legend(frameon=False, loc="upper left", fontsize=18)
            ax1.grid(alpha=0.2)

            ax2 = axes[2]
            ax2.plot(xs, r_b, "-", color="#1d3557", lw=1.8)
            ax2.axhline(STRAT_R_B_CRIT, color="#c1121f", ls="--", lw=1.2, label=rf"$R_B = {STRAT_R_B_CRIT:g}$")
            ax2.axhline(STRAT_R_B_LOW, color="#ca9309", ls="--", lw=1.1, label=rf"$R_B = {STRAT_R_B_LOW:g}$")
            ax2.set(xlabel=r"Streamwise position $x$ (m)", ylabel=r"$R_B$", xlim=xlim, ylim=(-0.05, 1.08))
            ax2.set_title(r" Local buoyancy ratio $R_B(x,t)$", loc="left")
            ax2.legend(frameon=False, ncol=2, loc="upper left", fontsize=18)
            ax2.grid(alpha=0.2)

            tag = np.format_float_positional(float(t), trim="-")
            save_plot(fig, f"stratification_profiles_t{tag}.png", profile_dir)


def plot_stratification_fixed_x(tables, times, strat_dir):
    """提取并绘制固定流向断面 x 上 R_rho(t)、R_B(t) 随时间的演化。"""
    records = []
    cols_to_sample = (
        "R_rho", "R_B", "R_F", "h_dense_m", "h_dilute_m",
        "mean_alpha_057_008", "mean_alpha_dense", "mean_alpha_dilute",
    )
    for x_probe in STRAT_PROBE_X_M:
        for t, table in zip(times, tables):
            x = col(table, "x_m")
            row = {"x_m": float(x_probe), "time_s": float(t)}
            for name in cols_to_sample:
                row[name] = float(interpolate_valid(x, col(table, name), np.array([x_probe]))[0])
            records.append(row)

    write_records(
        strat_dir / "stratification_at_fixed_x.csv",
        records, ["x_m", "time_s", *cols_to_sample],
    )

    colours = ["#264653", "#2a9d8f", "#e76f51", "#457b9d", "#8d5b4c"]
    with plt.rc_context(STRAT_FONT_RC):
        fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True)
        has_any = False
        for i, x_probe in enumerate(STRAT_PROBE_X_M):
            sub = [r for r in records if r["x_m"] == float(x_probe)]
            tt = np.array([r["time_s"] for r in sub], dtype=float)
            c = colours[i % len(colours)]
            lbl = rf"$x = {x_probe:g}$ m"
            for ax, key in zip(axes, ("R_rho", "R_B")):
                vals = np.array([r[key] for r in sub], dtype=float)
                if np.isfinite(vals).any():
                    ax.plot(tt, vals, "o-", lw=1.6, ms=4.5, color=c, label=lbl)
                    has_any = True
        if not has_any:
            plt.close(fig)
            print("固定断面分层图: 指定 STRAT_PROBE_X_M 处无有效数据，跳过")
            return records

        axes[0].axhline(STRAT_R_RHO_CRIT, color="#c1121f", ls="--", lw=1.2)
        axes[0].set(ylabel=r"$R_\rho$", ylim=(0.0, STRAT_R_RHO_VMAX))
        axes[0].set_title(r"(a) Local density ratio $R_\rho$ at fixed stations", loc="left")
        axes[0].legend(frameon=False, ncol=3, loc="upper right")

        axes[1].axhline(STRAT_R_B_CRIT, color="#c1121f", ls="--", lw=1.2)
        axes[1].axhline(STRAT_R_B_LOW, color="#ca9309", ls="--", lw=1.1)
        axes[1].set(xlabel=r"Time $t$ (s)", ylabel=r"$R_B$", ylim=(-0.05, 1.05))
        axes[1].set_title(r"(b) Local buoyancy distribution ratio $R_B$", loc="left")

        for ax in axes:
            ax.grid(alpha=0.2)
        save_plot(fig, "stratification_at_fixed_x.png", strat_dir)
    return records


def plot_stratification_at_front(tables, times, front_rows, strat_dir, level_mm=None):
    """在 3 mm 致密层前缘处采样 R_rho、R_B、R_F 及 h_U/h_L 并绘时间曲线。"""
    if not front_rows:
        return
    level = FRONT_EDGE_LEVEL_MM if level_mm is None else level_mm
    track = {r["time_s"]: r for r in front_rows if r["level_mm"] == level}
    records = []
    for t, table in zip(times, tables):
        row = track.get(t)
        if row is None:
            continue
        edge = row["edge_xi_m"]
        rec = dict(
            time_s=float(t), level_mm=level, edge_xi_m=edge, status=row["status"],
            R_rho=np.nan, R_B=np.nan, R_F=np.nan, h_dense_m=np.nan, h_dilute_m=np.nan,
            thickness_ratio_hU_hL=np.nan,
            mean_alpha_057_008=np.nan, mean_alpha_dense=np.nan, mean_alpha_dilute=np.nan,
        )
        if row["status"] in ("crossing", "at_head") and np.isfinite(edge):
            dist = col(table, "distance_behind_head_m")
            for key in (
                "R_rho", "R_B", "R_F", "h_dense_m", "h_dilute_m",
                "mean_alpha_057_008", "mean_alpha_dense", "mean_alpha_dilute",
            ):
                rec[key] = float(interpolate_valid(dist, col(table, key), np.array([edge]))[0])
            if np.isfinite(rec["h_dense_m"]) and rec["h_dense_m"] > 0 and np.isfinite(rec["h_dilute_m"]):
                rec["thickness_ratio_hU_hL"] = rec["h_dilute_m"] / rec["h_dense_m"]
        records.append(rec)

    write_records(strat_dir / f"stratification_at_front_{level:g}mm.csv", records, list(records[0]))
    tt = np.array([r["time_s"] for r in records], dtype=float)
    rr = np.array([r["R_rho"] for r in records], dtype=float)
    rb = np.array([r["R_B"] for r in records], dtype=float)
    rf = np.array([r["R_F"] for r in records], dtype=float)
    if not (np.isfinite(rr).any() or np.isfinite(rb).any()):
        return

    with plt.rc_context(STRAT_FONT_RC):
        fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.2), sharex=True)
        axes[0].plot(tt, rr, "o-", lw=1.7, ms=5, color="#264653", label=r"$R_\rho$ at front")
        axes[0].axhline(STRAT_R_RHO_CRIT, color="#c1121f", ls="--", lw=1.2,
                        label=rf"$R_\rho = {STRAT_R_RHO_CRIT:g}$")
        axes[0].set(ylabel=r"$R_\rho$", ylim=(0.0, STRAT_R_RHO_VMAX))
        axes[0].set_title(rf"Stratification metrics at the $\delta = {level:g}$ mm dense front", loc="left")
        axes[0].legend(frameon=False, loc="upper right")
        axes[0].grid(alpha=0.2)

        axes[1].plot(tt, rb, "o-", lw=1.7, ms=5, color="#1d3557", label=r"$R_B$ at front")
        if np.isfinite(rf).any():
            axes[1].plot(tt, rf, "s--", lw=1.5, ms=4.5, color="#e76f51", label=r"$R_F$ at front")
        axes[1].axhline(STRAT_R_B_CRIT, color="#c1121f", ls="--", lw=1.2, label=rf"$R_B = {STRAT_R_B_CRIT:g}$")
        axes[1].axhline(STRAT_R_B_LOW, color="#6c757d", ls=":", lw=1.1, label=rf"$R_B = {STRAT_R_B_LOW:g}$")
        axes[1].set(xlabel=r"Time $t$ (s)", ylabel=r"$R_B,\; R_F$", ylim=(-0.1, 1.1))
        axes[1].legend(frameon=False, ncol=2, loc="upper right")
        axes[1].grid(alpha=0.2)
        save_plot(fig, f"stratification_at_front_{level:g}mm.png", strat_dir)


def plot_stratification_regime_map(fixed_x_records, strat_dir):
    """绘制 R_rho - R_B 双密度流态相图及固定断面的时间演化轨迹。"""
    if not fixed_x_records:
        return
    with plt.rc_context(STRAT_FONT_RC):
        fig, ax = plt.subplots(figsize=(8.6, 6.4))
        ax.axvspan(STRAT_R_RHO_CRIT, 1.0, color="#e9ecef", alpha=0.65, zorder=0)
        ax.axhspan(0.0, STRAT_R_B_LOW, xmin=0.0, xmax=STRAT_R_RHO_CRIT, color="#fdebd0", alpha=0.55, zorder=0)
        ax.axhspan(STRAT_R_B_LOW, STRAT_R_B_CRIT, xmin=0.0, xmax=STRAT_R_RHO_CRIT, color="#f4f1de", alpha=0.45, zorder=0)
        ax.axhspan(STRAT_R_B_CRIT, 1.0, xmin=0.0, xmax=STRAT_R_RHO_CRIT, color="#dbe9f4", alpha=0.55, zorder=0)

        ax.axvline(STRAT_R_RHO_CRIT, color="#333333", ls="--", lw=1.4)
        ax.hlines([STRAT_R_B_LOW, STRAT_R_B_CRIT], 0.0, STRAT_R_RHO_CRIT,
                  colors=["#6c757d", "#c1121f"], linestyles=[":", "--"], linewidths=1.3)

        ax.text(0.70, 0.52, "Weakly stratified\n(mixed single-like current)",
                ha="center", va="center", fontsize=12, color="#495057")
        ax.text(0.20, 0.14, "Strongly stratified:\nBasal-concentrated",
                ha="center", va="center", fontsize=11.5, color="#8c3b14")
        ax.text(0.20, 0.40, "Transition /\ncomparable buoyancy",
                ha="center", va="center", fontsize=10.5, color="#6b5b2a")
        ax.text(0.20, 0.76, "Strongly stratified:\nDilute-dominated",
                ha="center", va="center", fontsize=11.5, color="#1d4e73")

        markers = ("o", "s", "^", "D", "v")
        cmap = plt.get_cmap("viridis")
        all_t = [r["time_s"] for r in fixed_x_records if np.isfinite(r["R_rho"]) and np.isfinite(r["R_B"])]
        if not all_t:
            plt.close(fig)
            return
        norm = plt.Normalize(min(all_t), max(all_t) if max(all_t) > min(all_t) else min(all_t) + 1.0)
        sc = None
        legend_handles = []
        for i, x_probe in enumerate(STRAT_PROBE_X_M):
            sub = [
                r for r in fixed_x_records
                if r["x_m"] == float(x_probe) and np.isfinite(r["R_rho"]) and np.isfinite(r["R_B"])
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: r["time_s"])
            rr = np.array([r["R_rho"] for r in sub])
            rb = np.array([r["R_B"] for r in sub])
            tt = np.array([r["time_s"] for r in sub])
            mk = markers[i % len(markers)]
            ax.plot(rr, rb, "-", color="#444444", lw=1.1, alpha=0.65, zorder=2)
            sc = ax.scatter(rr, rb, c=tt, cmap=cmap, norm=norm, marker=mk, s=55,
                            edgecolors="#222222", linewidths=0.5, zorder=3)
            legend_handles.append(
                Line2D([], [], color="#444444", marker=mk, mfc="#888888", mec="#222222",
                       ms=7, lw=1.1, label=rf"$x = {x_probe:g}$ m")
            )
        if sc is not None:
            fig.colorbar(sc, ax=ax, pad=0.02).set_label(r"Time $t$ (s)")
        if legend_handles:
            ax.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.9)
        ax.set(
            xlabel=r"Local dynamic density ratio $R_\rho$",
            ylabel=r"Local buoyancy distribution ratio $R_B$",
            xlim=(0.0, 1.0), ylim=(0.0, 1.0),
            title="Two-layer stratification regime map",
        )
        ax.grid(alpha=0.18)
        save_plot(fig, "stratification_regime_map.png", strat_dir)


def export_stratification_analysis(tables, times, case_directory, front_rows=None):
    """基于 R_rho / R_B / R_F 列输出时空热图、沿程剖面、时间演化与相图。"""
    required = ("R_rho", "R_B")
    if not any(all(name in header for name in required) for _, header, _ in tables):
        print("提示：输入 CSV 中未找到 R_rho / R_B 列，跳过双层分层绘图。")
        return

    strat_dir = Path(case_directory) / "band_front" / "stratification"
    strat_dir.mkdir(parents=True, exist_ok=True)

    draw_heatmap(
        tables, times, "R_rho", "R_rho_heatmap.png", "YlGnBu_r",
        r"$R_\rho$", r"Local dynamic density ratio $R_\rho$",
        vmin=0.0, vmax=STRAT_R_RHO_VMAX, front_rows=front_rows,
        directory=strat_dir, contour_levels=[STRAT_R_RHO_CRIT],
    )
    draw_heatmap(
        tables, times, "R_B", "R_B_heatmap.png", "RdYlBu",
        r"$R_B$", r"Local buoyancy distribution ratio $R_B$",
        vmin=0.0, vmax=1.0, front_rows=front_rows,
        directory=strat_dir, contour_levels=[STRAT_R_B_LOW, STRAT_R_B_CRIT],
    )
    if any("R_F" in header for _, header, _ in tables):
        draw_heatmap(
            tables, times, "R_F", "R_F_heatmap.png", "RdYlBu",
            r"$R_F$", r"Local buoyancy-flux ratio $R_F$",
            vmin=0.0, vmax=1.0, front_rows=front_rows,
            directory=strat_dir, contour_levels=[STRAT_R_B_CRIT],
        )

    plot_stratification_profiles(tables, times, strat_dir)
    fixed_records = plot_stratification_fixed_x(tables, times, strat_dir)
    plot_stratification_regime_map(fixed_records, strat_dir)
    plot_stratification_at_front(tables, times, front_rows, strat_dir)
    print(f"双层分层分析完成: {strat_dir}")


# ==============================================================================
# 新增模块 1：层内浓度结构与相对厚度占比（速度加权，默认屏蔽 3 mm 前锋下游）
# ==============================================================================

def _thickness_fraction_col(table):
    """计算致密层相对厚度占比 h_L / (h_L + h_U)。"""
    h_l = col(table, "h_dense_m")
    h_u = col(table, "h_dilute_m")
    h_tot = h_l + h_u
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where((h_l >= 0) & (h_u >= 0) & (h_tot > 0), h_l / h_tot, np.nan)
    return frac


def _masked_mean_alpha_dense(table, front_xi=None, mask_mode=None, min_thickness_m=None):
    """返回致密层速度加权均浓 mean_alpha_dense，并按 DENSE_ALPHA_MASK_MODE 屏蔽前锋上游/下游区：
      - "behind_front": 仅屏蔽 3 mm 前锋下游（即前锋至浊流鼻头间 xi < front_xi / x > front_x），
                        前锋后方全段连续保留（即使主体局地变薄也不断开）；
                        若该时刻尚未形成 3 mm 前锋（front_xi 为 inf），全段置为 NaN。
      - "thickness"   : 逐点屏蔽 delta_sf < min_thickness_m 的网格列。
      - "none"        : 不屏蔽。
    """
    mode = DENSE_ALPHA_MASK_MODE if mask_mode is None else mask_mode
    a_dense = col(table, "mean_alpha_dense").astype(float, copy=True)

    if mode == "none":
        return a_dense

    if mode == "behind_front":
        if front_xi is None:
            xi_prof, delta_prof = front_profile(table, BAND_COLUMN)
            row = find_band_front(xi_prof, delta_prof, FRONT_EDGE_LEVEL_MM)
            if row["status"] in ("crossing", "at_head") and np.isfinite(row["edge_xi_m"]):
                front_xi = float(row["edge_xi_m"])
            elif row["status"] == "upper_bound" and np.isfinite(row["edge_upper_bound_m"]):
                front_xi = float(row["edge_upper_bound_m"])
            else:
                front_xi = np.inf
        if not np.isfinite(front_xi):
            a_dense[:] = np.nan
            return a_dense
        xi = col(table, "distance_behind_head_m")
        ahead_of_front = (~np.isfinite(xi)) | (xi < float(front_xi) - 1e-12)
        a_dense[ahead_of_front] = np.nan
        return a_dense

    if mode == "thickness":
        thr = DENSE_ALPHA_MIN_THICKNESS_M if min_thickness_m is None else float(min_thickness_m)
        if thr > 0.0:
            h_l = col(table, "h_dense_m")
            if not np.isfinite(h_l).any():
                h_l = col(table, "band_thickness_m")
            invalid = ~(np.isfinite(h_l) & (h_l >= thr))
            a_dense[invalid] = np.nan
        return a_dense

    raise ValueError(f"未知的 DENSE_ALPHA_MASK_MODE: {mode}")


def _dense_alpha_label(base=r"Dense layer $\overline{\alpha}_{sL}$"):
    if DENSE_ALPHA_MASK_MODE == "thickness" and DENSE_ALPHA_MIN_THICKNESS_M > 0:
        return rf"{base} ($\delta_{{\mathrm{{sf}}}} \geq {DENSE_ALPHA_MIN_THICKNESS_M * 1000:g}$ mm)"
    return base


def plot_concentration_structure_profiles(tables, times, front_rows, struct_dir):
    """逐时刻双联沿程剖面（对齐流场窗口，叠加 3 mm 前锋垂线）：
      (a) 下层致密层（默认仅屏蔽 3 mm 前锋下游）与上层稀疏层速度加权均浓同图对比
      (b) 相对厚度占比 delta_sf / (h_L + h_U)（左轴）与绝对厚度 delta_sf (mm)（右轴）
    """
    profile_dir = struct_dir / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    selected_times = None if FLUX_PROFILE_TIMES is None else {float(v) for v in FLUX_PROFILE_TIMES}
    front_x_map = _front_x_lookup(tables, times, front_rows)
    front_xi_map = _front_xi_lookup(times, front_rows)

    for t, table in zip(times, tables):
        if selected_times is not None and float(t) not in selected_times:
            continue
        xlim = _head_window_for_table(table)
        if xlim is None:
            continue
        x = col(table, "x_m")
        order = np.argsort(x, kind="stable")
        x = x[order]
        mask = np.isfinite(x) & (x >= xlim[0]) & (x <= xlim[1])
        if np.count_nonzero(mask) < 2:
            continue

        xs = x[mask]
        a_dense_u = _masked_mean_alpha_dense(table, front_xi=front_xi_map.get(float(t)))[order][mask]
        a_dilute_u = col(table, "mean_alpha_dilute")[order][mask]
        h_l = col(table, "h_dense_m")[order][mask]
        h_frac = _thickness_fraction_col(table)[order][mask]
        if not (np.isfinite(a_dense_u).any() or np.isfinite(a_dilute_u).any()):
            continue

        fx = front_x_map.get(float(t), np.nan)
        front_line = []

        with plt.rc_context(FLOW_FONT_RC):
            fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.2), sharex=True)

            # (a) 致密层与稀疏层速度加权均浓同图对比
            ax0 = axes[0]
            dense_lbl = _dense_alpha_label(r"Dense layer $\overline{\alpha}_{sL}$")
            if CONC_PROFILE_LOG_Y:
                lines_a = []
                if np.isfinite(a_dense_u).any():
                    lines_a += ax0.plot(xs, a_dense_u, "-", color="#993e34", lw=1.8, label=dense_lbl)
                if np.isfinite(a_dilute_u).any():
                    lines_a += ax0.plot(
                        xs, a_dilute_u, "--", color="#1d3557", lw=1.8,
                        label=r"Dilute layer $\overline{\alpha}_{sU}$",
                    )
                ax0.set_yscale("log")
                ax0.set_ylabel(r"Velocity-weighted $\overline{\alpha}_s$")
                ax0.set_ylim(1e-3, 0.65)
                ax0.grid(alpha=0.2, which="both")
            else:
                lines_a = []
                if np.isfinite(a_dense_u).any():
                    lines_a += ax0.plot(xs, a_dense_u, "-", color="#993e34", lw=1.8, label=dense_lbl)
                ax0.set_ylabel(r"Dense $\overline{\alpha}_{sL}$", color="#993e34")
                ax0.tick_params(axis="y", labelcolor="#993e34")
                ymax_l = float(np.nanmax(a_dense_u[np.isfinite(a_dense_u)])) * 1.15 if np.isfinite(a_dense_u).any() else 0.50
                ax0.set_ylim(0.0, max(0.45, ymax_l))
                ax0.grid(alpha=0.2)

                ax0r = ax0.twinx()
                dilute_scale = 10.0 ** (-DILUTE_ALPHA_AXIS_EXP)
                if np.isfinite(a_dilute_u).any():
                    lines_a += ax0r.plot(
                        xs, a_dilute_u * dilute_scale, "--", color="#1d3557", lw=1.7,
                        label=r"Dilute layer $\overline{\alpha}_{sU}$",
                    )
                ax0r.set_ylabel(r"Dilute $\overline{\alpha}_{sU}$", color="#1d3557")
                ax0r.tick_params(axis="y", labelcolor="#1d3557")
                ymax_u = (
                    float(np.nanmax(a_dilute_u[np.isfinite(a_dilute_u)])) * dilute_scale * 1.18
                    if np.isfinite(a_dilute_u).any()
                    else 4.0
                )
                ax0r.set_ylim(0.0, max(3.0, ymax_u))
                ax0r.text(
                    1.0, 1.02, rf"$\times 10^{{{DILUTE_ALPHA_AXIS_EXP}}}$",
                    transform=ax0r.transAxes, ha="right", va="bottom",
                    fontsize=12, color="#1d3557",
                )

            ax0.set_title(f" Velocity-weighted mean sediment concentration   |   $t = {t:g}$ s", loc="left")

            # (b) 相对厚度占比 + 绝对厚度
            ax1 = axes[1]
            l1 = ax1.plot(
                xs, h_frac , "-", color="#264653", lw=1.8,
                label=r"$\delta_{\mathrm{sf}} / (h_L + h_U)$",
            )
            ax1.set_ylabel(r"$\delta_{\mathrm{sf}} / (h_L + h_U)$ ", color="#264653")
            ax1.tick_params(axis="y", labelcolor="#264653")
            ax1.set_ylim(
                0.0,
                min(1.05, max(0.35, float(np.nanmax(h_frac[np.isfinite(h_frac)])) * 1.15))
                if np.isfinite(h_frac).any() else 1.0,
            )
            ax1.set_xlabel(r"Streamwise position $x$ (m)")
            ax1.set_xlim(xlim)
            ax1.set_title(r"Sheet-flow relative thickness fraction and absolute thickness $\delta_{\mathrm{sf}}$", loc="left")
            ax1.grid(alpha=0.2)

            ax1r = ax1.twinx()
            thick_scale = 10.0 ** (-DENSE_THICKNESS_AXIS_EXP)
            l2 = ax1r.plot(xs, h_l * thick_scale, "--", color="#c86d51", lw=1.5,
                           label=r"$\delta_{\mathrm{sf}}$ (m)")
            ax1r.set_ylabel(r"$\delta_{\mathrm{sf}}$ (m)", color="#c86d51")
            ax1r.tick_params(axis="y", labelcolor="#c86d51")
            ax1r.set_ylim(
                0.0,
                max(1.0, float(np.nanmax(h_l[np.isfinite(h_l)])) * thick_scale * 1.15)
                if np.isfinite(h_l).any() else 3.0,
            )
            ax1r.text(
                1.0, 1.02, rf"$\times 10^{{{DENSE_THICKNESS_AXIS_EXP}}}$",
                transform=ax1r.transAxes, ha="right", va="bottom",
                fontsize=12, color="#c86d51",
            )

            # 在两张子图同步标出 3 mm 层移前锋（不写具体 x 数值）
            if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
                for ax in axes:
                    ax.axvline(fx, color="#E70936", ls=":", lw=1.5)
                front_line = [Line2D([], [], color="#E70936", ls=":", lw=1.5,
                                     label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front")]

            all_a = lines_a + front_line
            ax0.legend(all_a, [l.get_label() for l in all_a],
                       frameon=False, loc="upper left", ncol=3, fontsize=11.5)
            lines_b = l1 + l2
            ax1.legend(lines_b, [l.get_label() for l in lines_b],
                       frameon=False, loc="upper left", ncol=2, fontsize=12)

            tag = np.format_float_positional(float(t), trim="-")
            save_plot(fig, f"concentration_structure_t{tag}.png", profile_dir)


def _integrate_valid_segments(x, y, mask):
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


def _measure_length_below_threshold(x, y, valid_mask, threshold):
    """按分段线性插值精确计算有效区间内满足 y(x) < threshold 的流向累积长度 (m)。"""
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
            total += dx * float(np.clip((threshold - y0) / (y1 - y0), 0.0, 1.0))
        elif not b0 and b1:
            total += dx * float(np.clip((threshold - y1) / (y0 - y1), 0.0, 1.0))
    return float(total)


def plot_global_concentration_evolution(tables, times, front_rows, struct_dir):
    """统计并绘制全流场（剔除近入口冲刷区 x < INLET_EXCLUDE_X_M，不切分头部/主体）的：
      (a) 速度加权整体均浓：3 mm 前锋后方致密层 <alpha_sL> 与全流场稀疏层 <alpha_sU>（层厚加权积分）
      (b) 全流场致密层相对厚度占比 ∫h_L dx / ∫(h_L + h_U) dx（左轴）与峰值层厚 delta_sf,max（右轴）
    同时在汇总 CSV 中输出 Plan A + R_B 指标（R_B_min、L_RB_lt_03_m、L_RB_lt_05_m）。
    """
    front_xi_map = _front_xi_lookup(times, front_rows)
    records = []
    for t, table in zip(times, tables):
        x = col(table, "x_m")
        order = np.argsort(x, kind="stable")
        x = x[order]
        xi = col(table, "distance_behind_head_m")[order]
        front_xi = front_xi_map.get(float(t), np.inf)
        a_dense_u = _masked_mean_alpha_dense(table, front_xi=front_xi)[order]
        a_dilute_u = col(table, "mean_alpha_dilute")[order]
        h_l = col(table, "h_dense_m")[order]
        h_u = col(table, "h_dilute_m")[order]
        r_b = col(table, "R_B")[order]

        in_full = np.isfinite(x) & np.isfinite(xi) & (xi >= 0.0) & (x >= INLET_EXCLUDE_X_M)
        behind_front = in_full & (xi >= float(front_xi) - 1e-12) if np.isfinite(front_xi) else np.zeros_like(in_full)

        # 层厚加权速度加权均浓（避免极薄单元畸变）
        valid_l = behind_front & np.isfinite(a_dense_u) & np.isfinite(h_l) & (h_l > 0.0)
        valid_u = in_full & np.isfinite(a_dilute_u) & np.isfinite(h_u) & (h_u > 0.0)
        num_l = _integrate_valid_segments(x, a_dense_u * h_l, valid_l)
        den_l = _integrate_valid_segments(x, h_l, valid_l)
        num_u = _integrate_valid_segments(x, a_dilute_u * h_u, valid_u)
        den_u = _integrate_valid_segments(x, h_u, valid_u)
        alpha_dense_global = num_l / den_l if (np.isfinite(num_l) and np.isfinite(den_l) and den_l > 0.0) else np.nan
        alpha_dilute_global = num_u / den_u if (np.isfinite(num_u) and np.isfinite(den_u) and den_u > 0.0) else np.nan

        valid_h = in_full & np.isfinite(h_l) & np.isfinite(h_u) & (h_l >= 0.0) & (h_u >= 0.0)
        int_hl = _integrate_valid_segments(x, h_l, valid_h)
        int_hu = _integrate_valid_segments(x, h_u, valid_h)
        thick_frac_global = (
            int_hl / (int_hl + int_hu)
            if (np.isfinite(int_hl) and np.isfinite(int_hu) and (int_hl + int_hu) > 0.0)
            else np.nan
        )

        hl_bf = h_l[behind_front & np.isfinite(h_l)]
        delta_sf_max_mm = float(np.max(hl_bf)) * 1000.0 if hl_bf.size else np.nan

        valid_rb_bf = behind_front & np.isfinite(r_b) & (r_b >= 0.0) & (r_b <= 1.0)
        if np.any(valid_rb_bf):
            rb_min = float(np.min(r_b[valid_rb_bf]))
            l_lt_03 = _measure_length_below_threshold(x, r_b, valid_rb_bf, STRAT_R_B_LOW)
            l_lt_05 = _measure_length_below_threshold(x, r_b, valid_rb_bf, STRAT_R_B_CRIT)
        else:
            rb_min = np.nan
            has_rb = np.isfinite(r_b[in_full]).any()
            l_lt_03 = 0.0 if has_rb else np.nan
            l_lt_05 = 0.0 if has_rb else np.nan

        records.append(dict(
            time_s=float(t),
            inlet_exclude_x_m=INLET_EXCLUDE_X_M,
            global_alpha_dense_u=alpha_dense_global,
            global_alpha_dilute_u=alpha_dilute_global,
            global_thickness_frac=thick_frac_global,
            delta_sf_max_mm=delta_sf_max_mm,
            R_B_min_behind_front=rb_min,
            L_RB_lt_05_m=l_lt_05,
            L_RB_lt_03_m=l_lt_03,
        ))

    if not records:
        return
    write_records(struct_dir / "global_concentration_thickness.csv", records, list(records[0]))

    tt = np.array([r["time_s"] for r in records], dtype=float)
    with plt.rc_context(STRAT_FONT_RC):
        fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.2), sharex=True)

        # (a) 全流场速度加权整体均浓（对数纵轴，展现跨量级反差）
        ax0 = axes[0]
        ax0.plot(
            tt, [r["global_alpha_dense_u"] for r in records], "o-", color="#993e34", lw=1.8, ms=4.8,
            label=rf"Dense layer $\langle\overline{{\alpha}}_{{sL}}\rangle$ (behind {FRONT_EDGE_LEVEL_MM:g} mm front)",
        )
        ax0.plot(
            tt, [r["global_alpha_dilute_u"] for r in records], "s--", color="#1d3557", lw=1.8, ms=4.6,
            label=r"Dilute layer $\langle\overline{\alpha}_{sU}\rangle$ (whole current)",
        )
        ax0.set_yscale("log")
        ax0.set(ylabel=r"Velocity-weighted $\overline{\alpha}_s$", ylim=(1e-3, 0.7))
        ax0.set_title(
            rf"(a) Whole-current velocity-weighted sediment concentration ($x \geq {INLET_EXCLUDE_X_M:g}$ m)",
            loc="left",
        )
        ax0.legend(frameon=False, loc="center right", fontsize=11.5)
        ax0.grid(alpha=0.22, which="both")

        # (b) 相对厚度占比（左轴）+ 峰值致密层厚（右轴）
        ax1 = axes[1]
        frac_pct = np.array([r["global_thickness_frac"] * 100.0 for r in records], dtype=float)
        dmax_mm = np.array([r["delta_sf_max_mm"] for r in records], dtype=float)
        l1 = ax1.plot(tt, frac_pct, "o-", color="#264653", lw=1.8, ms=4.8,
                      label=r"$\int h_L\,\mathrm{d}x\,/\,\int (h_L+h_U)\,\mathrm{d}x$")
        ax1.set_ylabel(r"Global thickness share (%)", color="#264653")
        ax1.tick_params(axis="y", labelcolor="#264653")
        ax1.set_ylim(bottom=0.0)
        ax1.set_xlabel(r"Time $t$ (s)")
        ax1.set_title(r"(b) Whole-current sheet-flow thickness share and peak thickness $\delta_{\mathrm{sf,max}}$", loc="left")
        ax1.grid(alpha=0.22)

        ax1r = ax1.twinx()
        l2 = ax1r.plot(tt, dmax_mm, "^--", color="#c86d51", lw=1.6, ms=4.8,
                       label=r"Peak $\delta_{\mathrm{sf,max}}$ (mm)")
        ax1r.set_ylabel(r"$\delta_{\mathrm{sf,max}}$ (mm)", color="#c86d51")
        ax1r.tick_params(axis="y", labelcolor="#c86d51")
        ax1r.set_ylim(bottom=0.0)

        lines_b = l1 + l2
        ax1.legend(lines_b, [l.get_label() for l in lines_b], frameon=False, loc="upper left", fontsize=11.5)

        save_plot(fig, "global_concentration_thickness.png", struct_dir)


def export_concentration_structure_analysis(tables, times, case_directory, front_rows=None):
    """输出层内速度加权浓度结构（默认仅屏蔽 3 mm 前锋下游）、相对厚度占比时空热图及全流场整体演化汇总。"""
    if not any("h_dense_m" in header and "h_dilute_m" in header for _, header, _ in tables):
        print("提示：输入 CSV 中缺少 h_dense_m / h_dilute_m，跳过浓度与厚度结构分析。")
        return

    struct_dir = Path(case_directory) / "band_front" / "concentration_structure"
    struct_dir.mkdir(parents=True, exist_ok=True)
    distance = np.linspace(0, HEATMAP_DIST_MAX, HEATMAP_NX)
    front_xi_map = _front_xi_lookup(times, front_rows)

    # 1. 相对厚度占比时空热图
    frac_grid = 100.0 * heatmap_grid_from_func(tables, distance, _thickness_fraction_col)
    draw_heatmap_grid(
        frac_grid, distance, times, "thickness_fraction_heatmap.png", "YlOrBr",
        r"$\delta_{\mathrm{sf}} / (h_L + h_U)$ (%)",
        r"Relative thickness fraction of sheet-flow layer $\delta_{\mathrm{sf}} / h_{\mathrm{tot}}$",
        vmin=0.0, vmax=40.0, front_rows=front_rows, directory=struct_dir,
        contour_levels=[10.0, 20.0],
    )

    # 2. 致密层速度加权均浓时空热图（按 DENSE_ALPHA_MASK_MODE 屏蔽）
    if any("mean_alpha_dense" in header for _, header, _ in tables):
        dense_grid = np.array([
            interpolate_valid(
                col(table, "distance_behind_head_m"),
                _masked_mean_alpha_dense(table, front_xi=front_xi_map.get(float(t))),
                distance,
            )
            for t, table in zip(times, tables)
        ])
        if DENSE_ALPHA_MASK_MODE == "behind_front":
            dense_title = rf"Velocity-weighted concentration in dense layer (behind {FRONT_EDGE_LEVEL_MM:g} mm front)"
        elif DENSE_ALPHA_MASK_MODE == "thickness" and DENSE_ALPHA_MIN_THICKNESS_M > 0:
            dense_title = rf"Velocity-weighted concentration in dense layer ($\delta_{{\mathrm{{sf}}}} \geq {DENSE_ALPHA_MIN_THICKNESS_M * 1000:g}$ mm)"
        else:
            dense_title = "Velocity-weighted concentration in dense layer"
        draw_heatmap_grid(
            dense_grid, distance, times, "mean_alpha_dense_flux_heatmap.png", "OrRd",
            r"$\overline{\alpha}_{sL}$", dense_title,
            vmin=0.08, vmax=0.40, front_rows=front_rows, directory=struct_dir,
        )

    # 3. 逐时刻双联剖面 + 全流场整体时间演化
    plot_concentration_structure_profiles(tables, times, front_rows, struct_dir)
    plot_global_concentration_evolution(tables, times, front_rows, struct_dir)
    print(f"浓度与厚度结构分析完成: {struct_dir}")


# ==============================================================================
# 新增模块 2：双界面固相通量收支（0.57*e_057 vs -0.08*e_008）与界面剪应力分配
# ==============================================================================

def _j_bed(table):
    """底界面固相通量 J_bed = 0.57 * e_057 (>0: 床面冲刷补给致密层; <0: 淤积损失)。"""
    return INTERFACE_ALPHA_LOWER * col(table, "e_m_s_a057")


def _j_int_supply(table):
    """上界面向致密层的补给通量 -J_int = -0.08 * e_008 (>0: 上层沉降补给; <0: 扬沙进入稀疏层)。"""
    return -INTERFACE_ALPHA_UPPER * col(table, "e_m_s_a008")


def _j_net(table):
    """致密层净垂向固相源项 J_net = 0.57*e_057 - 0.08*e_008 (>0: 净补给/增厚; <0: 净损失)。"""
    return _j_bed(table) + _j_int_supply(table)


def plot_interface_flux_profiles(tables, times, front_rows, budget_dir):
    """逐时刻双界面固相通量沿程剖面：
      (a) 双层几何包络（对照沙丘与头部隆起）
      (b) 床面补给 J_bed = 0.57*e_057 与上层沉降补给 -J_int = -0.08*e_008 同框对比
      (c) 致密层净垂向源项 J_net = J_bed - J_int（正负分区填色）
    """
    profile_dir = budget_dir / "flux_profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    selected_times = None if FLUX_PROFILE_TIMES is None else {float(v) for v in FLUX_PROFILE_TIMES}
    front_x_map = _front_x_lookup(tables, times, front_rows)

    for t, table in zip(times, tables):
        if selected_times is not None and float(t) not in selected_times:
            continue
        xlim = _head_window_for_table(table)
        if xlim is None:
            continue
        x = col(table, "x_m")
        order = np.argsort(x, kind="stable")
        x = x[order]
        mask = np.isfinite(x) & (x >= xlim[0]) & (x <= xlim[1])
        if np.count_nonzero(mask) < 2:
            continue

        xs = x[mask]
        y057 = col(table, "eta_m_a057")[order][mask]
        y008 = col(table, "eta_m_a008")[order][mask]
        ydil = col(table, "dilute_top_y_m")[order][mask]
        jb = _j_bed(table)[order][mask] * 1e3        # 转为 mm/s，更易读
        ji_sup = _j_int_supply(table)[order][mask] * 1e3
        jn = _j_net(table)[order][mask] * 1e3
        if not (np.isfinite(jb).any() or np.isfinite(ji_sup).any()):
            continue

        fx = front_x_map.get(float(t), np.nan)

        with plt.rc_context(STRAT_FONT_RC):
            fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.2), sharex=True)

            # # (a) 双层几何包络
            # ax0 = axes[0]
            # ax0.fill_between(xs, y057, y008, color="#c86d51", alpha=0.45, label="Dense layer (0.08–0.57)")
            # if np.isfinite(ydil).any():
            #     ax0.fill_between(xs, y008, ydil, color="#5b8db8", alpha=0.25, label="Dilute layer")
            # ax0.plot(xs, y057, "-", color="#643b11", lw=1.4)
            # ax0.plot(xs, y008, "--", color="#b84a9b", lw=1.4)
            # ax0.set_ylabel(r"$y$ (m)")
            # ax0.set_title(f"(a) Two-layer geometry   |   $t = {t:g}$ s", loc="left")
            # ax0.grid(alpha=0.2)

            # (b) 两个界面对致密层的垂向固相补给通量对比
            ax1 = axes[1]
            ax1.axhline(0.0, color="#333333", lw=0.9)
            ax1.plot(xs, jb, "-", color="#c86d51", lw=1.7,
                     label=rf"Bed exchange $J_{{\mathrm{{bed}}}} = {INTERFACE_ALPHA_LOWER:g}\,e_{{0.57}}$ (+ erosion)")
            ax1.plot(xs, ji_sup, "--", color="#1d3557", lw=1.6,
                     label=rf"Upper exchange $-J_{{\mathrm{{int}}}} = -{INTERFACE_ALPHA_UPPER:g}\,e_{{0.08}}$ (+ settling)")
            ax1.set_ylabel(r"Solid flux ($\mathrm{mm\,s^{-1}}$)")
            ax1.set_title("(b) Vertical solid-flux supply to the sheet-flow layer across both interfaces", loc="left")
            ax1.grid(alpha=0.2)

            # (c) 净垂向固相源项
            ax2 = axes[2]
            ax2.axhline(0.0, color="#333333", lw=0.9)
            ax2.plot(xs, jn, "-", color="#264653", lw=1.6, label=r"Net vertical supply $J_{\mathrm{net}} = J_{\mathrm{bed}} - J_{\mathrm{int}}$")
            ax2.fill_between(xs, 0.0, jn, where=np.isfinite(jn) & (jn >= 0), color="#c86d51", alpha=0.35, interpolate=True)
            ax2.fill_between(xs, 0.0, jn, where=np.isfinite(jn) & (jn < 0), color="#457b9d", alpha=0.35, interpolate=True)
            ax2.set(xlabel=r"Streamwise position $x$ (m)", ylabel=r"$J_{\mathrm{net}}$ ($\mathrm{mm\,s^{-1}}$)", xlim=xlim)
            ax2.set_title("(c) Net vertical solid-flux source into the sheet-flow layer (+ gain, - loss)", loc="left")
            ax2.grid(alpha=0.2)

            front_handle = []
            if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
                for ax in axes:
                    ax.axvline(fx, color="#E70936", ls=":", lw=1.5)
                front_handle = [Line2D([], [], color="#E70936", ls=":", lw=1.5,
                                       label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front")]

            # h0, lb0 = ax0.get_legend_handles_labels()
            # ax0.legend(h0 + front_handle, lb0 + [h.get_label() for h in front_handle],
            #            frameon=False, loc="upper left", ncol=3, fontsize=11.5)
            ax1.legend(frameon=False, loc="upper left", fontsize=11.5)
            ax2.legend(frameon=False, loc="upper left", fontsize=12)

            tag = np.format_float_positional(float(t), trim="-")
            save_plot(fig, f"interface_flux_profiles_t{tag}.png", profile_dir)


def plot_interface_flux_budget_vs_time(tables, times, case_directory, budget_dir):
    """计算并绘制区间积分双界面固相体积通量收支随时间 t 的演化，输出 CSV。
    优先与当前 tables 一致地按 xi in [0, FLUX_BUDGET_BEHIND_MAX_M] 积分（并自动乘以 0.57 与 0.08）。
    """
    records = []
    for t, table in zip(times, tables):
        x = col(table, "x_m")
        order = np.argsort(x, kind="stable")
        x = x[order]
        xi = col(table, "distance_behind_head_m")[order]
        e057 = col(table, "e_m_s_a057")[order]
        e008 = col(table, "e_m_s_a008")[order]

        base_mask = np.isfinite(x) & np.isfinite(xi) & (xi >= 0.0) & (xi <= FLUX_BUDGET_BEHIND_MAX_M)
        e057_pos, e057_neg = integrate_signed_profile(x, e057, base_mask & np.isfinite(e057))
        e008_pos, e008_neg = integrate_signed_profile(x, e008, base_mask & np.isfinite(e008))

        q_bed_erosion = INTERFACE_ALPHA_LOWER * e057_pos      # 床面冲刷补给 (>0)
        q_bed_deposition = INTERFACE_ALPHA_LOWER * e057_neg   # 床面淤积损失 (>0 表示幅值)
        q_bed_net = q_bed_erosion - q_bed_deposition

        q_int_suspension = INTERFACE_ALPHA_UPPER * e008_pos   # 向上扬沙进入稀疏层 (>0 表示幅值)
        q_int_settling = INTERFACE_ALPHA_UPPER * e008_neg     # 上层沉降补给致密层 (>0)
        q_int_net_supply = q_int_settling - q_int_suspension

        q_total_net = q_bed_net + q_int_net_supply
        records.append(dict(
            time_s=float(t),
            behind_max_m=FLUX_BUDGET_BEHIND_MAX_M,
            Q_bed_erosion_m2_s=q_bed_erosion,
            Q_bed_deposition_m2_s=q_bed_deposition,
            Q_bed_net_supply_m2_s=q_bed_net,
            Q_int_settling_m2_s=q_int_settling,
            Q_int_suspension_m2_s=q_int_suspension,
            Q_int_net_supply_m2_s=q_int_net_supply,
            Q_dense_total_net_vertical_m2_s=q_total_net,
        ))

    if not records:
        return
    write_records(budget_dir / "interface_solid_flux_budget.csv", records, list(records[0]))

    tt = np.array([r["time_s"] for r in records], dtype=float)
    scale = 1e4  # 换算为 10^-4 m^2/s（即 cm^2/s），与论文流量单位口径一致
    with plt.rc_context(STRAT_FONT_RC):
        fig, axes = plt.subplots(2, 1, figsize=(7.8,6.2), sharex=True)

        # (a) 四个单项通量幅值对比
        ax0 = axes[0]
        ax0.plot(tt, [r["Q_bed_erosion_m2_s"] * scale for r in records], "o-", color="#c86d51", lw=1.8, ms=4.8,
                 label=r"Bed erosion ($0.57\,E_{\mathrm{up},0.57}$, gain)")
        ax0.plot(tt, [r["Q_bed_deposition_m2_s"] * scale for r in records], "s--", color="#8c4a32", lw=1.5, ms=4.2,
                 label=r"Bed deposition ($0.57\,D_{\mathrm{down},0.57}$, loss)")
        ax0.plot(tt, [r["Q_int_settling_m2_s"] * scale for r in records], "^-", color="#1d3557", lw=1.8, ms=4.8,
                 label=r"Upper settling ($0.08\,D_{\mathrm{down},0.08}$, gain)")
        ax0.plot(tt, [r["Q_int_suspension_m2_s"] * scale for r in records], "d--", color="#5b8db8", lw=1.5, ms=4.2,
                 label=r"Upper suspension ($0.08\,E_{\mathrm{up},0.08}$, loss)")
        ax0.set_ylabel(r"Integrated solid flux ($\mathrm{cm^2\,s^{-1}}$)")
        ax0.set_title(
            rf"(a) Integrated solid-flux components across $\eta_{{0.57}}$ and $\eta_{{0.08}}$ ($\xi \leq {FLUX_BUDGET_BEHIND_MAX_M:g}$ m)",
            loc="left",
        )
        ax0.legend(frameon=False, ncol=2, loc="upper left", fontsize=11)
        ax0.grid(alpha=0.22)

        # (b) 净供沙来源对比：床面净补给 vs. 上层净补给 vs. 总净垂向补给
        ax1 = axes[1]
        ax1.axhline(0.0, color="#333333", lw=1.0)
        q_bed_net = np.array([r["Q_bed_net_supply_m2_s"] * scale for r in records])
        q_int_net = np.array([r["Q_int_net_supply_m2_s"] * scale for r in records])
        q_tot_net = np.array([r["Q_dense_total_net_vertical_m2_s"] * scale for r in records])
        ax1.plot(tt, q_bed_net, "o-", color="#c86d51", lw=1.8, ms=4.8, label=r"Net bed supply ($Q_{\mathrm{bed,net}}$)")
        ax1.plot(tt, q_int_net, "^-", color="#1d3557", lw=1.8, ms=4.8, label=r"Net upper-interface supply ($Q_{\mathrm{int,net}}$)")
        ax1.plot(tt, q_tot_net, "s--", color="#264653", lw=2.0, ms=4.5, label=r"Total net vertical supply ($Q_{\mathrm{bed,net}} + Q_{\mathrm{int,net}}$)")
        ax1.set(xlabel=r"Time $t$ (s)", ylabel=r"Net solid supply ($\mathrm{cm^2\,s^{-1}}$)")
        ax1.set_title("(b) Net vertical solid-flux budget of the sheet-flow layer (+ gain, - loss)", loc="left")
        ax1.legend(frameon=False, loc="upper left", fontsize=11.5)
        ax1.grid(alpha=0.22)

        save_plot(fig, "interface_solid_flux_budget.png", budget_dir)


def _solid_stress_fraction_col(table):
    """计算 alpha_s = 0.08 界面上的颗粒切向剪应力占比 |tau_s| / (|tau_f| + |tau_s|)。"""
    tf = np.abs(col(table, "tau_f_tangent_Pa_a008"))
    ts = np.abs(col(table, "tau_s_tangent_Pa_a008"))
    tot = tf + ts
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(tot) & (tot > 0), ts / tot, np.nan)


def plot_interfacial_stress_partition(tables, times, front_rows, budget_dir):
    """输出 alpha_s = 0.08 界面水相/沙相切向剪应力沿程剖面及颗粒剪应力占比时空热图。"""
    if not any("tau_f_tangent_Pa_a008" in header and "tau_s_tangent_Pa_a008" in header for _, header, _ in tables):
        return

    stress_dir = budget_dir / "interfacial_stress"
    stress_dir.mkdir(parents=True, exist_ok=True)
    distance = np.linspace(0, HEATMAP_DIST_MAX, HEATMAP_NX)

    frac_grid = 100.0 * heatmap_grid_from_func(tables, distance, _solid_stress_fraction_col)
    draw_heatmap_grid(
        frac_grid, distance, times, "solid_stress_fraction_a008_heatmap.png", "PuBuGn",
        r"$|\tau_s| / (|\tau_f| + |\tau_s|)$ (%)",
        r"Solid shear-stress fraction at the $\alpha_s = 0.08$ interface",
        vmin=0.0, vmax=100.0, front_rows=front_rows, directory=stress_dir,
        contour_levels=[50.0],
    )

    selected_times = None if FLUX_PROFILE_TIMES is None else {float(v) for v in FLUX_PROFILE_TIMES}
    front_x_map = _front_x_lookup(tables, times, front_rows)

    for t, table in zip(times, tables):
        if selected_times is not None and float(t) not in selected_times:
            continue
        xlim = _head_window_for_table(table)
        if xlim is None:
            continue
        x = col(table, "x_m")
        order = np.argsort(x, kind="stable")
        x = x[order]
        mask = np.isfinite(x) & (x >= xlim[0]) & (x <= xlim[1])
        if np.count_nonzero(mask) < 2:
            continue
        xs = x[mask]
        tf = np.abs(col(table, "tau_f_tangent_Pa_a008")[order][mask])
        ts = np.abs(col(table, "tau_s_tangent_Pa_a008")[order][mask])
        frac = _solid_stress_fraction_col(table)[order][mask] * 100.0
        if not (np.isfinite(tf).any() or np.isfinite(ts).any()):
            continue

        fx = front_x_map.get(float(t), np.nan)
        with plt.rc_context(STRAT_FONT_RC):
            fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.2), sharex=True)
            axes[0].plot(xs, tf, "-", color="#1d3557", lw=1.7, label=r"$|\tau_{f,t}|$ (fluid)")
            axes[0].plot(xs, ts, "--", color="#c86d51", lw=1.7, label=r"$|\tau_{s,t}|$ (solid)")
            axes[0].set_ylabel(r"Tangential stress (Pa)")
            axes[0].set_title(rf"(a) Tangential shear stresses at $\alpha_s = 0.08$   |   $t = {t:g}$ s", loc="left")
            axes[0].grid(alpha=0.2)

            axes[1].plot(xs, frac, "-", color="#264653", lw=1.7, label=r"$|\tau_{s,t}| / (|\tau_{f,t}| + |\tau_{s,t}|)$")
            axes[1].axhline(50.0, color="#6c757d", ls="--", lw=1.1)
            axes[1].set(xlabel=r"Streamwise position $x$ (m)", ylabel="Solid stress share (%)", xlim=xlim, ylim=(-2, 105))
            axes[1].set_title(r"(b) Relative contribution of solid-phase shear stress", loc="left")
            axes[1].grid(alpha=0.2)

            front_handle = []
            if np.isfinite(fx) and xlim[0] <= fx <= xlim[1]:
                for ax in axes:
                    ax.axvline(fx, color="#E70936", ls=":", lw=1.5)
                front_handle = [Line2D([], [], color="#E70936", ls=":", lw=1.5,
                                       label=rf"{FRONT_EDGE_LEVEL_MM:g} mm front")]
            h0, lb0 = axes[0].get_legend_handles_labels()
            axes[0].legend(h0 + front_handle, lb0 + [h.get_label() for h in front_handle],
                           frameon=False, loc="upper left", ncol=3, fontsize=11.5)
            axes[1].legend(frameon=False, loc="upper left", fontsize=12)

            tag = np.format_float_positional(float(t), trim="-")
            save_plot(fig, f"interfacial_stress_t{tag}.png", stress_dir)


def export_interface_budget_analysis(tables, times, case_directory, front_rows=None):
    """输出双界面固相通量收支时空热图、沿程剖面、时序收支及界面水沙剪应力分配。"""
    if not any("e_m_s_a057" in header and "e_m_s_a008" in header for _, header, _ in tables):
        print("提示：输入 CSV 中缺少 e_m_s_a057 / e_m_s_a008，跳过双界面固相通量收支分析。")
        return

    budget_dir = Path(case_directory) / "band_front" / "interface_budget"
    budget_dir.mkdir(parents=True, exist_ok=True)
    distance = np.linspace(0, HEATMAP_DIST_MAX, HEATMAP_NX)

    # 1. 双界面固相通量与净源项时空热图（单位 mm/s，对称发散色标）
    jb_grid = 1e3 * heatmap_grid_from_func(tables, distance, _j_bed)
    ji_grid = 1e3 * heatmap_grid_from_func(tables, distance, _j_int_supply)
    jn_grid = 1e3 * heatmap_grid_from_func(tables, distance, _j_net)

    vmax_mm = None if FLUX_HEATMAP_VMAX is None else FLUX_HEATMAP_VMAX * 1e3
    draw_heatmap_grid(
        jb_grid, distance, times, "J_bed_solid_flux_heatmap.png", "RdBu_r",
        r"$J_{\mathrm{bed}} = 0.57\,e_{0.57}$ ($\mathrm{mm\,s^{-1}}$)",
        r"Bed-interface solid flux $J_{\mathrm{bed}}$ (+ erosion into sheet flow, - deposition)",
        vmax=vmax_mm, symmetric=True, robust_percentile=98,
        front_rows=front_rows, directory=budget_dir,
    )
    draw_heatmap_grid(
        ji_grid, distance, times, "J_int_supply_heatmap.png", "RdBu_r",
        r"$-J_{\mathrm{int}} = -0.08\,e_{0.08}$ ($\mathrm{mm\,s^{-1}}$)",
        r"Upper-interface solid flux $-J_{\mathrm{int}}$ (+ settling into sheet flow, - suspension)",
        vmax=vmax_mm, symmetric=True, robust_percentile=98,
        front_rows=front_rows, directory=budget_dir,
    )
    draw_heatmap_grid(
        jn_grid, distance, times, "J_net_vertical_supply_heatmap.png", "RdBu_r",
        r"$J_{\mathrm{net}} = 0.57\,e_{0.57} - 0.08\,e_{0.08}$ ($\mathrm{mm\,s^{-1}}$)",
        r"Net vertical solid-flux source into sheet-flow layer (+ gain, - loss)",
        vmax=vmax_mm, symmetric=True, robust_percentile=98,
        front_rows=front_rows, directory=budget_dir,
    )

    # 2. 逐时刻沿程剖面
    plot_interface_flux_profiles(tables, times, front_rows, budget_dir)

    # 3. 沿程积分固相通量收支时序图与 CSV
    plot_interface_flux_budget_vs_time(tables, times, case_directory, budget_dir)

    # 4. alpha_s = 0.08 界面水/沙剪应力分配
    if EXPORT_STRESS_PARTITION:
        plot_interfacial_stress_partition(tables, times, front_rows, budget_dir)

    print(f"双界面固相通量收支分析完成: {budget_dir}")


# ==============================================================================
# 主入口
# ==============================================================================

def _quick_front_rows(tables, times):
    """不读取 OpenFOAM 原始场，仅基于 CSV 快速定位零速带厚前缘用于叠加。"""
    front_rows = []
    for t, table in zip(times, tables):
        xi, delta = front_profile(table, BAND_COLUMN)
        for level in FRONT_LEVELS_MM:
            front_rows.append(dict(time_s=t, **find_band_front(xi, delta, level)))
    return front_rows


def main():
    global output_dir, TIME_MIN, TIME_MAX
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", help="覆盖顶部 output_dir（含 e_comparison_t*.csv 的目录）")
    parser.add_argument("--time-min", type=float)
    parser.add_argument("--time-max", type=float)
    parser.add_argument("--stratification-only", action="store_true",
                        help="跳过原始流场图和速度采样，仅基于 CSV 运行分层 + 浓度结构 + 双界面通量收支绘图")
    parser.add_argument("--budget-only", action="store_true",
                        help="仅基于 CSV 快速运行新增的浓度/厚度结构与双界面固相通量收支模块")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--foam-case", help="重构后的 OpenFOAM 算例目录，用于两相速度采样和流场图")
    source_group.add_argument("--csv-only", action="store_true", help="只读取 CSV，跳过两相原始速度场")
    parser.add_argument("--foam-time-offset", type=float, help="实际场时间减 CSV 显示时间，单位 s")
    parser.add_argument("--solid-field", default="U.a", help="沙相速度场名称，默认 U.a")
    parser.add_argument("--water-field", default="U.b", help="水相速度场名称，默认 U.b")
    parser.add_argument("--vorticity-phase", choices=("solid", "water", "both"), default=VORTICITY_PHASE,
                        help="涡量图显示的相，默认 solid")
    parser.add_argument("--solid-vorticity-field", default=SOLID_VORTICITY_FIELD, help="沙相涡量场文件名")
    parser.add_argument("--water-vorticity-field", default=WATER_VORTICITY_FIELD, help="水相涡量场文件名")
    parser.add_argument("--no-flow-maps", action="store_true", help="跳过逐时刻流场图")
    parser.add_argument("--flow-y-limits", nargs=2, type=float, metavar=("YMIN", "YMAX"),
                        help="流场图的网格 y 坐标范围 (m)")
    parser.add_argument("--front-max-dt", type=float, help="允许差分的最大时间间隔 (s)")
    args = parser.parse_args()

    if args.csv_only and args.foam_time_offset is not None:
        parser.error("--csv-only 与 --foam-time-offset 不能同时使用")
    if args.flow_y_limits is not None:
        ymin, ymax = args.flow_y_limits
        if not (np.isfinite([ymin, ymax]).all() and ymin < ymax):
            parser.error("--flow-y-limits 需要两个递增的有限 y 坐标（m）")

    if args.input_dir:
        output_dir = args.input_dir
    if args.time_min is not None:
        TIME_MIN = args.time_min
    if args.time_max is not None:
        TIME_MAX = args.time_max
    if TIME_MIN > TIME_MAX:
        raise SystemExit("TIME_MIN 不能大于 TIME_MAX")

    tables, times = load_tables(output_dir, TIME_MIN, TIME_MAX)
    if not tables:
        raise SystemExit(f"{output_dir} 里没有 {TIME_MIN:g}-{TIME_MAX:g} s 的 {CSV_PATTERN}")

    if args.budget_only:
        front_rows = _quick_front_rows(tables, times)
        export_concentration_structure_analysis(tables, times, output_dir, front_rows=front_rows)
        export_interface_budget_analysis(tables, times, output_dir, front_rows=front_rows)
        return

    if args.stratification_only:
        front_rows = _quick_front_rows(tables, times)
        export_stratification_analysis(tables, times, output_dir, front_rows=front_rows)
        export_concentration_structure_analysis(tables, times, output_dir, front_rows=front_rows)
        export_interface_budget_analysis(tables, times, output_dir, front_rows=front_rows)
        return

    front_options = dict(
        foam_case=args.foam_case or FRONT_FOAM_CASE,
        csv_only=args.csv_only,
        foam_time_offset=args.foam_time_offset,
        solid_field=args.solid_field,
        water_field=args.water_field,
        front_max_dt=args.front_max_dt,
        flow_maps=not args.no_flow_maps,
        flow_y_limits=args.flow_y_limits,
        vorticity_phase=args.vorticity_phase,
        solid_vorticity_field=args.solid_vorticity_field,
        water_vorticity_field=args.water_vorticity_field,
    )
    front_rows = export_band_front(tables, times, output_dir, **front_options)
    export_stratification_analysis(tables, times, output_dir, front_rows=front_rows)
    export_concentration_structure_analysis(tables, times, output_dir, front_rows=front_rows)
    export_interface_budget_analysis(tables, times, output_dir, front_rows=front_rows)


if __name__ == "__main__":
    main()