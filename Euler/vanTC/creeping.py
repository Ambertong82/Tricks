#!/usr/bin/env python3
"""从 OpenFOAM 原始场提取头后 0.20 m 处的竖向原始网格剖面（A 图），
并同步计算头后沿程片流层与致密床蠕变层厚度分解（B 图）。

仿照 station_sheet_front_flow.py 的 fluidfoam 列网格读取与时间映射逻辑：
- 默认提取 26 s (x = 2.5375 m) 与 34 s (x = 4.0225 m)，也可用 --times 24 26 32 34 扩展
- A 图：每条竖向剖面从略高于 alpha_s = 0.08 的位置一直取到计算域底部（完整保留 u_zero 以下原始网格点），
  以 b = eta_057 - y 对齐绘制 U_{s,parallel}(b) 与 alpha_s(b)，标注 5/10/20 mm 与 u_zero
- B 图：在头后 xi in [0, xi_max]（默认 0–1.0 m）区间内，绘制上层片流厚 h_{0.08->0.57}(xi)
  与下层致密床蠕变厚 h_{0.57->u_zero}(xi) 的双联沿程曲线，并标出 xi = 0.20 m 剖面站位及对应蠕变层厚
- u_zero 位置及其速度默认由原始场 alpha.a / U.a 直接计算（复用 relative_vel.py 的
  zero_velocity_band_bounds），每个时刻仅读一次原始场并复用至 A 图与 B 图；
  也可用 --creep-source csv 直接从 42 列 CSV 的 band_zero_vel_lower_m 读取 B 图下界

输出文件（默认写入 <csv-dir>/vertical_creep_profiles/）：
- vertical_profile_t<t>_x<x>.csv          : 各时刻竖向原始网格剖面数据
- along_stream_thickness_t<t>.csv         : 各时刻头后沿程片流/蠕变厚度数据（B 图数据）
- aligned_creep_profiles_xi<xi>m.png      : 单独 A 图（U_{s,parallel}(b) + alpha_s(b)）
- along_stream_thickness_split_xi0-<xmax>m.png : 单独 B 图（片流厚 + 蠕变厚沿程分解）
- combined_creep_A_and_B_xi<xi>m.png      : A + B 合并对照图

运行示例：
  python3 extract_plot_creep_profiles.py --csv-dir /path/to/csv --foam-case /path/to/case
  python3 extract_plot_creep_profiles.py --csv-dir /path/to/csv --times 24 26 32 34 --dist-behind-head 0.20
  python3 extract_plot_creep_profiles.py --csv-dir /path/to/csv --times 24 26 32 34 --xi-max 1.0 --sheet-ymax 36
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from relative_vel import alpha_low as ZERO_BAND_ALPHA_LOW
from relative_vel import zero_velocity_tol as ZERO_VEL_TOL
from relative_vel import zero_velocity_band_bounds


DEFAULT_CSV_DIR = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3116"
SOLID_VEL_FIELD = "U.a"
ALPHA_FIELD = "alpha.a"
ABOVE_A008_M = 0.006   # 剖面顶端高于 eta_0.08 的余量 (6 mm)
DEFAULT_XI_MAX_M = 1.0  # B 图头后沿程范围 (m)
DEFAULT_SHEET_YMAX_MM = 36.0  # B 图上子图默认纵轴上限 (mm)，设为 <=0 时自动缩放


def read_csv_dict(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"空 CSV: {path}")
    return rows


def _to_float_array(rows, key):
    out = np.full(len(rows), np.nan, dtype=float)
    if key not in rows[0]:
        return out
    for i, r in enumerate(rows):
        val = r.get(key, "")
        if val not in ("", None):
            try:
                out[i] = float(val)
            except ValueError:
                out[i] = np.nan
    return out


def get_station_and_series_from_csv(csv_dir, t_display, dist_behind_head=0.20, explicit_x=None):
    """从 e_comparison_t<t>.csv 读取对应站位参数及全段沿程界面序列。"""
    tag = f"{t_display:g}"
    path = Path(csv_dir) / f"e_comparison_t{tag}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 CSV: {path}")
    rows = read_csv_dict(path)
    x = _to_float_array(rows, "x_m")
    order = np.argsort(x, kind="stable")
    x = x[order]
    rows = [rows[i] for i in order]

    dist = _to_float_array(rows, "distance_behind_head_m")
    eta08 = _to_float_array(rows, "eta_m_a008")
    eta57 = _to_float_array(rows, "eta_m_a057")
    band_thk = _to_float_array(rows, "band_thickness_m")
    if not np.isfinite(band_thk).any():
        band_thk = eta08 - eta57
    y_uzero_csv = _to_float_array(rows, "band_zero_vel_lower_m")

    # 仅在有效区间计算 eta_057 局部床坡
    eta57_x = np.full_like(eta57, np.nan)
    valid57 = np.isfinite(x) & np.isfinite(eta57)
    if np.count_nonzero(valid57) >= 2:
        eta57_x[valid57] = np.gradient(eta57[valid57], x[valid57])

    if explicit_x is not None:
        idx = int(np.nanargmin(np.abs(x - explicit_x)))
    else:
        idx = int(np.nanargmin(np.abs(dist - dist_behind_head)))
    r = rows[idx]
    station = dict(
        t_display=float(t_display),
        x_m=float(x[idx]),
        dist_m=float(dist[idx]),
        head_x_m=float(r["head_x_m"]),
        eta_008_m=float(eta08[idx]),
        eta_057_m=float(eta57[idx]),
        eta_057_x=float(eta57_x[idx]) if np.isfinite(eta57_x[idx]) else 0.0,
    )
    series = dict(
        x_m=x,
        dist_m=dist,
        eta_008_m=eta08,
        eta_057_m=eta57,
        band_thickness_m=band_thk,
        y_uzero_csv_m=y_uzero_csv,
    )
    return station, series


def resolve_foam_case_and_time(csv_dir, foam_case, t_display, time_offset):
    csv_dir = Path(csv_dir).resolve()
    meta_path = csv_dir / "two_surfaces_parameters.json"
    params = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.is_file() else {}
    if foam_case is None:
        recorded = params.get("case")
        if recorded:
            foam_case = csv_dir / Path(recorded).expanduser()
        else:
            raise ValueError("未指定 --foam-case，且 two_surfaces_parameters.json 中无 case 路径")
    foam_case = Path(foam_case).expanduser().resolve()

    if time_offset is not None:
        t_field = t_display + time_offset
    elif "time_offset_s" in params:
        t_field = t_display + float(params["time_offset_s"])
    else:
        t_field = t_display
    return foam_case, t_field


class ColumnMeshReader:
    """读取静止二维 x-y OpenFOAM 网格，按原始网格列完整提取竖向剖面。"""

    def __init__(self, case_path):
        from fluidfoam import readmesh, readscalar, readvector
        self.path = Path(case_path)
        self.readscalar = readscalar
        self.readvector = readvector
        self.times = []
        for entry in self.path.iterdir():
            if entry.is_dir():
                try:
                    val = float(entry.name)
                except ValueError:
                    continue
                if np.isfinite(val):
                    self.times.append((val, entry.name))
        if not self.times:
            raise ValueError(f"未找到数值时间目录: {self.path}")

        x, y, z = (np.asarray(v, dtype=float).ravel() for v in readmesh(str(self.path)))
        order = np.argsort(x, kind="stable")
        breaks = np.flatnonzero(np.diff(x[order]) > 1e-9) + 1
        self.columns = []
        self.x_centres = []
        for ids in np.split(order, breaks):
            ids = ids[np.argsort(y[ids])]
            self.columns.append((y[ids], ids))
            self.x_centres.append(float(np.mean(x[ids])))
        self.x_centres = np.asarray(self.x_centres, dtype=float)
        self.n_cells = len(x)

    def find_time_dir(self, t_field):
        matches = [name for val, name in self.times if abs(val - t_field) <= 1e-6]
        if len(matches) != 1:
            closest = min(self.times, key=lambda item: abs(item[0] - t_field))
            raise ValueError(f"找不到场时间 {t_field:g} s（最近保存目录为 {closest[1]}），请核对 --foam-time-offset")
        return matches[0]

    def load_frame(self, t_field, solid_field=SOLID_VEL_FIELD, alpha_field=ALPHA_FIELD):
        """单次读取某一时刻的 (alpha.a, U.a_x, U.a_y)，供 A 图与 B 图共用。"""
        t_name = self.find_time_dir(t_field)
        u_raw = np.asarray(self.readvector(str(self.path), t_name, solid_field), dtype=float)
        if u_raw.shape == (3, self.n_cells):
            ux_all, uy_all = u_raw[0], u_raw[1]
        else:
            ux_all, uy_all = u_raw[:, 0], u_raw[:, 1]
        a_all = np.asarray(self.readscalar(str(self.path), t_name, alpha_field), dtype=float).ravel()
        return a_all, ux_all, uy_all

    def extract_column_from_frame(self, frame, x_target):
        """从已加载帧在 x_target 处提取从域底到域顶的完整原始网格列。"""
        a_all, ux_all, uy_all = frame
        j = int(np.argmin(np.abs(self.x_centres - x_target)))
        if abs(self.x_centres[j] - x_target) <= 1e-6:
            y_col, ids = self.columns[j]
            return y_col.copy(), a_all[ids].copy(), ux_all[ids].copy(), uy_all[ids].copy(), self.x_centres[j]

        j_right = int(np.searchsorted(self.x_centres, x_target))
        j_left = max(0, j_right - 1)
        j_right = min(len(self.x_centres) - 1, j_right)
        if j_left == j_right:
            y_col, ids = self.columns[j_left]
            return y_col.copy(), a_all[ids].copy(), ux_all[ids].copy(), uy_all[ids].copy(), self.x_centres[j_left]

        w = (x_target - self.x_centres[j_left]) / (self.x_centres[j_right] - self.x_centres[j_left])
        y_l, ids_l = self.columns[j_left]
        y_r, ids_r = self.columns[j_right]
        a_col = (1.0 - w) * a_all[ids_l] + w * np.interp(y_l, y_r, a_all[ids_r])
        ux_col = (1.0 - w) * ux_all[ids_l] + w * np.interp(y_l, y_r, ux_all[ids_r])
        uy_col = (1.0 - w) * uy_all[ids_l] + w * np.interp(y_l, y_r, uy_all[ids_r])
        return y_l.copy(), a_col, ux_col, uy_col, x_target

    def extract_column(self, t_field, x_target, solid_field=SOLID_VEL_FIELD, alpha_field=ALPHA_FIELD):
        frame = self.load_frame(t_field, solid_field=solid_field, alpha_field=alpha_field)
        return self.extract_column_from_frame(frame, x_target)


def compute_along_stream_thickness(series, frame, reader, xi_max, creep_source="foam"):
    """计算头后 xi in [0, xi_max] 范围内的片流层厚 h_{0.08->0.57} 与蠕变层厚 h_{0.57->u_zero}。"""
    dist = series["dist_m"]
    mask = np.isfinite(dist) & (dist >= 0.0) & (dist <= xi_max) & np.isfinite(series["x_m"])
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(dist[idx], kind="stable")]

    x_sel = series["x_m"][order]
    xi_sel = dist[order]
    eta08_sel = series["eta_008_m"][order]
    eta57_sel = series["eta_057_m"][order]
    h_sheet_mm = series["band_thickness_m"][order] * 1000.0

    if creep_source == "csv":
        y_zero_sel = series["y_uzero_csv_m"][order]
        if not np.isfinite(y_zero_sel).any():
            raise ValueError("CSV 中缺少 band_zero_vel_lower_m 列，请改用 --creep-source foam 从原始场计算")
    else:
        y_zero_sel = np.full(len(order), np.nan, dtype=float)
        for k, x_pos in enumerate(x_sel):
            y_col, a_col, ux_col, uy_col, _ = reader.extract_column_from_frame(frame, x_pos)
            y_z, _, _, _ = zero_velocity_band_bounds(
                y_col, a_col, ux_col, uy_col, ZERO_BAND_ALPHA_LOW, ZERO_VEL_TOL
            )
            y_zero_sel[k] = y_z

    h_creep_mm = (eta57_sel - y_zero_sel) * 1000.0
    h_total_mm = (eta08_sel - y_zero_sel) * 1000.0
    return dict(
        x_m=x_sel,
        xi_m=xi_sel,
        eta_008_m=eta08_sel,
        eta_057_m=eta57_sel,
        y_uzero_m=y_zero_sel,
        h_sheet_mm=h_sheet_mm,
        h_creep_mm=h_creep_mm,
        h_total_mm=h_total_mm,
    )


def get_curve_styles(times):
    """按时刻数分配颜色与线型：4 时刻（如 24,26,32,34）时突出 26/34 s；其余按清晰配色绘制。"""
    n = len(times)
    if n == 4 and set(int(round(t)) for t in times) == {24, 26, 32, 34}:
        return {
            24: ("#5dade2", "--", 1.4),
            26: ("#1f77b4", "-", 2.1),
            32: ("#f39c12", "--", 1.4),
            34: ("#c0392b", "-", 2.1),
        }
    palette = ["#1f77b4", "#c0392b", "#2e7d32", "#f39c12", "#8e44ad", "#16a085"]
    return {t: (palette[i % len(palette)], "-", 2.0) for i, t in enumerate(times)}


def draw_panel_a_velocity(ax_u, profiles, dist_behind_head, style_map):
    """在 ax_u 上绘制以 b = eta_057 - y 对齐的 U_{s,parallel}(b) 原始网格剖面（A 图）。"""
    ax_u.axhline(0.0, color="#5d4037", lw=1.3, ls="-", label=r"$\alpha_s=0.57$ ($b=0$)")
    for d_ref in (5.0, 10.0, 20.0):
        ax_u.axhline(d_ref, color="gray", lw=0.8, ls=":")

    # 收集 u_zero 标注，按深度排序避免文字重叠
    uzero_notes = []
    for st, b_mm, _, u_par_cm, _, b_zero, u_zero_par in profiles:
        t_key = int(round(st["t_display"])) if int(round(st["t_display"])) in style_map else st["t_display"]
        colr, ls, lw = style_map[t_key]
        lbl = f"$t={st['t_display']:g}\\,$s ($x={st['x_m']:.4f}\\,$m)"
        ax_u.plot(u_par_cm, b_mm, linestyle=ls, marker="o", color=colr, lw=lw, ms=2.8, label=lbl)
        if np.isfinite(b_zero):
            ax_u.scatter([u_zero_par], [b_zero], color=colr, marker="v", s=80, edgecolor="black", zorder=7)
            uzero_notes.append((b_zero, u_zero_par, st["t_display"], colr))

    uzero_notes.sort(key=lambda item: item[0])
    last_y = -1e9
    for b_zero, u_zero_par, t_disp, colr in uzero_notes:
        text_y = b_zero - 0.5
        if text_y - last_y < 3.5:
            text_y = last_y + 3.5
        last_y = text_y
        ax_u.annotate(
            f"{t_disp:g}s $u_{{\\mathrm{{zero}}}}$ ({b_zero:.1f} mm)",
            xy=(u_zero_par, b_zero),
            xytext=(u_zero_par + 3.5, text_y),
            fontsize=8.2, color=colr, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=colr, lw=0.9),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=colr, alpha=0.9, lw=0.6),
        )

    ax_u.invert_yaxis()
    ax_u.set_xlabel(r"Bed-parallel solid velocity $U_{s,\parallel}$ (cm/s)")
    ax_u.set_ylabel(r"Depth below $\alpha_s=0.57$: $b = \eta_{0.57} - y$ (mm)")
    ax_u.set_title(rf"A. Aligned Vertical Creep Profiles ($\xi = {dist_behind_head:g}\,$m behind head)",
                   fontweight="bold")
    ax_u.grid(True, alpha=0.25)
    ax_u.legend(loc="lower right", fontsize=8.3, framealpha=0.92)


def draw_panel_b_thickness(ax_s, ax_c, tracks, dist_behind_head, xi_max, style_map,
                           sheet_ymax=DEFAULT_SHEET_YMAX_MM, creep_ymax=None, creep_source="foam"):
    """在 (ax_s, ax_c) 上绘制头后沿程片流厚与蠕变厚双联对比图（B 图）。"""
    at_station_creep = []
    max_sheet_all, max_creep_all = 0.0, 0.0

    for st, tr in tracks:
        t_disp = st["t_display"]
        t_key = int(round(t_disp)) if int(round(t_disp)) in style_map else t_disp
        colr, ls, lw = style_map[t_key]
        xi = tr["xi_m"]
        hs = tr["h_sheet_mm"]
        hc = tr["h_creep_mm"]

        ax_s.plot(xi, hs, color=colr, lw=lw, ls=ls, label=f"$t={t_disp:g}\\,$s")
        ax_c.plot(xi, hc, color=colr, lw=lw, ls=ls, label=f"$t={t_disp:g}\\,$s")

        if np.isfinite(hs).any():
            max_sheet_all = max(max_sheet_all, float(np.nanmax(hs)))
        if np.isfinite(hc).any():
            max_creep_all = max(max_creep_all, float(np.nanmax(hc)))

        # 在 xi = dist_behind_head 处标记蠕变层厚度
        valid_c = np.isfinite(xi) & np.isfinite(hc)
        if np.count_nonzero(valid_c) >= 2 and xi[valid_c][0] <= dist_behind_head <= xi[valid_c][-1]:
            hc_at = float(np.interp(dist_behind_head, xi[valid_c], hc[valid_c]))
            at_station_creep.append((hc_at, t_disp, colr))

    for ax_sub in (ax_s, ax_c):
        ax_sub.axvline(dist_behind_head, color="#2c3e50", ls="-.", lw=1.2, alpha=0.85)
        ax_sub.grid(True, alpha=0.28)

    s_top = sheet_ymax if (sheet_ymax is not None and sheet_ymax > 0) else max(10.0, max_sheet_all * 1.12)
    c_top = creep_ymax if (creep_ymax is not None and creep_ymax > 0) else max(10.0, max_creep_all * 1.15)

    ax_s.set_ylim(-1.0, s_top)
    ax_s.text(dist_behind_head + 0.015 * xi_max, s_top * 0.84,
              rf"Profile station $\xi = {dist_behind_head:g}\,$m",
              fontsize=8.4, color="#2c3e50", fontweight="bold")
    ax_s.set_ylabel(r"Sheet-flow $h_{0.08\to 0.57}$ (mm)")
    src_note = "OpenFOAM raw field" if creep_source == "foam" else "CSV"
    ax_s.set_title(f"B. Along-Stream Thickness Split ({src_note})", fontweight="bold")
    ax_s.legend(loc="upper right", ncol=2 if len(tracks) >= 3 else 1, fontsize=8.4, framealpha=0.92)
    plt.setp(ax_s.get_xticklabels(), visible=False)

    # 标注剖面站位处的蠕变层厚度（按值排序上下错开）
    at_station_creep.sort(key=lambda item: item[0])
    n_pts = len(at_station_creep)
    for k, (hc_at, t_disp, colr) in enumerate(at_station_creep):
        ax_c.scatter([dist_behind_head], [hc_at], color=colr, s=44, zorder=6)
        # 最小和最大（或全部 <= 2 条曲线时）标注，避免多条曲线挤在一起
        if n_pts <= 2 or k in (0, n_pts - 1):
            y_txt = max(3.0, hc_at - 0.20 * c_top) if k == 0 else min(c_top * 0.88, hc_at + 0.16 * c_top)
            ax_c.annotate(
                f"{t_disp:g} s: {hc_at:.1f} mm",
                xy=(dist_behind_head, hc_at),
                xytext=(dist_behind_head + 0.065 * xi_max, y_txt),
                fontsize=8.1, color=colr, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=colr, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colr, alpha=0.92, lw=0.6),
            )

    ax_c.set_xlim(0.0, xi_max)
    ax_c.set_ylim(0.0, c_top)
    ax_c.set_ylabel(r"Creep layer $h_{0.57\to u_{\mathrm{zero}}}$ (mm)")
    ax_c.set_xlabel(r"Distance behind head $\xi$ (m)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv-dir", default=DEFAULT_CSV_DIR, help="包含 e_comparison_t*.csv 的目录")
    parser.add_argument("--foam-case", help="重构后的 OpenFOAM 算例目录（含 constant/polyMesh）")
    parser.add_argument("--foam-time-offset", type=float, help="原始场时间减 CSV 显示时间 (s)")
    parser.add_argument("--times", nargs="+", type=float, default=[26.0, 34.0], help="对比时刻列表，默认 26 34")
    parser.add_argument("--dist-behind-head", type=float, default=0.20, help="A 图竖向剖面距头部后方距离 (m)，默认 0.20")
    parser.add_argument("--above-008-mm", type=float, default=ABOVE_A008_M * 1000.0, help="A 图高出 0.08 面的保留高度 (mm)")
    parser.add_argument("--xi-max", type=float, default=DEFAULT_XI_MAX_M, help="B 图头后沿程显示上限 (m)，默认 1.0")
    parser.add_argument("--sheet-ymax", type=float, default=DEFAULT_SHEET_YMAX_MM,
                        help="B 图上子图（片流厚）纵轴上限 (mm)，默认 36；设为 0 自动缩放")
    parser.add_argument("--creep-ymax", type=float, default=None, help="B 图下子图（蠕变厚）纵轴上限 (mm)，默认自动")
    parser.add_argument("--creep-source", choices=("foam", "csv"), default="foam",
                        help="B 图 u_zero 来源：foam=用原始场 zero_velocity_band_bounds 计算（默认）；csv=读 band_zero_vel_lower_m")
    parser.add_argument("--out-dir", help="输出目录，默认为 <csv-dir>/vertical_creep_profiles")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.csv_dir) / "vertical_creep_profiles"
    out_dir.mkdir(parents=True, exist_ok=True)

    foam_case, _ = resolve_foam_case_and_time(args.csv_dir, args.foam_case, args.times[0], args.foam_time_offset)
    reader = ColumnMeshReader(foam_case)
    style_map = get_curve_styles(args.times)

    profiles = []
    tracks = []
    for t in args.times:
        st, series = get_station_and_series_from_csv(args.csv_dir, t, dist_behind_head=args.dist_behind_head)
        _, t_field = resolve_foam_case_and_time(args.csv_dir, foam_case, t, args.foam_time_offset)

        # 单次加载当前时刻的原始场，供 A 图竖向剖面与 B 图沿程厚度共用
        frame = reader.load_frame(t_field)

        # ---- A 图：提取单站竖向原始网格剖面 ----
        y, alpha, ux, uy, x_used = reader.extract_column_from_frame(frame, st["x_m"])
        y_zero, _, ux_zero, uy_zero = zero_velocity_band_bounds(
            y, alpha, ux, uy, ZERO_BAND_ALPHA_LOW, ZERO_VEL_TOL
        )

        keep = y <= st["eta_008_m"] + args.above_008_mm / 1000.0
        y, alpha, ux, uy = y[keep], alpha[keep], ux[keep], uy[keep]

        m = st["eta_057_x"]
        u_par = (ux + m * uy) / np.hypot(1.0, m)
        speed = np.hypot(ux, uy)
        b_mm = (st["eta_057_m"] - y) * 1000.0

        order_b = np.argsort(b_mm)
        csv_out = out_dir / f"vertical_profile_t{t:g}_x{st['x_m']:.4f}.csv"
        with open(csv_out, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["y_m", "b_depth_below_057_mm", "alpha_s", "U_s_x_m_s", "U_s_y_m_s", "U_s_parallel_m_s", "U_s_speed_m_s"])
            for k in order_b:
                writer.writerow([f"{y[k]:.8g}", f"{b_mm[k]:.6f}", f"{alpha[k]:.6g}",
                                 f"{ux[k]:.8g}", f"{uy[k]:.8g}", f"{u_par[k]:.8g}", f"{speed[k]:.8g}"])
        print(f"已导出竖向剖面 ({len(order_b)} 层网格): {csv_out}")

        u_at_refs = np.interp([5.0, 10.0, 20.0], b_mm[order_b], u_par[order_b] * 100.0)
        print(f"  t={t:g}s (x={x_used:.4f}m): U_s,par @ b=5/10/20 mm = {u_at_refs[0]:.2f} / {u_at_refs[1]:.2f} / {u_at_refs[2]:.2f} cm/s")

        b_zero_mm = (st["eta_057_m"] - y_zero) * 1000.0
        u_zero_par_cm = (ux_zero + m * uy_zero) / np.hypot(1.0, m) * 100.0
        if np.isfinite(b_zero_mm):
            print(f"    u_zero: y={y_zero:.6f} m, b={b_zero_mm:.2f} mm, |U.a|={np.hypot(ux_zero, uy_zero):.3e} m/s")

        profiles.append((st, b_mm[order_b], alpha[order_b], u_par[order_b] * 100.0,
                         speed[order_b] * 100.0, b_zero_mm, u_zero_par_cm))

        # ---- B 图：计算头后沿程片流层与蠕变层厚度 ----
        track = compute_along_stream_thickness(series, frame, reader, args.xi_max, creep_source=args.creep_source)
        b_csv_out = out_dir / f"along_stream_thickness_t{t:g}.csv"
        with open(b_csv_out, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x_m", "distance_behind_head_m", "eta_008_m", "eta_057_m",
                             "y_uzero_m", "h_sheet_mm", "h_creep_mm", "h_total_zero_vel_mm"])
            for k in range(len(track["x_m"])):
                writer.writerow([f"{track['x_m'][k]:.6f}", f"{track['xi_m'][k]:.6f}",
                                 f"{track['eta_008_m'][k]:.8g}", f"{track['eta_057_m'][k]:.8g}",
                                 f"{track['y_uzero_m'][k]:.8g}", f"{track['h_sheet_mm'][k]:.4f}",
                                 f"{track['h_creep_mm'][k]:.4f}", f"{track['h_total_mm'][k]:.4f}"])
        print(f"已导出沿程厚度 ({len(track['x_m'])} 站位): {b_csv_out}")
        tracks.append((st, track))

    # ---- 图 1：单独 A 图（U_{s,parallel}(b) + alpha_s(b)）----
    fig_a, (ax_u, ax_a) = plt.subplots(
        1, 2, figsize=(11.5, 6.8), sharey=True, gridspec_kw={"width_ratios": [1.5, 1.0]}
    )
    draw_panel_a_velocity(ax_u, profiles, args.dist_behind_head, style_map)
    for st, b_mm, alpha, _, _, _, _ in profiles:
        t_key = int(round(st["t_display"])) if int(round(st["t_display"])) in style_map else st["t_display"]
        colr, ls, lw = style_map[t_key]
        ax_a.plot(alpha, b_mm, linestyle=ls, marker="o", color=colr, lw=lw, ms=2.8,
                  label=f"$t={st['t_display']:g}\\,$s")
    ax_a.axhline(0.0, color="#5d4037", lw=1.3, ls="-")
    for d_ref in (5.0, 10.0, 20.0):
        ax_a.axhline(d_ref, color="gray", lw=0.8, ls=":")
    ax_a.axvline(0.08, color="#0e7c7b", ls="--", lw=1.1, label=r"$\alpha_s=0.08$")
    ax_a.axvline(0.57, color="#5d4037", ls="--", lw=1.1, label=r"$\alpha_s=0.57$")
    ax_a.set_xlabel(r"Solid volume fraction $\alpha_s$")
    ax_a.set_title(r"Concentration Profile $\alpha_s(b)$", fontweight="bold")
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    png_a = out_dir / f"aligned_creep_profiles_xi{args.dist_behind_head:g}m.png"
    fig_a.savefig(png_a, dpi=180, bbox_inches="tight")
    plt.close(fig_a)
    print(f"A 图已保存: {png_a}")

    # ---- 图 2：单独 B 图（片流厚 + 蠕变厚沿程分解）----
    fig_b, (ax_bs, ax_bc) = plt.subplots(2, 1, figsize=(9.2, 6.8), sharex=True, gridspec_kw={"hspace": 0.12})
    draw_panel_b_thickness(
        ax_bs, ax_bc, tracks, args.dist_behind_head, args.xi_max, style_map,
        sheet_ymax=args.sheet_ymax, creep_ymax=args.creep_ymax, creep_source=args.creep_source
    )
    png_b = out_dir / f"along_stream_thickness_split_xi0-{args.xi_max:g}m.png"
    fig_b.savefig(png_b, dpi=180, bbox_inches="tight")
    plt.close(fig_b)
    print(f"B 图已保存: {png_b}")

    # ---- 图 3：A + B 合并对照图 ----
    fig_ab = plt.figure(figsize=(14.4, 6.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.18], wspace=0.22)
    ax_ab_u = fig_ab.add_subplot(gs[0, 0])
    inner_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.12)
    ax_ab_s = fig_ab.add_subplot(inner_b[0])
    ax_ab_c = fig_ab.add_subplot(inner_b[1], sharex=ax_ab_s)

    draw_panel_a_velocity(ax_ab_u, profiles, args.dist_behind_head, style_map)
    draw_panel_b_thickness(
        ax_ab_s, ax_ab_c, tracks, args.dist_behind_head, args.xi_max, style_map,
        sheet_ymax=args.sheet_ymax, creep_ymax=args.creep_ymax, creep_source=args.creep_source
    )
    times_str = ", ".join(f"{t:g}" for t in args.times)
    fig_ab.suptitle(f"Vertical Creep Profile & Along-Stream Thickness Split ($t = {times_str}\\,$s)",
                    fontsize=13.0, fontweight="bold", y=0.985)
    png_ab = out_dir / f"combined_creep_A_and_B_xi{args.dist_behind_head:g}m.png"
    fig_ab.savefig(png_ab, dpi=180, bbox_inches="tight")
    plt.close(fig_ab)
    print(f"A+B 合并图已保存: {png_ab}")


if __name__ == "__main__":
    main()