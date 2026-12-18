import csv
import re
from pathlib import Path
import numpy as np

# ==============================================================================
# 配置区（与 config.py 对齐）
# ==============================================================================
CSV_DIR = Path("/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3119")
SOL_DIR = Path("/media/amber/Elements/Scour/vanTC/equalibrium/case1031_19")

TIME_OFFSET = 15.0          # 显示时间 t = OpenFOAM 场时间 - TIME_OFFSET
RHO_S = 1530.0
RHO_F = 1000.0
G = 9.81
HEAD_ALPHA = 1e-5
HEAD_Y_MIN = -0.015
INLET_X_M = 0.30
HEAD_WIN_BACK_M = 0.30      # 头部诊断窗口: [head_x - 0.30, head_x + 0.05]

CSV_CHECK_TIMES = (10, 14, 16, 20, 24, 28, 30, 32, 34, 36, 38, 40)
CHECK_FOAM_FIELDS = True    # False=仅跑 CSV 检查；True=同时读取 OpenFOAM 原始场检查液化与触底
FOAM_DISPLAY_TIMES = (10, 16, 20, 24, 28, 30, 32, 34, 36, 38, 40)
SIGMA_V_MIN_PA = 5.0        # 计算 r_u 的最小有效上覆压力 (~1.7 mm 埋深)，过滤界面近零噪声
RU_LIQ_THR = 0.80           # 判定局地显著超孔压/准液化的 r_u 阈值
OUTLET_CHECK_WIDTH_M = 0.15 # 检查出口近区回流的宽度


def _safe_stat(arr: np.ndarray, fn, default=np.nan) -> float:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    return float(fn(a)) if a.size else default


def _val_at_absmax(x: np.ndarray, arr: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(arr)
    if not np.any(ok):
        return np.nan
    xx, aa = x[ok], np.abs(arr[ok])
    return float(xx[int(np.argmax(aa))])


# ==============================================================================
# 1. 全局控制体收支
# ==============================================================================
print("=== 1. control_volume_solid_budget.csv (cm^2/s) ===")
cv_path = CSV_DIR / "control_volume_solid_budget.csv"
if cv_path.is_file():
    with cv_path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            fl_key = "F_L_in_m2_s" if "F_L_in_m2_s" in r else "F_L_adv_m2_s"
            print(
                f"t={float(r['time_mid_s']):4.1f}s | "
                f"Q_bed={float(r['Q_bed_net_m2_s'])*1e4:+7.2f} | "
                f"Q_int={float(r['Q_int_net_m2_s'])*1e4:+7.2f} | "
                f"Q_L={float(r['Q_L_net_m2_s'])*1e4:+7.2f} | "
                f"F_L_in={float(r[fl_key])*1e4:+6.2f} | "
                f"res={float(r['mass_residual_m2_s'])*1e4:+.2e}"
            )
else:
    print(f"未找到 {cv_path}")


# ==============================================================================
# 2. CSV 级：eta_057 变化、F_bed 蠕动与头部锁死演化核查
# ==============================================================================
def load_csv(t: float):
    p = CSV_DIR / f"e_comparison_t{t:g}.csv"
    if not p.is_file():
        return None
    with p.open(encoding="utf-8-sig") as f:
        hdr = [h.strip() for h in next(csv.reader(f))]
    arr = np.genfromtxt(p, delimiter=",", skip_header=1, ndmin=2, encoding="utf-8-sig")
    if not arr.size:
        return None
    return {h: arr[:, i] for i, h in enumerate(hdr)}


avail_csv_times = []
for p in CSV_DIR.glob("e_comparison_t*.csv"):
    m = re.search(r"_t([-+]?\d+(?:\.\d+)?)\.csv$", p.name)
    if m:
        avail_csv_times.append(float(m.group(1)))
avail_csv_times.sort()

ref_t = 2.0 if 2.0 in avail_csv_times else (avail_csv_times[0] if avail_csv_times else None)
ref = load_csv(ref_t) if ref_t is not None else None
if ref is not None:
    eta_ref = _safe_stat(ref["eta_m_a057"][ref["x_m"] > 0.5], np.median)
else:
    eta_ref = np.nan
    print("\n警告：未找到参考帧 CSV，dEta057 将显示为 NaN。")

csv_times = [t for t in CSV_CHECK_TIMES if t in avail_csv_times]
if not csv_times:
    csv_times = avail_csv_times
missing_csv = [t for t in CSV_CHECK_TIMES if t not in avail_csv_times]
if missing_csv:
    print(f"\n（注：CSV 尚未导出时刻 {missing_csv}，如需检查请扩展 config.py 的 times 重跑 main.py）")

print(f"\n=== 2a. 床面高程变化与三层水平通量 (ref t={ref_t:g}s, eta_ref={eta_ref:.5f} m) ===")
prev_t, prev_hx = None, None
rows_2b = []
for t in csv_times:
    c = load_csv(t)
    if c is None:
        continue
    x = c["x_m"]
    m = np.isfinite(x) & (x >= INLET_X_M)
    xm = x[m]
    hx = _safe_stat(c["head_x_m"], np.median)
    uf = _safe_stat(c.get("head_speed_m_s", np.array([np.nan])), np.median)
    if not np.isfinite(uf) and prev_t is not None and np.isfinite(prev_hx) and t > prev_t:
        uf = (hx - prev_hx) / (t - prev_t)
    prev_t, prev_hx = t, hx

    eta_m = c["eta_m_a057"][m]
    deta_mm = (eta_m - eta_ref) * 1e3
    ebed_mm = c["E_bed_cum_m"][m] * 1e3
    il_mm = c["I_L_m"][m] * 1e3
    fb = c["F_bed_m2_s"][m] * 1e4
    fl = c["F_L_m2_s"][m] * 1e4
    fu = c["F_U_m2_s"][m] * 1e4

    min_eta_all = _safe_stat(c["eta_m_a057"], np.min)
    x_min_eta_all = c["x_m"][int(np.nanargmin(c["eta_m_a057"]))] if np.isfinite(c["eta_m_a057"]).any() else np.nan
    x_fb_max = _val_at_absmax(xm, fb)

    print(
        f"t={t:4.0f}s | hx={hx:.3f}m | "
        f"dEta=[{_safe_stat(deta_mm, np.min):+6.2f},{_safe_stat(deta_mm, np.max):+6.2f}]mm | "
        f"Ebed=[{_safe_stat(ebed_mm, np.min):+6.2f},{_safe_stat(ebed_mm, np.max):+6.2f}]mm | "
        f"minEta={min_eta_all:+.4f}m@{x_min_eta_all:.2f} | "
        f"|Fb,FL,FU|=({_safe_stat(np.abs(fb), np.max):5.2f},{_safe_stat(np.abs(fl), np.max):5.2f},{_safe_stat(np.abs(fu), np.max):5.2f}) | "
        f"x|Fb|={x_fb_max:.2f}m"
    )

    # 收集 2b：头部窗与片流主峰演化指标
    hw = m & np.isfinite(hx) & (x >= hx - HEAD_WIN_BACK_M) & (x <= hx + 0.05)
    il_max_mm = _safe_stat(il_mm, np.max)
    x_il_max = xm[int(np.nanargmax(il_mm))] if np.isfinite(il_mm).any() else np.nan
    sh057 = c.get("shields_tangent_a057", np.full_like(x, np.nan))
    sh008 = c.get("shields_tangent_a008", np.full_like(x, np.nan))
    rows_2b.append(
        f"t={t:4.0f}s | Uf={uf:5.3f}m/s | "
        f"I_Lmax={il_max_mm:5.2f}mm@{x_il_max:.2f}m (lag={hx - x_il_max:+.3f}m) | "
        f"head_th057max={_safe_stat(sh057[hw], np.max):5.2f} | "
        f"head_th008max={_safe_stat(sh008[hw], np.max):5.3f} | "
        f"head_minEta={_safe_stat(c['eta_m_a057'][hw], np.min):+.4f}m"
    )

print("\n=== 2b. 锁死后头部演化与局部 Shields 指标（核查 t=30 s 前后是否出现拐点） ===")
for line in rows_2b:
    print(line)


# ==============================================================================
# 3. OpenFOAM 瞬时场：底边界净空、出口回流、超孔压比 r_u 与液化前沿 x_liq
# ==============================================================================
def _field_exists(sol: Path, t_field: float, name: str) -> bool:
    p = sol / f"{float(t_field):g}" / name
    return p.is_file() or Path(f"{p}.gz").is_file()


def _read_scalar_safe(fl, sol_str: str, t_field: float, name: str, n_cells: int) -> np.ndarray:
    v = np.asarray(fl.readscalar(sol_str, f"{float(t_field):g}", name, verbose=False), dtype=float).ravel()
    if v.size == 1:
        return np.full(n_cells, v[0])
    if v.size != n_cells:
        raise ValueError(f"{t_field:g}/{name} 单元数不匹配: {v.size} != {n_cells}")
    return v


def _read_vec_ux(fl, sol_str: str, t_field: float, name: str, n_cells: int) -> np.ndarray:
    v = np.asarray(fl.readvector(sol_str, f"{float(t_field):g}", name, verbose=False), dtype=float)
    if v.ndim == 1 and v.size == 3:
        return np.full(n_cells, v[0])
    if v.shape[0] != 3 and v.shape[1] == 3:
        v = v.T
    if v.shape[1] == 1:
        return np.full(n_cells, v[0, 0])
    return v[0]


def _col_eta_057(y: np.ndarray, a: np.ndarray, level: float = 0.57):
    if a[0] < level:
        return y[0] - 0.5 * (y[1] - y[0]), True  # 已侵蚀至底壁
    below = np.flatnonzero(a < level)
    if not below.size:
        return float(y[-1]), False
    u = int(below[0])
    l = u - 1
    f = (level - a[l]) / (a[u] - a[l]) if a[u] != a[l] else 0.0
    return float(y[l] + f * (y[u] - y[l])), False


def _col_sigma_v(y: np.ndarray, a: np.ndarray) -> np.ndarray:
    """自顶向下精确梯形积分：sigma'_v(y) = (rho_s - rho_f) * g * int_y^{y_top} alpha_s dy'。"""
    seg = 0.5 * (a[:-1] + a[1:]) * np.diff(y)
    int_a = np.r_[np.cumsum(seg[::-1])[::-1], 0.0]
    return (RHO_S - RHO_F) * G * int_a


if CHECK_FOAM_FIELDS:
    print(f"\n=== 3. OpenFOAM 场级检查（底壁净空 / 出口距离 / 局地超孔压 r_u / 液化前沿） ===")
    try:
        import fluidfoam as fl
    except ImportError:
        fl = None
        print("未安装 fluidfoam，跳过第 3 部分。")

    if fl is not None and not SOL_DIR.is_dir():
        print(f"未找到 OpenFOAM 算例目录 {SOL_DIR}，跳过第 3 部分。")
    elif fl is not None:
        sol_str = str(SOL_DIR)
        X, Y, _ = [np.asarray(v, dtype=float).ravel() for v in fl.readmesh(sol_str, verbose=False)]
        n_cells = len(X)
        x_cols, group = np.unique(np.round(X, 9), return_inverse=True)
        order = np.lexsort((Y, group))
        starts = np.r_[0, np.cumsum(np.bincount(group))]
        cols = [order[starts[j] : starts[j + 1]] for j in range(len(x_cols))]
        ycols = [Y[ids] for ids in cols]
        y_wall_cols = np.array([yc[0] - 0.5 * (yc[1] - yc[0]) for yc in ycols])
        x_max_dom = float(x_cols[-1])

        # 查找参考时刻（优先 TIME_OFFSET，其次 0）
        t_ref_f = next((tr for tr in (TIME_OFFSET, 0.0) if _field_exists(SOL_DIR, tr, "alpha.a")), None)
        if t_ref_f is None:
            print("未找到参考时刻 alpha.a，跳过 r_u 计算。")
        else:
            pf_name = next((nm for nm in ("p_rbgh", "p") if _field_exists(SOL_DIR, t_ref_f, nm)), None)
            ps_names = [nm for nm in ("pff", "pa") if _field_exists(SOL_DIR, t_ref_f, nm)]
            a_ref = _read_scalar_safe(fl, sol_str, t_ref_f, "alpha.a", n_cells)
            pf_ref = _read_scalar_safe(fl, sol_str, t_ref_f, pf_name, n_cells) if pf_name else None

            # 在参考时刻自检压力量纲与静床平衡
            sv_ref = np.zeros(n_cells)
            for ids, yc in zip(cols, ycols):
                sv_ref[ids] = _col_sigma_v(yc, a_ref[ids])
            bed_ref_m = (a_ref > 0.57) & (sv_ref >= SIGMA_V_MIN_PA)
            msg_ps = []
            for nm in ps_names:
                ps_r = _read_scalar_safe(fl, sol_str, t_ref_f, nm, n_cells)
                ratio_med = _safe_stat(ps_r[bed_ref_m] / sv_ref[bed_ref_m], np.median)
                msg_ps.append(f"med({nm}/sv)={ratio_med:.2f}")
            pf_rng = (
                f"[{_safe_stat(pf_ref[bed_ref_m], np.min):.1f}, {_safe_stat(pf_ref[bed_ref_m], np.max):.1f}] Pa"
                if pf_ref is not None else "缺失"
            )
            print(
                f"[参考场 t_field={t_ref_f:g}s (t=0s)] x_dom=[{x_cols[0]:.2f},{x_max_dom:.2f}]m | "
                f"y_wall=[{y_wall_cols.min():+.4f},{y_wall_cols.max():+.4f}]m | "
                f"pf_field={pf_name} {pf_rng} | ps_fields={', '.join(msg_ps) if msg_ps else '无'}"
            )

            for t in FOAM_DISPLAY_TIMES:
                tf = t + TIME_OFFSET
                if not _field_exists(SOL_DIR, tf, "alpha.a"):
                    continue
                a = _read_scalar_safe(fl, sol_str, tf, "alpha.a", n_cells)
                hm = (Y > HEAD_Y_MIN) & (a > HEAD_ALPHA)
                hx = float(np.max(X[hm])) if np.any(hm) else np.nan

                # 1) 底边界净空 & 触底列统计
                eta_cols = np.empty(len(x_cols))
                hit_wall = np.zeros(len(x_cols), dtype=bool)
                sv = np.zeros(n_cells)
                for j, (ids, yc) in enumerate(zip(cols, ycols)):
                    eta_cols[j], hit_wall[j] = _col_eta_057(yc, a[ids])
                    sv[ids] = _col_sigma_v(yc, a[ids])
                clr_mm = (eta_cols - y_wall_cols) * 1e3
                m_ch = x_cols >= INLET_X_M
                m_hd = np.isfinite(hx) & (x_cols >= hx - HEAD_WIN_BACK_M) & (x_cols <= hx + 0.05)

                # 2) 出口距离与出口回流
                ub_out_min = np.nan
                if _field_exists(SOL_DIR, tf, "U.b"):
                    ubx = _read_vec_ux(fl, sol_str, tf, "U.b", n_cells)
                    out_m = X >= (x_max_dom - OUTLET_CHECK_WIDTH_M)
                    ub_out_min = _safe_stat(ubx[out_m], np.min)

                # 3) 超孔压比 r_u 与颗粒压力比
                ru_str = "pf 缺失"
                if pf_ref is not None and _field_exists(SOL_DIR, tf, pf_name):
                    pf = _read_scalar_safe(fl, sol_str, tf, pf_name, n_cells)
                    dpf = pf - pf_ref
                    # 若头部前方仍有未扰动底床，扣除统一参考压力漂移并打印 p_offset
                    ahead_m = np.isfinite(hx) & (X > hx + 0.30) & (a > 0.57)
                    p_off = float(np.median(dpf[ahead_m])) if np.count_nonzero(ahead_m) >= 10 else 0.0
                    dpf_rel = dpf - p_off

                    bed_m = (a > 0.57) & (sv >= SIGMA_V_MIN_PA)
                    ru = np.full(n_cells, np.nan)
                    ru[bed_m] = dpf_rel[bed_m] / sv[bed_m]

                    in_m = bed_m & (X < INLET_X_M)
                    bd_m = bed_m & (X >= INLET_X_M) & (X < (hx - HEAD_WIN_BACK_M if np.isfinite(hx) else np.inf))
                    hd_m = bed_m & np.isfinite(hx) & (X >= hx - HEAD_WIN_BACK_M) & (X <= hx + 0.05)

                    liq_ch = bed_m & (X >= INLET_X_M) & (X <= (hx + 0.05 if np.isfinite(hx) else np.inf)) & (ru >= RU_LIQ_THR)
                    x_liq_max = _safe_stat(X[liq_ch], np.max)
                    n_liq_bd = int(np.count_nonzero(bd_m & (ru >= RU_LIQ_THR)))
                    n_liq_hd = int(np.count_nonzero(hd_m & (ru >= RU_LIQ_THR)))

                    pff_str = ""
                    if "pff" in ps_names and _field_exists(SOL_DIR, tf, "pff"):
                        pff = _read_scalar_safe(fl, sol_str, tf, "pff", n_cells)
                        pff_hd_min = _safe_stat(pff[hd_m] / sv[hd_m], np.min)
                        pff_str = f" | min(pff/sv)_hd={pff_hd_min:.2f}"

                    ru_str = (
                        f"pOff={p_off:+.2f}Pa | "
                        f"ru_p99(in/bd/hd)=({_safe_stat(ru[in_m], lambda z: np.percentile(z, 99)):+.2f}/"
                        f"{_safe_stat(ru[bd_m], lambda z: np.percentile(z, 99)):+.2f}/"
                        f"{_safe_stat(ru[hd_m], lambda z: np.percentile(z, 99)):+.2f}) | "
                        f"nLiq(bd/hd)=({n_liq_bd}/{n_liq_hd}) xLiq={x_liq_max:.2f}m{pff_str}"
                    )

                print(
                    f"t={t:4.0f}s (f={tf:4.0f}) | xOut-hx={x_max_dom - hx:5.2f}m | "
                    f"UbOut={ub_out_min:+.3f} | "
                    f"clr(all/ch/hd)=({_safe_stat(clr_mm, np.min):5.1f}/{_safe_stat(clr_mm[m_ch], np.min):5.1f}/{_safe_stat(clr_mm[m_hd], np.min):5.1f})mm "
                    f"hit={int(np.sum(hit_wall))} | {ru_str}"
                )
            print("\n=== 4. 直接按 pff == 0 检查初始床体内部是否出现失稳/液化 ===")
            PFF_ZERO_THR = 1e-6   # Pa；视为失去摩擦接触支撑的阈值
            pff_ref = _read_scalar_safe(fl, sol_str, t_ref_f, "pff", n_cells)
            init_bed_mask = pff_ref > PFF_ZERO_THR   # t=0 原本有骨架支撑的区域

            for t in (24, 28, 30, 32, 34, 36, 38):
                tf = t + TIME_OFFSET
                if not _field_exists(SOL_DIR, tf, "pff"):
                    continue
                pff = _read_scalar_safe(fl, sol_str, tf, "pff", n_cells)
                n_buried_cols, x_buried = 0, []
                n_wall_zero = 0
                x_wall_zero = []

                for j, ids in enumerate(cols):
                    if not np.any(init_bed_mask[ids]):
                        continue
                    is_pos = pff[ids] > PFF_ZERO_THR
                    # 检查某单元上方是否还存在 pff > 0 的单元（即“上面还硬着、下面先软了”的夹层液化）
                    has_pos_above = np.r_[np.cumsum(is_pos[::-1])[::-1][1:], 0] > 0
                    if np.any(init_bed_mask[ids] & (~is_pos) & has_pos_above):
                        n_buried_cols += 1
                        x_buried.append(x_cols[j])
                    if init_bed_mask[ids[0]] and (not is_pos[0]):
                        n_wall_zero += 1
                        x_wall_zero.append(x_cols[j])

                bur_rng = f"[{min(x_buried):.2f},{max(x_buried):.2f}]m" if x_buried else "无"
                wal_rng = f"[{min(x_wall_zero):.2f},{max(x_wall_zero):.2f}]m" if x_wall_zero else "无"
                print(
                    f"t={t:2d}s | 夹层pff=0列数={n_buried_cols:4d} {bur_rng:14s} | "
                    f"贴底pff=0列数={n_wall_zero:4d} {wal_rng}"
                )
            print("\n=== 5. 检查贴底 pff=0 区域的 alpha.a 浓度分布（区分“掏空”与“原地膨胀/流态化”） ===")
            for t in (34, 36, 38):
                tf = t + TIME_OFFSET
                if not _field_exists(SOL_DIR, tf, "alpha.a") or not _field_exists(SOL_DIR, tf, "pff"):
                    continue
                a = _read_scalar_safe(fl, sol_str, tf, "alpha.a", n_cells)
                pff = _read_scalar_safe(fl, sol_str, tf, "pff", n_cells)

                wall_ids = np.array([ids[0] for ids in cols])
                wall_mask = (x_cols >= INLET_X_M) & init_bed_mask[wall_ids] & (pff[wall_ids] <= PFF_ZERO_THR)
                if not np.any(wall_mask):
                    print(f"t={t:2d}s | 贴底 pff=0 无")
                    continue

                a_w = a[wall_ids[wall_mask]]
                x_w = x_cols[wall_mask]
                n_scour = int(np.sum(a_w < 0.30))
                n_dilate = int(np.sum((a_w >= 0.30) & (a_w < 0.57)))
                print(
                    f"t={t:2d}s | n={len(a_w):3d} [{x_w.min():.2f},{x_w.max():.2f}]m | "
                    f"alpha_wall=[{np.min(a_w):.3f}, {np.median(a_w):.3f}, {np.max(a_w):.3f}] | "
                    f"<0.30(掏空)={n_scour:3d} | 0.30~0.57(膨胀/流态化)={n_dilate:3d}"
                    )