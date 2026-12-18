"""单列垂向向量化积分：浓度分区双层分层（免疫前锋翻卷）及带厚/零速/muI 诊断。"""

import numpy as np

from surfaces import first_crossing


# ---- 核心向量化分段积分工具 ----

def _integrate_linear_u(h, al, ar, ul, ur, mode: str) -> tuple[float, float]:
    """对线性剖面段向量化计算 (∫w dy, ∫alpha*w dy)，mode in {'signed','positive','abs'}。"""
    if not h.size:
        return 0.0, 0.0
    if mode == "signed":
        q = float(np.sum(0.5 * h * (ul + ur)))
        f = float(np.sum(h * (2.0 * al * ul + al * ur + ar * ul + 2.0 * ar * ur) / 6.0))
        return q, f

    same_pos = (ul >= 0.0) & (ur >= 0.0)
    same_neg = (ul <= 0.0) & (ur <= 0.0)
    cross = ~(same_pos | same_neg)

    q_tot, f_tot = 0.0, 0.0
    if np.any(same_pos):
        hp, a0, a1, u0, u1 = h[same_pos], al[same_pos], ar[same_pos], ul[same_pos], ur[same_pos]
        q_tot += float(np.sum(0.5 * hp * (u0 + u1)))
        f_tot += float(np.sum(hp * (2.0 * a0 * u0 + a0 * u1 + a1 * u0 + 2.0 * a1 * u1) / 6.0))

    if mode == "abs" and np.any(same_neg):
        hn, a0, a1, u0, u1 = h[same_neg], al[same_neg], ar[same_neg], -ul[same_neg], -ur[same_neg]
        q_tot += float(np.sum(0.5 * hn * (u0 + u1)))
        f_tot += float(np.sum(hn * (2.0 * a0 * u0 + a0 * u1 + a1 * u0 + 2.0 * a1 * u1) / 6.0))

    if np.any(cross):
        hc, a0, a1, u0, u1 = h[cross], al[cross], ar[cross], ul[cross], ur[cross]
        f0 = -u0 / (u1 - u0)
        a_star = a0 + f0 * (a1 - a0)
        h1, h2 = hc * f0, hc * (1.0 - f0)
        q1, f1 = 0.5 * h1 * u0, h1 * u0 * (2.0 * a0 + a_star) / 6.0
        q2, f2 = 0.5 * h2 * u1, h2 * u1 * (a_star + 2.0 * a1) / 6.0
        if mode == "positive":
            q_tot += float(np.sum(np.where(u0 > 0.0, q1, q2)))
            f_tot += float(np.sum(np.where(u0 > 0.0, f1, f2)))
        else:  # "abs"
            q_tot += float(np.sum(np.abs(q1) + np.abs(q2)))
            f_tot += float(np.sum(np.where(u0 > 0.0, f1, -f1) + np.where(u1 > 0.0, f2, -f2)))
    return q_tot, f_tot


def _band_integrals(dy, a0, a1, u0, u1, a_lo, a_hi, *,
                    include_lo=True, include_hi=True,
                    hc_dy=None, hc_a=None, hc_u=None, u_modes=("signed",)):
    """向量化积分浓度落入指定区间的全部垂直段（含可选上下边界半单元）。"""
    da = a1 - a0
    changing = da != 0.0
    t_lo = (
        np.where(da > 0.0, -np.inf, np.inf) if a_lo is None
        else np.divide(a_lo - a0, da, out=np.zeros_like(da), where=changing)
    )
    t_hi = (
        np.where(da > 0.0, np.inf, -np.inf) if a_hi is None
        else np.divide(a_hi - a0, da, out=np.ones_like(da), where=changing)
    )
    fl = np.clip(np.minimum(t_lo, t_hi), 0.0, 1.0)
    fr = np.clip(np.maximum(t_lo, t_hi), 0.0, 1.0)

    lo_ok = np.ones_like(a0, dtype=bool) if a_lo is None else (a0 >= a_lo if include_lo else a0 > a_lo)
    hi_ok = np.ones_like(a0, dtype=bool) if a_hi is None else (a0 <= a_hi if include_hi else a0 < a_hi)
    const_in = (~changing) & lo_ok & hi_ok
    fl = np.where(changing, fl, 0.0)
    fr = np.where(changing, fr, np.where(const_in, 1.0, 0.0))

    valid = fr > fl
    h = dy[valid] * (fr[valid] - fl[valid])
    al = a0[valid] + fl[valid] * da[valid]
    ar = a0[valid] + fr[valid] * da[valid]
    du = u1[valid] - u0[valid]
    ul = u0[valid] + fl[valid] * du
    ur = u0[valid] + fr[valid] * du

    h_tot = float(np.sum(h))
    I_tot = float(np.sum(0.5 * h * (al + ar)))
    qf = {
        m: _integrate_linear_u(h, al, ar, ul, ur, m)
        for m in u_modes if m != "au2"
    }
    if "au2" in u_modes:
        if h.size:
            am = 0.5 * (al + ar)
            um = 0.5 * (ul + ur)
            au2_tot = float(np.sum(h * (al * ul**2 + 4.0 * am * um**2 + ar * ur**2) / 6.0))
        else:
            au2_tot = 0.0
        qf["au2"] = au2_tot

    if hc_dy is not None:
        for d_hc, a_hc, u_hc in zip(hc_dy, hc_a, hc_u):
            ok_lo = True if a_lo is None else (a_hc >= a_lo if include_lo else a_hc > a_lo)
            ok_hi = True if a_hi is None else (a_hc <= a_hi if include_hi else a_hc < a_hi)
            if ok_lo and ok_hi:
                h_tot += d_hc
                I_tot += d_hc * a_hc
                for m in u_modes:
                    if m == "au2":
                        qf["au2"] += d_hc * a_hc * (u_hc ** 2)
                    else:
                        w = u_hc if m == "signed" else (max(u_hc, 0.0) if m == "positive" else abs(u_hc))
                        q0, f0 = qf[m]
                        qf[m] = (q0 + d_hc * w, f0 + d_hc * a_hc * w)
    return h_tot, I_tot, qf


def dilute_upper_envelope(y: np.ndarray, a: np.ndarray, dilute: float, upper_mode: str) -> float:
    """计算上层稀疏云顶界高度 dilute_top_y_m（自顶向下首个 >= dilute 交点或域顶）。"""
    if upper_mode == "domain_top" or a[-1] >= dilute:
        return float(y[-1])
    above = np.flatnonzero(a >= dilute)
    if not above.size:
        return np.nan
    m = int(above[-1])
    da = a[m + 1] - a[m]
    if not (da < 0.0):
        return np.nan
    return float(y[m] + (dilute - a[m]) / da * (y[m + 1] - y[m]))


# ---- 1. 严格浓度分区双层指标（兼供控制体收支） ----

def column_partition_metrics(y: np.ndarray, a: np.ndarray, ux: np.ndarray, cfg) -> dict[str, float]:
    """按浓度严格三分全列：bed (>0.57)、dense [0.08, 0.57]、dilute (<0.08)。

    返回全列守恒储量/水平通量 (I_bed, I_L, I_U_all, F_bed, F_L, F_U_all) 及
    双层分层诊断 (dilute_top_y, h_L, h_U, mean_alpha_L, mean_alpha_U, R_rho, R_B, R_F)。
    """
    keys = (
        "dilute_top_y", "h_L", "h_U", "mean_alpha_L", "mean_alpha_U",
        "R_rho", "R_B", "R_F", "I_bed", "I_L", "I_U_all", "F_bed", "F_L", "F_U_all", "u_sL_mean", "M_sL"
    )
    if len(y) < 2 or not (np.all(np.diff(y) > 0) and np.isfinite(a).all() and np.isfinite(ux).all()):
        return {k: np.nan for k in keys}

    dy = np.diff(y)
    a0, a1, u0, u1 = a[:-1], a[1:], ux[:-1], ux[1:]
    hc_dy = (0.5 * float(dy[0]), 0.5 * float(dy[-1]))
    hc_a = (float(a[0]), float(a[-1]))
    hc_u = (float(ux[0]), float(ux[-1]))
    u_mode_u = "positive" if cfg.velocity_weight_positive_only else "signed"

    # 三分区严格无重叠覆盖完整计算域 [y_bot, y_top_face]
    _, I_bed, qf_bed = _band_integrals(
        dy, a0, a1, u0, u1, cfg.alpha_high, None,
        include_lo=False, hc_dy=hc_dy, hc_a=hc_a, hc_u=hc_u, u_modes=("signed",),
    )
    h_L, I_L, qf_L = _band_integrals(
        dy, a0, a1, u0, u1, cfg.alpha_low, cfg.alpha_high,
        include_lo=True, include_hi=True, hc_dy=hc_dy, hc_a=hc_a, hc_u=hc_u,
        u_modes=("signed", u_mode_u, "abs", "au2"),
    )
    _, I_U_all, qf_U_all = _band_integrals(
        dy, a0, a1, u0, u1, None, cfg.alpha_low,
        include_hi=False, hc_dy=hc_dy, hc_a=hc_a, hc_u=hc_u, u_modes=("signed",),
    )

    # 上层有效悬沙云（按 dilute_upper_mode 决定下截断）
    dil_lo = None if cfg.dilute_upper_mode == "domain_top" else cfg.dilute_alpha
    h_U, I_U_act, qf_U_act = _band_integrals(
        dy, a0, a1, u0, u1, dil_lo, cfg.alpha_low,
        include_lo=True, include_hi=False, hc_dy=hc_dy, hc_a=hc_a, hc_u=hc_u,
        u_modes=(u_mode_u,),
    )

    Q_L_abs, F_L_abs = qf_L["abs"]
    _, F_L_pos = qf_L[u_mode_u]
    Q_U_pos, F_U_pos = qf_U_act[u_mode_u]

    mean_a_L = (F_L_abs / Q_L_abs) if Q_L_abs > 1e-12 else (I_L / h_L if h_L > 0.0 else np.nan)
    mean_a_U = (F_U_pos / Q_U_pos) if Q_U_pos > 1e-12 else np.nan
    R_rho = (mean_a_U / mean_a_L) if (np.isfinite(mean_a_L) and mean_a_L > 0.0 and np.isfinite(mean_a_U)) else np.nan
    I_tot = I_L + I_U_act
    R_B = (I_U_act / I_tot) if I_tot > 0.0 else np.nan
    F_tot = F_L_pos + F_U_pos
    R_F = (F_U_pos / F_tot) if F_tot != 0.0 else np.nan
    q_sL = qf_L["signed"][1]
    u_sL_mean = (q_sL / I_L) if I_L > 1e-12 else np.nan
    M_sL = cfg.rho_s * qf_L["au2"]

    return dict(
        dilute_top_y=dilute_upper_envelope(y, a, cfg.dilute_alpha, cfg.dilute_upper_mode),
        h_L=h_L, h_U=h_U, mean_alpha_L=mean_a_L, mean_alpha_U=mean_a_U,
        R_rho=R_rho, R_B=R_B, R_F=R_F,
        I_bed=I_bed, I_L=I_L, I_U_all=I_U_all,
        F_bed=qf_bed["signed"][1], F_L=qf_L["signed"][1], F_U_all=qf_U_all["signed"][1],
        u_sL_mean=u_sL_mean, M_sL=M_sL
    )


# ---- 2. 原有辅助诊断（保持与下游脚本口径一致） ----

def _slice_above_crossing(y: np.ndarray, a: np.ndarray, ux: np.ndarray, level: float):
    """截取首个 alpha <= level 交点至域顶的 (ys, als, us)。"""
    k, f = first_crossing(y, a, level)
    if k < 0:
        return None
    y0 = y[k] + f * (y[k + 1] - y[k])
    u0 = ux[k] + f * (ux[k + 1] - ux[k])
    ys = np.r_[y0, y[k + 1 :]]
    als = np.r_[level, a[k + 1 :]]
    us = np.r_[u0, ux[k + 1 :]]
    if not (np.all(np.diff(ys) > 0) and np.isfinite(als).all() and np.isfinite(us).all()):
        return None
    return ys, als, us


def above_level_flux_stats(y: np.ndarray, a: np.ndarray, ux: np.ndarray, level: float) -> tuple[float, float]:
    """返回首个 alpha=level 交点至域顶的 (速度加权均浓 mean_alpha_u_weighted, 固相通量 q_s)。"""
    sliced = _slice_above_crossing(y, a, ux, level)
    if sliced is None:
        return np.nan, np.nan
    ys, als, us = sliced
    q, f = _integrate_linear_u(np.diff(ys), als[:-1], als[1:], us[:-1], us[1:], "signed")
    return (f / q if q != 0.0 else np.nan), f


def thickness_weighted_alpha(y: np.ndarray, a: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """保留按厚度平均的 (mean_alpha_057_008, mean_alpha_008_top)。"""
    band, top = np.nan, np.nan
    kh, fh = first_crossing(y, a, high)
    kl, fl = first_crossing(y, a, low)
    if kh >= 0 and kl >= 0:
        yh = y[kh] + fh * (y[kh + 1] - y[kh])
        yl = y[kl] + fl * (y[kl + 1] - y[kl])
        if yl > yh:
            ys = np.r_[yh, y[kh + 1 : kl + 1], yl]
            als = np.r_[high, a[kh + 1 : kl + 1], low]
            if np.isfinite(als).all():
                band = float(np.sum(np.diff(ys) * 0.5 * (als[:-1] + als[1:])) / (yl - yh))
    if kl >= 0:
        yl = y[kl] + fl * (y[kl + 1] - y[kl])
        if y[-1] > yl:
            ys = np.r_[yl, y[kl + 1 :]]
            als = np.r_[low, a[kl + 1 :]]
            if np.isfinite(als).all():
                top = float(np.sum(np.diff(ys) * 0.5 * (als[:-1] + als[1:])) / (y[-1] - yl))
    return band, top


def band_mean_velocity(y: np.ndarray, a: np.ndarray, ux: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """从床侧至首个 alpha<=low 交点的带内厚度平均流速及厚度 (mean_Uax, band_thickness)。"""
    if len(a) < 2 or not np.isfinite(a[0]):
        return np.nan, np.nan
    if a[0] <= low:
        return np.nan, 0.0
    hits = np.flatnonzero(a <= low)
    if not hits.size:
        return (np.nan, 0.0) if (np.isfinite(a).all() and np.all(a > high)) else (np.nan, np.nan)
    end = int(hits[0]) + 1
    yy, aa, uu = y[:end], a[:end], ux[:end]
    if not (np.isfinite(aa).all() and np.isfinite(uu).all()):
        return np.nan, np.nan
    h_tot, _, qf = _band_integrals(
        np.diff(yy), aa[:-1], aa[1:], uu[:-1], uu[1:], low, high, u_modes=("signed",),
    )
    if h_tot == 0.0:
        return np.nan, 0.0
    return qf["signed"][0] / h_tot, h_tot


def zero_velocity_band(y: np.ndarray, a: np.ndarray, ux: np.ndarray, uy: np.ndarray,
                       low: float, tol: float) -> tuple[float, float, float, float]:
    """零速下界带厚边界：(y_lower, y_upper, ux_lower, uy_lower)。"""
    k_low, f_low = first_crossing(y, a, low)
    if k_low < 0:
        return (np.nan,) * 4
    upper = k_low + 1
    y_upper = float(y[k_low] + f_low * (y[upper] - y[k_low]))
    mag = np.hypot(ux[: upper + 1], uy[: upper + 1])
    if not np.isfinite(mag).all():
        return (np.nan,) * 4
    moving = np.flatnonzero(mag > tol)
    if not moving.size:
        return (
            y_upper, y_upper,
            float(ux[k_low] + f_low * (ux[upper] - ux[k_low])),
            float(uy[k_low] + f_low * (uy[upper] - uy[k_low])),
        )
    k = int(moving[0])
    if k == 0:
        return float(y[0] - 0.5 * (y[1] - y[0])), y_upper, 0.0, 0.0
    step = mag[k] - mag[k - 1]
    if not step > 0.0:
        return (np.nan,) * 4
    f = (tol - mag[k - 1]) / step
    return (
        float(y[k - 1] + f * (y[k] - y[k - 1])), y_upper,
        float(ux[k - 1] + f * (ux[k] - ux[k - 1])),
        float(uy[k - 1] + f * (uy[k] - uy[k - 1])),
    )


def muI_band_thickness(y: np.ndarray, vals: np.ndarray, low: float, high: float, y_min: float) -> float:
    """从 y_min 向上分别取两个 muI 等值线首交点的高度差。"""
    v0, v1, dy = vals[:-1], vals[1:], np.diff(y)
    usable = (y[1:] > y_min) & (dy > 0) & np.isfinite(v0) & np.isfinite(v1) & (v0 != v1)
    found = []
    for level in (low, high):
        ids = np.flatnonzero(usable & ((v0 - level) * (v1 - level) <= 0.0))
        if not ids.size:
            return np.nan
        k = int(ids[0])
        found.append(y[k] + (level - v0[k]) / (v1[k] - v0[k]) * dy[k])
    return float(abs(found[1] - found[0]))