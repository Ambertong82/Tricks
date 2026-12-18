"""SedFoam 二维完整后处理（无绘图）：浓度带、床面穿越、速度加权双层分层与 Shields 指标。

依赖 numpy、fluidfoam。配置 sol、output_dir、times 后执行：
  python3 sedfoam_surface_stress.py --stress-only   仅提取 0.08 等值线上的两相原始应力
  python3 sedfoam_surface_stress.py                 完整后处理，输出原始应力、双层判据和 Shields 诊断列

双层局地分层诊断（采用流向固相速度 U.a_x 加权的体积分数平均）：
  dense 层  = [eta_057, eta_008]
  dilute 层 = [eta_008, y_top]（y_top 由 dilute_upper_mode 控制：dilute_alpha 包络或域顶）
  mean_alpha_dense  = ∫_{eta_057}^{eta_008} alpha * u_x dy / ∫_{eta_057}^{eta_008} u_x dy
  mean_alpha_dilute = ∫_{eta_008}^{y_top}   alpha * u_x dy / ∫_{eta_008}^{y_top}   u_x dy
  R_rho = mean_alpha_dilute / mean_alpha_dense
  R_B   = ∫_{eta_008}^{y_top} alpha dy / ∫_{eta_057}^{y_top} alpha dy
  R_F   = ∫_{eta_008}^{y_top} alpha * u_x dy / ∫_{eta_057}^{y_top} alpha * u_x dy
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import fluidfoam as fl
import numpy as np

# ---- 用户配置：沿用本次附件的算例路径、时刻和颗粒参数 ----
sol = "/media/amber/Elements/Scour/vanTC/equalibrium/case1031_14"
output_dir = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3114"
times = np.arange(17, 55, 2)
time_offset = 15.0  # 文件显示时间=原始场时刻-time_offset
surface_levels = (0.08, 0.57)
if isinstance(surface_levels, (int, float)):
    surface_levels = (float(surface_levels),)
time_difference_dt = 2.0  # eta_t 的差分时间间隔 (s)
round_x = 9
head_only = True  # CSV 只保留头部及后方；False 输出全部 x
head_alpha = 1e-5
head_y_min = -0.015

# 原脚本计算参数；band 速度不按 alpha 加权。
alpha_low, alpha_high = 0.08, 0.57
dilute_alpha = 1e-5  # dilute_upper_mode="dilute_alpha" 时界定上界 y_top 的浓度阈值
# [新增开关] 上层上界 y_top 定义：
#   "dilute_alpha" -> 从域顶向下首个 alpha=dilute_alpha 的包络高度（排除上方清水）
#   "domain_top"   -> 域顶单元中心 y[-1]（严格积分至计算域顶部）
dilute_upper_mode = "dilute_alpha"
# [新增开关] 速度加权积分是否仅对正向流向速度 u_{s,x}^+ = max(u_{s,x}, 0) 积分：
#   True  -> 在 u_{s,x}=0 处精确截断，避免上部环境回流抵消分母 ∫u_{s,x} dy（推荐）
#   False -> 严格按有符号 u_{s,x} 积分（与公式字面完全一致，若遇强回流需核查分母）
velocity_weight_positive_only = True

zero_velocity_tol = 5e-4  # |U.a| 低于此值视为静止，用于第二种带厚下界 (m/s)
muI_field, muI_low, muI_high = "muI", 0.41, 0.85
muI_search_y_min = -0.05
flux_y_min, flux_y_top = -0.05, 0.25
stress_alpha = 0.08
STRESS_CONTOUR = 0.08
behind_max = 2.5

d_m, rho_s, rho_f = 0.1e-3, 1530.0, 1000.0
g_magnitude = 9.81


def projected_tangent(plane, slope):
    """二维 t·Tau·n；plane 的行顺序为 xx,xy,yx,yy。"""
    xx, xy, yx, yy = plane
    m = slope
    return (-m * xx + xy - m * m * yx + m * yy) / (1.0 + m * m)


def sample_stress(field, surface):
    """在等值线上插值，返回 (9, nx)，顺序 xx,xy,xz,yx,yy,yz,zx,zy,zz。"""
    eta, left, right, weight = surface
    if field is None:
        return np.full((9, eta.size), np.nan)
    lower, upper = field[:, left], field[:, right]
    with np.errstate(invalid="ignore"):
        sampled = lower + weight * (upper - lower)
    at_lower, at_upper = weight == 0, weight == 1
    sampled[:, at_lower] = lower[:, at_lower]
    sampled[:, at_upper] = upper[:, at_upper]
    sampled[~np.isfinite(sampled)] = np.nan
    if sampled.shape[0] == 6:
        sampled = sampled[[0, 1, 2, 1, 3, 4, 2, 4, 5]]
    return sampled


def raw_stress_columns(fluid, solid):
    """输入为界面处的九分量应力；xy 是固定网格 y 面上沿 x 方向的剪应力。"""
    fluid_xy, solid_xy = fluid[1], solid[1]
    return {
        "tau_f_xy_Pa": fluid_xy,
        "tau_s_xy_Pa": solid_xy,
        "tau_f_abs_xy_Pa": np.abs(fluid_xy),
        "tau_s_abs_xy_Pa": np.abs(solid_xy),
        "tau_xy_hypot_Pa": np.hypot(fluid_xy, solid_xy),
        "tau_f_frobenius_Pa": np.linalg.norm(fluid, axis=0),
        "tau_s_frobenius_Pa": np.linalg.norm(solid, axis=0),
    }


def x_derivative_on_valid_runs(x, values):
    """在连续有效网格列上求 eta_x；不跨过缺失床面的区段插值。"""
    derivative = np.full(len(x), np.nan)
    valid = np.isfinite(values)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in zip(edges[::2], edges[1::2]):
        count = stop - start
        if count >= 2:
            derivative[start:stop] = np.gradient(
                values[start:stop], x[start:stop], edge_order=2 if count >= 3 else 1
            )
    return derivative


def first_crossing(y, a, level):
    """从底部连续浓床向上遇到的首个交点；返回左侧局部下标、插值权重。"""
    if len(a) < 2 or not np.isfinite(a[0]) or a[0] < level:
        return -1, np.nan
    below = np.flatnonzero(a < level)
    if not below.size:
        return -1, np.nan
    upper = int(below[0])
    if not np.all(np.isfinite(a[: upper + 1])):
        return -1, np.nan
    lower = upper - 1
    return lower, float((level - a[lower]) / (a[upper] - a[lower]))


def mean_velocity_in_band(y, a, u, low, high):
    """从床侧计算首个 low 交点以下的带内厚度、厚度平均速度及贡献网格段数。"""
    if len(a) < 2 or not np.isfinite(a[0]):
        return np.nan, np.nan, 0
    if a[0] <= low:
        return np.nan, 0.0, 0
    hits = np.flatnonzero(a <= low)
    if not hits.size:
        if np.isfinite(a).all() and np.all(a > high):
            return np.nan, 0.0, 0
        return np.nan, np.nan, 0
    end = int(hits[0]) + 1
    y, a, u = y[:end], a[:end], u[:end]
    dy = np.diff(y)
    if not (np.isfinite(a).all() and np.isfinite(y).all() and np.all(dy > 0)):
        return np.nan, np.nan, 0
    a0, a1, u0, u1 = a[:-1], a[1:], u[:-1], u[1:]
    da = a1 - a0
    changing = da != 0.0
    f_low = np.divide(low - a0, da, out=np.zeros_like(da), where=changing)
    f_high = np.divide(high - a0, da, out=np.ones_like(da), where=changing)
    left = np.where(changing, np.maximum(0, np.minimum(f_low, f_high)), 0.0)
    right = np.where(changing, np.minimum(1, np.maximum(f_low, f_high)), 1.0)
    valid = (right > left) & (changing | ((low <= a0) & (a0 <= high)))
    h = dy[valid] * (right[valid] - left[valid])
    thickness = float(h.sum())
    if thickness == 0:
        return np.nan, 0.0, 0
    nsegments = int(valid.sum())
    u0, u1 = u0[valid], u1[valid]
    if not (np.isfinite(u0).all() and np.isfinite(u1).all()):
        return np.nan, thickness, nsegments
    ul = u0 + (u1 - u0) * left[valid]
    ur = u0 + (u1 - u0) * right[valid]
    return float(np.sum(h * (ul + ur) / 2) / thickness), thickness, nsegments


def layer_mean_alpha(y, a, low, high):
    """保留原有按厚度平均的 alpha：(high→low 带内平均, low→域顶平均)。"""
    nan = np.nan
    if len(y) < 2 or not np.all(np.diff(y) > 0):
        return nan, nan

    def crossing(level):
        k, f = first_crossing(y, a, level)
        if k < 0:
            return None
        return float(y[k] + f * (y[k + 1] - y[k])), k

    band, top = nan, nan
    c_high, c_low = crossing(high), crossing(low)
    if c_high is not None and c_low is not None:
        y_high, k_high = c_high
        y_low, k_low = c_low
        if y_low > y_high:
            ys = np.r_[y_high, y[k_high + 1 : k_low + 1], y_low]
            als = np.r_[high, a[k_high + 1 : k_low + 1], low]
            if np.isfinite(als).all():
                band = float(
                    np.sum(np.diff(ys) * (als[:-1] + als[1:]) / 2) / (y_low - y_high)
                )
    if c_low is not None:
        y_low, k_low = c_low
        if y[-1] > y_low:
            ys = np.r_[y_low, y[k_low + 1 :]]
            als = np.r_[low, a[k_low + 1 :]]
            if np.isfinite(als).all():
                top = float(
                    np.sum(np.diff(ys) * (als[:-1] + als[1:]) / 2) / (y[-1] - y_low)
                )
    return band, top


def _integrate_layer_flux(ys, als, us, positive_u_only=True):
    """[新增] 对分段线性的 alpha(y) 与 u(y) 做解析积分。

    返回 (I, Q, F)：
      I = ∫ alpha dy
      Q = ∫ u dy      （positive_u_only=True 时为 ∫ max(u, 0) dy）
      F = ∫ alpha*u dy（positive_u_only=True 时为 ∫ alpha*max(u, 0) dy）
    当 positive_u_only=True 且某段内 u 跨零时，在精确零点 y* 处拆分该段。
    """
    dy = np.diff(ys)
    a0, a1 = als[:-1], als[1:]
    I = float(np.sum(dy * (a0 + a1) / 2.0))
    if not np.isfinite(us).all():
        return I, np.nan, np.nan

    u0, u1 = us[:-1], us[1:]
    if not positive_u_only:
        Q = float(np.sum(dy * (u0 + u1) / 2.0))
        F = float(
            np.sum(dy * (2.0 * a0 * u0 + a0 * u1 + a1 * u0 + 2.0 * a1 * u1) / 6.0)
        )
        return I, Q, F

    both_pos = (u0 >= 0.0) & (u1 >= 0.0)
    pos_to_neg = (u0 > 0.0) & (u1 < 0.0)
    neg_to_pos = (u0 < 0.0) & (u1 > 0.0)
    Q = 0.0
    F = 0.0
    if np.any(both_pos):
        d = dy[both_pos]
        aa0, aa1 = a0[both_pos], a1[both_pos]
        uu0, uu1 = u0[both_pos], u1[both_pos]
        Q += float(np.sum(d * (uu0 + uu1) / 2.0))
        F += float(
            np.sum(d * (2.0 * aa0 * uu0 + aa0 * uu1 + aa1 * uu0 + 2.0 * aa1 * uu1) / 6.0)
        )
    if np.any(pos_to_neg):
        d = dy[pos_to_neg]
        aa0, aa1 = a0[pos_to_neg], a1[pos_to_neg]
        uu0, uu1 = u0[pos_to_neg], u1[pos_to_neg]
        f = -uu0 / (uu1 - uu0)
        dy_pos = d * f
        a_star = aa0 + f * (aa1 - aa0)
        Q += float(np.sum(dy_pos * uu0 / 2.0))
        F += float(np.sum(dy_pos * uu0 * (2.0 * aa0 + a_star) / 6.0))
    if np.any(neg_to_pos):
        d = dy[neg_to_pos]
        aa0, aa1 = a0[neg_to_pos], a1[neg_to_pos]
        uu0, uu1 = u0[neg_to_pos], u1[neg_to_pos]
        f = -uu0 / (uu1 - uu0)
        dy_pos = d * (1.0 - f)
        a_star = aa0 + f * (aa1 - aa0)
        Q += float(np.sum(dy_pos * uu1 / 2.0))
        F += float(np.sum(dy_pos * uu1 * (a_star + 2.0 * aa1) / 6.0))
    return I, Q, F


def two_layer_stratification_metrics(
    y, a, ux, low, high, dilute, upper_mode="dilute_alpha", positive_u_only=True
):
    """[更新] 基于速度加权体积分数平均计算 R_rho、R_B 与 R_F。

    分层口径：
      dense 层  = [y_high (0.57), y_low (0.08)]
      dilute 层 = [y_low (0.08),  y_top]
        - upper_mode="dilute_alpha": 从域顶向下首个 alpha >= dilute 的插值高度
        - upper_mode="domain_top"  : 域顶单元中心 y[-1]
    平均浓度口径：
      mean_alpha_dense  = ∫_L alpha*u_x dy / ∫_L u_x dy = F_L / Q_L
      mean_alpha_dilute = ∫_U alpha*u_x dy / ∫_U u_x dy = F_U / Q_U
      R_rho = mean_alpha_dilute / mean_alpha_dense
      R_B   = I_U / (I_L + I_U)
      R_F   = F_U / (F_L + F_U)
    返回：(y_top, h_dense, h_dilute, mean_alpha_dense, mean_alpha_dilute, R_rho, R_B, R_F)
    """
    nan_out = (np.nan,) * 8
    if len(y) < 2 or not np.all(np.diff(y) > 0):
        return nan_out

    k_high, f_high = first_crossing(y, a, high)
    k_low, f_low = first_crossing(y, a, low)
    if k_high < 0 or k_low < 0:
        return nan_out

    y_high = float(y[k_high] + f_high * (y[k_high + 1] - y[k_high]))
    y_low = float(y[k_low] + f_low * (y[k_low + 1] - y[k_low]))
    if not (y_low > y_high):
        return nan_out

    # 1. 下层 dense 层 [y_high, y_low]
    ys_L = np.r_[y_high, y[k_high + 1 : k_low + 1], y_low]
    als_L = np.r_[high, a[k_high + 1 : k_low + 1], low]
    if not np.isfinite(als_L).all():
        return nan_out
    h_L = y_low - y_high

    u_high = float(ux[k_high] + f_high * (ux[k_high + 1] - ux[k_high]))
    u_low = float(ux[k_low] + f_low * (ux[k_low + 1] - ux[k_low]))
    us_L = np.r_[u_high, ux[k_high + 1 : k_low + 1], u_low]

    # 2. 上层 dilute 层 [y_low, y_top]
    ys_above = np.r_[y_low, y[k_low + 1 :]]
    als_above = np.r_[low, a[k_low + 1 :]]
    us_above = np.r_[u_low, ux[k_low + 1 :]]
    if not np.isfinite(als_above).all():
        return nan_out

    if upper_mode == "domain_top" or als_above[-1] >= dilute:
        y_top = float(ys_above[-1])
        ys_U, als_U, us_U = ys_above, als_above, us_above
    elif upper_mode == "dilute_alpha":
        above_tol = np.flatnonzero(als_above >= dilute)
        m = int(above_tol[-1])
        da_top = als_above[m + 1] - als_above[m]
        if not (da_top < 0):
            return nan_out
        f_dil = (dilute - als_above[m]) / da_top
        y_top = float(ys_above[m] + f_dil * (ys_above[m + 1] - ys_above[m]))
        u_top = float(us_above[m] + f_dil * (us_above[m + 1] - us_above[m]))
        ys_U = np.r_[ys_above[: m + 1], y_top]
        als_U = np.r_[als_above[: m + 1], dilute]
        us_U = np.r_[us_above[: m + 1], u_top]
    else:
        raise ValueError(f"未知的 dilute_upper_mode: {upper_mode}")

    h_U = y_top - y_low
    if not (h_U > 0):
        return nan_out

    # 3. 逐层积分 I, Q, F
    # 静浮力 I 与正向通量 F（用于 R_B, R_F）；上层均浓按开关剔除上部清水回流
    I_L, Q_L, F_L = _integrate_layer_flux(ys_L, als_L, us_L, positive_u_only=positive_u_only)
    I_U, Q_U, F_U = _integrate_layer_flux(ys_U, als_U, us_U, positive_u_only=positive_u_only)

    I_tot = I_L + I_U
    R_B = I_U / I_tot if (np.isfinite(I_tot) and I_tot > 0.0 and I_U >= 0.0) else np.nan

    # 下层 dense 层均浓：顺流区与 u_x 加权等价，入口回流/转向区改用 |u_x| 加权保界在 [0.08, 0.57]
    if np.isfinite(us_L).all():
        _, Q_L_abs, F_L_abs = _integrate_layer_flux(
            ys_L, als_L, np.abs(us_L), positive_u_only=False
        )
        if np.isfinite(Q_L_abs) and Q_L_abs > 1e-12:
            mean_alpha_L = F_L_abs / Q_L_abs
        else:
            mean_alpha_L = I_L / h_L
    else:
        mean_alpha_L = np.nan

    # 上层 dilute 层均浓
    mean_alpha_U = F_U / Q_U if (np.isfinite(Q_U) and Q_U > 0.0 and np.isfinite(F_U)) else np.nan
    R_rho = (
        mean_alpha_U / mean_alpha_L
        if (np.isfinite(mean_alpha_L) and mean_alpha_L > 0.0 and np.isfinite(mean_alpha_U))
        else np.nan
    )

    F_tot = F_L + F_U
    R_F = F_U / F_tot if (np.isfinite(F_tot) and F_tot != 0.0 and np.isfinite(F_U)) else np.nan

    return y_top, h_L, h_U, mean_alpha_L, mean_alpha_U, R_rho, R_B, R_F


def mean_alpha_weighted_by_velocity(y, a, ux, low):
    """从 alpha=low 交点到域顶，按 u_x 加权平均 alpha：∫α·u dy / ∫u dy。"""
    if len(y) < 2 or not np.all(np.diff(y) > 0):
        return np.nan
    if not (np.isfinite(a[0]) and a[0] > low):
        return np.nan
    hits = np.flatnonzero(a <= low)
    if not hits.size:
        return np.nan
    upper = int(hits[0])
    if upper == 0 or not np.all(np.isfinite(a[: upper + 1])):
        return np.nan
    da0 = a[upper] - a[upper - 1]
    if not da0 < 0:
        return np.nan
    f = (low - a[upper - 1]) / da0
    y0 = y[upper - 1] + f * (y[upper] - y[upper - 1])
    u0 = ux[upper - 1] + f * (ux[upper] - ux[upper - 1])
    ys = np.r_[y0, y[upper:]]
    al = np.r_[low, a[upper:]]
    us = np.r_[u0, ux[upper:]]
    if not (np.isfinite(al).all() and np.isfinite(us).all()):
        return np.nan
    dy = np.diff(ys)
    if not np.all(dy > 0):
        return np.nan
    a0s, a1s = al[:-1], al[1:]
    u0s, u1s = us[:-1], us[1:]
    da, du = a1s - a0s, u1s - u0s
    numerator = np.sum(dy * (a0s * u0s + (a0s * du + u0s * da) / 2 + da * du / 3))
    denominator = np.sum(dy * (u0s + u1s) / 2)
    if not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return float(numerator / denominator)


def zero_velocity_band_bounds(y, a, ux, uy, low, tol):
    """第二种带厚的边界：返回 (下界高度, 上界高度, 下界处 U.a 的 x/y 分量)。"""
    nan = (np.nan,) * 4
    if len(y) < 2 or not np.all(np.diff(y) > 0):
        return nan
    if not (np.isfinite(a[0]) and a[0] > low):
        return nan
    hits = np.flatnonzero(a <= low)
    if not hits.size:
        return nan
    upper = int(hits[0])
    if upper == 0 or not np.all(np.isfinite(a[: upper + 1])):
        return nan
    da = a[upper] - a[upper - 1]
    if not da < 0:
        return nan
    y_upper = y[upper - 1] + (low - a[upper - 1]) / da * (y[upper] - y[upper - 1])
    mag = np.hypot(ux[: upper + 1], uy[: upper + 1])
    if not np.all(np.isfinite(mag)):
        return nan
    moving = np.flatnonzero(mag > tol)
    if not moving.size:
        f = (y_upper - y[upper - 1]) / (y[upper] - y[upper - 1])
        return (
            y_upper,
            y_upper,
            ux[upper - 1] + f * (ux[upper] - ux[upper - 1]),
            uy[upper - 1] + f * (uy[upper] - uy[upper - 1]),
        )
    if moving[0] == 0:
        return y[0] - 0.5 * (y[1] - y[0]), y_upper, 0.0, 0.0
    k = int(moving[0])
    step = mag[k] - mag[k - 1]
    if not step > 0:
        return nan
    f = (tol - mag[k - 1]) / step
    y_lower = y[k - 1] + f * (y[k] - y[k - 1])
    return (
        y_lower,
        y_upper,
        ux[k - 1] + f * (ux[k] - ux[k - 1]),
        uy[k - 1] + f * (uy[k] - uy[k - 1]),
    )


def crossing_thickness(y, values, low, high, y_min):
    """沿用原定义：从 y_min 起，分别取两个 muI 等值线的首交点高度差。"""
    v0, v1, dy = values[:-1], values[1:], np.diff(y)
    usable = (y[1:] > y_min) & (dy > 0) & np.isfinite(v0) & np.isfinite(v1) & (v0 != v1)
    found = []
    for level in (low, high):
        ids = np.flatnonzero(usable & ((v0 - level) * (v1 - level) <= 0))
        if not ids.size:
            return np.nan
        k = ids[0]
        found.append(y[k] + (level - v0[k]) / (v1[k] - v0[k]) * dy[k])
    return float(abs(found[1] - found[0]))


def integrate_alpha_velocity_column(y, a, ux, low):
    """从 alpha=low 交点到域顶的固相通量 ∫ alpha·u_x dy（m²/s）。"""
    if len(y) < 2 or not np.all(np.diff(y) > 0):
        return np.nan
    if not (np.isfinite(a[0]) and a[0] > low):
        return np.nan
    hits = np.flatnonzero(a <= low)
    if not hits.size:
        return np.nan
    upper = int(hits[0])
    if upper == 0 or not np.all(np.isfinite(a[: upper + 1])):
        return np.nan
    da0 = a[upper] - a[upper - 1]
    if not da0 < 0:
        return np.nan
    f = (low - a[upper - 1]) / da0
    y0 = y[upper - 1] + f * (y[upper] - y[upper - 1])
    u0 = ux[upper - 1] + f * (ux[upper] - ux[upper - 1])
    ys = np.r_[y0, y[upper:]]
    al = np.r_[low, a[upper:]]
    us = np.r_[u0, ux[upper:]]
    if not (np.isfinite(al).all() and np.isfinite(us).all()):
        return np.nan
    dy = np.diff(ys)
    if not np.all(dy > 0):
        return np.nan
    a0, a1 = al[:-1], al[1:]
    u0s, u1s = us[:-1], us[1:]
    return float(np.sum(dy * (2 * a0 * u0s + a0 * u1s + a1 * u0s + 2 * a1 * u1s) / 6))


def integrate_solid_flux_column(y, a, ux, y_min, y_top=None):
    """原 q_s=int(alpha*U.a_x dy)；线性 alpha 与速度的乘积逐段精确积分。"""
    if (
        len(y) < 2
        or not np.all(np.diff(y) > 0)
        or not np.all(np.isfinite(a))
        or not np.all(np.isfinite(ux))
    ):
        return np.nan
    bottom_face = y[0] - 0.5 * (y[1] - y[0])
    top_face = y[-1] + 0.5 * (y[-1] - y[-2])
    low = max(float(y_min), bottom_face)
    high = top_face if y_top is None else float(y_top)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.nan
    left, right = np.maximum(low, y[:-1]), np.minimum(high, y[1:])
    valid = right > left
    dy = np.diff(y)[valid]
    f0, f1 = (left[valid] - y[:-1][valid]) / dy, (right[valid] - y[:-1][valid]) / dy
    da, du = np.diff(a)[valid], np.diff(ux)[valid]
    al, ar = a[:-1][valid] + f0 * da, a[:-1][valid] + f1 * da
    ul, ur = ux[:-1][valid] + f0 * du, ux[:-1][valid] + f1 * du
    total = np.sum(
        (right - left)[valid] * (2 * al * ul + al * ur + ar * ul + 2 * ar * ur) / 6
    )
    total += max(0.0, min(high, y[0]) - low) * a[0] * ux[0]
    total += max(0.0, high - max(low, y[-1])) * a[-1] * ux[-1]
    return float(total)


def integrate_signed_crossing(x, e, valid):
    """积分相邻有效点的 e 正/负部分；不跨越 NaN 或零交点。"""
    positive = 0.0
    negative = 0.0
    for i in range(len(x) - 1):
        if not (valid[i] and valid[i + 1]):
            continue
        e0, e1 = e[i], e[i + 1]
        dx = x[i + 1] - x[i]
        if dx <= 0:
            continue
        if e0 * e1 < 0:
            f = abs(e0) / (abs(e0) + abs(e1))
            if e0 > 0:
                positive += e0 * dx * f / 2
                negative += -e1 * dx * (1 - f) / 2
            else:
                negative += -e0 * dx * f / 2
                positive += e1 * dx * (1 - f) / 2
        else:
            average = (e0 + e1) * dx / 2
            if average >= 0:
                positive += average
            else:
                negative -= average
    return positive, negative


class Case:
    """网格只读一次；完整浓度场有限缓存；界面位置及权重缓存为小数组。"""

    def __init__(self, folder, levels=None):
        self.folder = str(folder)
        self.levels = surface_levels if levels is None else levels
        self.X, self.Y, Z = [
            np.asarray(v).ravel() for v in fl.readmesh(self.folder, verbose=False)
        ]
        self.n = len(self.X)
        if len(self.Y) != self.n or len(Z) != self.n:
            raise ValueError("网格坐标长度不一致")
        if np.unique(np.round(Z, round_x)).size != 1:
            raise ValueError("仅适用于 z 方向一个单元的二维算例")
        self.x, group = np.unique(np.round(self.X, round_x), return_inverse=True)
        order = np.lexsort((self.Y, group))
        starts = np.r_[0, np.cumsum(np.bincount(group))]
        self.columns = [order[starts[j] : starts[j + 1]] for j in range(len(self.x))]
        self.ycols = [self.Y[ids] for ids in self.columns]
        if any(len(y) < 2 or not np.all(np.diff(y) > 0) for y in self.ycols):
            raise ValueError("每个 x 列至少需要两个严格递增的 y 网格中心")
        self.surface_cache = {}

    def exists(self, t, field):
        name = Path(self.folder) / f"{float(t):g}" / field
        return name.is_file() or Path(str(name) + ".gz").is_file()

    def scalar(self, t, name):
        a = np.asarray(
            fl.readscalar(self.folder, f"{float(t):g}", name, verbose=False)
        ).ravel()
        if a.size == 1:
            a = np.full(self.n, a[0])
        if a.size != self.n:
            raise ValueError(f"{t:g}/{name} 单元数与网格不一致")
        return a

    @lru_cache(maxsize=3)
    def alpha(self, t):
        return self.scalar(t, "alpha.a")

    @lru_cache(maxsize=None)
    def head(self, t):
        a = self.alpha(t)
        mask = (self.Y > head_y_min) & (a > head_alpha)
        return float(np.max(self.X[mask])) if np.any(mask) else np.nan

    def output_window(self, t):
        distance = self.head(t) - self.x
        distance[np.abs(distance) < 10.0**-round_x] = 0.0
        keep = (distance >= 0) if head_only else np.ones(len(self.x), dtype=bool)
        return distance, keep

    def head_speed(self, t):
        lo, hi = t - time_difference_dt, t + time_difference_dt
        if self.exists(hi, "alpha.a"):
            return (self.head(hi) - self.head(t)) / time_difference_dt
        if self.exists(lo, "alpha.a"):
            return (self.head(t) - self.head(lo)) / time_difference_dt
        return np.nan

    def read_field(self, t, name):
        is_vector = name.startswith("U.")
        values = np.asarray(
            (fl.readvector if is_vector else fl.readfield)(
                self.folder, f"{float(t):g}", name, verbose=False
            )
        )
        supported = (3,) if is_vector else (6, 9)
        if values.ndim == 1 and values.size in supported:
            values = values[:, None]
        if values.ndim != 2:
            raise ValueError(f"{t:g}/{name} 形状异常：{values.shape}")
        if values.shape[0] not in supported or values.shape[1] not in (1, self.n):
            values = values.T
        if values.shape[0] not in supported or values.shape[1] not in (1, self.n):
            raise ValueError(f"{t:g}/{name} 形状异常：{values.shape}")
        if values.shape[1] == 1:
            values = np.broadcast_to(values, (values.shape[0], self.n))
        return values[:2] if is_vector else values

    def read_stresses(self, t):
        fields = []
        for name in ("Taub", "Taua"):
            if self.exists(t, name):
                fields.append(self.read_field(t, name))
            else:
                print(f"t={t:g}: 缺少 {name}，该相应力记为 NaN")
                fields.append(None)
        return fields

    def surfaces(self, t):
        if t not in self.surface_cache:
            a, result = self.alpha(t), {}
            for level in self.levels:
                eta, weight = [np.full(len(self.x), np.nan) for _ in range(2)]
                left = np.zeros(len(self.x), dtype=int)
                right = np.zeros(len(self.x), dtype=int)
                for j, (ids, y) in enumerate(zip(self.columns, self.ycols)):
                    k, f = first_crossing(y, a[ids], level)
                    if k >= 0:
                        left[j], right[j], weight[j] = ids[k], ids[k + 1], f
                        eta[j] = y[k] + f * (y[k + 1] - y[k])
                result[level] = (eta, left, right, weight)
            self.surface_cache[t] = result
        return self.surface_cache[t]

    def surface_dt(self, t, level):
        lo, hi = t - time_difference_dt, t + time_difference_dt
        previous, following = self.exists(lo, "alpha.a"), self.exists(hi, "alpha.a")
        eta = self.surfaces(t)[level][0]
        if previous and following:
            return (self.surfaces(hi)[level][0] - self.surfaces(lo)[level][0]) / (
                2 * time_difference_dt
            )
        if following:
            return (self.surfaces(hi)[level][0] - eta) / time_difference_dt
        if previous:
            return (eta - self.surfaces(lo)[level][0]) / time_difference_dt
        return np.full(len(self.x), np.nan)


def calculate_surface(case, t, level, ua, tau, tau_s=None):
    """同一套算法应用于每个配置的面；字段名在输出时添加 a### 后缀。"""
    surface = case.surfaces(t)[level]
    eta, left, right, f = surface
    slope = x_derivative_on_valid_runs(case.x, eta)
    eta_t = case.surface_dt(t, level)
    usx, usy = ua[:, left] + f * (ua[:, right] - ua[:, left])
    e = usy - usx * slope - eta_t
    normal_factor = np.sqrt(1.0 + slope * slope)
    result = {
        "eta_m": eta,
        "eta_t_m_s": eta_t,
        "e_m_s": e,
        "e_normal_m_s": e / normal_factor,
        "solid_flux_normal_m_s": level * e / normal_factor,
        "ux_m_s": usx,
        "uy_m_s": usy,
    }
    if level in (stress_alpha, STRESS_CONTOUR):
        fluid = sample_stress(tau, surface)
        solid = sample_stress(tau_s, surface)
        plane = [0, 1, 3, 4]
        tau_f = projected_tangent(fluid[plane], slope)
        tau_s_tan = projected_tangent(solid[plane], slope)
        tau_magnitude = np.hypot(tau_s_tan, tau_f)
        if level == stress_alpha:
            result["tau_tangent_hypot_Pa"] = tau_magnitude
            result["shields_tangent"] = (
                tau_magnitude / ((rho_s - rho_f) * g_magnitude * d_m)
            )
        if level == STRESS_CONTOUR:
            result.update(raw_stress_columns(fluid, solid))
            result.update(eta_x=slope, tau_f_tangent_Pa=tau_f, tau_s_tangent_Pa=tau_s_tan)
    return result


def write_profile(path, columns, keep):
    np.savetxt(
        path,
        np.column_stack(list(columns.values()))[keep],
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.12g",
    )


def extract_stress_only():
    case = Case(sol, levels=(STRESS_CONTOUR,))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    completed = 0
    for t in sorted(set(map(float, times))):
        if not case.exists(t, "alpha.a"):
            print(f"t={t:g}: 缺少 alpha.a，跳过")
            continue
        distance, keep = case.output_window(t)
        if not np.any(keep):
            print(f"t={t:g}: 无头部/后方有效列，检查 head_alpha/head_y_min")
            continue
        surface = case.surfaces(t)[STRESS_CONTOUR]
        taub, taua = case.read_stresses(t)
        raw = raw_stress_columns(sample_stress(taub, surface), sample_stress(taua, surface))
        columns = {"x_m": case.x, "distance_behind_head_m": distance, "eta_m_a008": surface[0]}
        columns.update({f"{name}_a008": value for name, value in raw.items()})
        path = out / f"stress_a008_t{t-time_offset:g}.csv"
        write_profile(path, columns, keep)
        print(f"  -> {path}")
        completed += 1
    if not completed:
        raise RuntimeError("没有可输出的时刻；检查路径、times 及头部筛选参数")


def main(stress_only=False):
    if stress_only:
        return extract_stress_only()
    if (
        not 1 <= len(surface_levels) <= 2
        or len(set(surface_levels)) != len(surface_levels)
        or any(not 0 < s < 1 for s in surface_levels)
        or time_difference_dt <= 0
        or stress_alpha not in surface_levels
        or not 0 <= alpha_low <= alpha_high <= 1
        or not 0 < dilute_alpha < alpha_low
        or dilute_upper_mode not in ("dilute_alpha", "domain_top")
        or not np.isfinite(zero_velocity_tol)
        or zero_velocity_tol <= 0
        or not np.isfinite(behind_max)
        or behind_max < 0
    ):
        raise ValueError("检查面阈值、时间间隔及带厚/通量/稀疏层阈值参数")
    case = Case(sol)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    u_expr = "max(U.a_x, 0)" if velocity_weight_positive_only else "U.a_x"
    metadata = {
        "case": sol,
        "surface_levels": list(surface_levels),
        "field_times": list(map(float, times)),
        "time_offset_s": time_offset,
        "difference_dt_s": time_difference_dt,
        "rho_s": rho_s,
        "rho_f": rho_f,
        "d_m": d_m,
        "g_magnitude": g_magnitude,
        "head_only": head_only,
        "head_alpha": head_alpha,
        "head_y_min": head_y_min,
        "alpha_band": [alpha_low, alpha_high],
        "dilute_alpha": dilute_alpha,
        "dilute_upper_mode": dilute_upper_mode,
        "velocity_weight_positive_only": velocity_weight_positive_only,
        "dilute_top_y_m": (
            "upper envelope where alpha.a crosses dilute_alpha (scanned top-down)"
            if dilute_upper_mode == "dilute_alpha"
            else "top cell centre y[-1]"
        ),
        "h_dense_m": "dense layer thickness eta_008 - eta_057",
        "h_dilute_m": "dilute layer thickness dilute_top_y_m - eta_008",
        "mean_alpha_dense": f"velocity-weighted mean alpha in [eta_057, eta_008]: int(alpha*{u_expr} dy) / int({u_expr} dy)",
        "mean_alpha_dilute": f"velocity-weighted mean alpha in [eta_008, dilute_top_y_m]: int(alpha*{u_expr} dy) / int({u_expr} dy)",
        "R_rho": "local dynamic density ratio mean_alpha_dilute / mean_alpha_dense (velocity-weighted)",
        "R_B": "local buoyancy distribution ratio int_{eta_008}^{y_top}(alpha dy) / int_{eta_057}^{y_top}(alpha dy)",
        "R_F": f"local buoyancy/solid flux ratio int_{{eta_008}}^{{y_top}}(alpha*{u_expr} dy) / int_{{eta_057}}^{{y_top}}(alpha*{u_expr} dy)",
        "band_thickness_m": "sum of in-band dy from the bottom up to the first alpha_low hit; linear interpolation between cell centres",
        "band_thickness_zero_vel_m": "second definition: from the zero-velocity position up to the first alpha_low crossing",
        "band_zero_vel_lower_m": "y of the zero-velocity lower bound used by band_thickness_zero_vel_m",
        "band_zero_vel_ux_m_s": "U.a x component interpolated at band_zero_vel_lower_m",
        "band_zero_vel_uy_m_s": "U.a y component interpolated at band_zero_vel_lower_m",
        "band_zero_vel_speed_m_s": "hypot of band_zero_vel_ux_m_s and band_zero_vel_uy_m_s",
        "zero_velocity_tol_m_s": zero_velocity_tol,
        "muI_field": muI_field,
        "muI_levels": [muI_low, muI_high],
        "muI_search_y_min": muI_search_y_min,
        "flux_y_min": flux_y_min,
        "flux_y_top": flux_y_top,
        "stress_alpha_for_unsuffixed_columns": stress_alpha,
        "e_integral_behind_max_m": behind_max,
        "mean_band_Uax": "integral_band(U.a_x dy)/integral_band(dy), no alpha weighting",
        "mean_alpha_u_weighted": "integral_eta057^top(alpha.a*U.a_x dy)/integral_eta057^top(U.a_x dy)",
        "mean_alpha_057_008": "thickness-weighted mean alpha in [eta_057, eta_008]",
        "mean_alpha_008_top": "thickness-weighted mean alpha in [eta_008, top cell centre]",
        "q_s": "integral_eta057^top(alpha.a*U.a_x dy), m2/s",
        "combined_stress": "hypot(t.Taua.n, t.Taub.n); Shields denominator=(rho_s-rho_f)*g*d",
        "shields_denominator_Pa": (rho_s - rho_f) * g_magnitude * d_m,
        "raw_shear_a008": "Fixed-grid signed xy of Taub (fluid) and Taua (solid) at alpha.a=0.08",
        "frobenius_a008": "At alpha.a=0.08 interpolate tensor components first, then take the Frobenius norm",
        "e_integrals": "positive/negative parts of raw e integrated over x, distance in [0,behind_max]",
        "stress": "Taub interpolated and projected on each surface; skin-friction proxy",
        "e": "U.a_y-U.a_x*eta_x-eta_t, unweighted velocity indicator",
        "solid_flux_normal": "surface_alpha*e/sqrt(1+eta_x^2)",
    }
    (out / "two_surfaces_parameters.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    completed = 0
    summaries = []
    for t in sorted(set(map(float, times))):
        missing = [name for name in ("alpha.a", "U.a") if not case.exists(t, name)]
        if missing:
            print(f"t={t:g}: 缺少 {', '.join(missing)}，跳过")
            continue
        a = case.alpha(t)
        head_x = case.head(t)
        head_speed = case.head_speed(t)
        distance, keep = case.output_window(t)
        if not np.any(keep):
            print(f"t={t:g}: 无头部/后方有效列，检查 head_alpha/head_y_min")
            continue
        ua = case.read_field(t, "U.a")
        tau, tau_s = case.read_stresses(t)
        mu_i = case.scalar(t, muI_field) if case.exists(t, muI_field) else None
        if not case.exists(t, muI_field):
            print(f"t={t:g}: 缺少 {muI_field}，对应指标标 NaN")
        mean_ux, thickness, zero_thickness, muI_thickness, q_s = [
            np.full(len(case.x), np.nan) for _ in range(5)
        ]
        zero_lower, zero_ux, zero_uy = [np.full(len(case.x), np.nan) for _ in range(3)]
        mean_alpha_u = np.full(len(case.x), np.nan)
        alpha_band, alpha_top = [np.full(len(case.x), np.nan) for _ in range(2)]
        # [更新] 双层局地分层诊断数组（含速度加权 mean_alpha_dense / mean_alpha_dilute）
        dilute_top_y, h_dense, h_dilute, alpha_dense, alpha_dilute, R_rho, R_B, R_F = [
            np.full(len(case.x), np.nan) for _ in range(8)
        ]
        nsegments = np.zeros(len(case.x), dtype=int)
        for j in np.flatnonzero(keep):
            ids, y = case.columns[j], case.ycols[j]
            ac, uc = a[ids], ua[0, ids]
            mean_ux[j], thickness[j], nsegments[j] = mean_velocity_in_band(
                y, ac, uc, alpha_low, alpha_high
            )
            zero_lower[j], zero_upper, zero_ux[j], zero_uy[j] = (
                zero_velocity_band_bounds(
                    y, ac, ua[0, ids], ua[1, ids], alpha_low, zero_velocity_tol
                )
            )
            if np.isfinite(zero_upper - zero_lower[j]) and zero_upper >= zero_lower[j]:
                zero_thickness[j] = zero_upper - zero_lower[j]
            mean_alpha_u[j] = mean_alpha_weighted_by_velocity(y, ac, uc, alpha_high)
            alpha_band[j], alpha_top[j] = layer_mean_alpha(y, ac, alpha_low, alpha_high)
            (
                dilute_top_y[j],
                h_dense[j],
                h_dilute[j],
                alpha_dense[j],
                alpha_dilute[j],
                R_rho[j],
                R_B[j],
                R_F[j],
            ) = two_layer_stratification_metrics(
                y, ac, uc, alpha_low, alpha_high, dilute_alpha,
                upper_mode=dilute_upper_mode,
                positive_u_only=velocity_weight_positive_only,
            )
            q_s[j] = integrate_alpha_velocity_column(y, ac, uc, alpha_high)
            if mu_i is not None:
                muI_thickness[j] = crossing_thickness(
                    y, mu_i[ids], muI_low, muI_high, muI_search_y_min
                )
        data = {
            "x_m": case.x,
            "distance_behind_head_m": distance,
            "head_x_m": np.full(len(case.x), head_x),
            "head_speed_m_s": np.full(len(case.x), head_speed),
            "mean_Uax_m_s": mean_ux,
            "mean_Uax_minus_head_m_s": mean_ux - head_speed,
            "mean_alpha_u_weighted": mean_alpha_u,
            "mean_alpha_057_008": alpha_band,
            "mean_alpha_008_top": alpha_top,
            # [更新] 速度加权双层均浓与分层判据列
            "dilute_top_y_m": dilute_top_y,
            "h_dense_m": h_dense,
            "h_dilute_m": h_dilute,
            "mean_alpha_dense": alpha_dense,
            "mean_alpha_dilute": alpha_dilute,
            "R_rho": R_rho,
            "R_B": R_B,
            "R_F": R_F,
            "band_thickness_m": thickness,
            "band_thickness_zero_vel_m": zero_thickness,
            "band_zero_vel_lower_m": zero_lower,
            "band_zero_vel_ux_m_s": zero_ux,
            "band_zero_vel_uy_m_s": zero_uy,
            "band_zero_vel_speed_m_s": np.hypot(zero_ux, zero_uy),
            "muI_thickness_m": muI_thickness,
            "q_s_m2_s": q_s,
        }
        summary = {
            "time_field_s": t,
            "time_display_s": t - time_offset,
            "head_x_m": head_x,
            "head_speed_m_s": head_speed,
        }
        for level in surface_levels:
            tag = f"a{round(100*level):03d}"
            result = calculate_surface(case, t, level, ua, tau, tau_s)
            data.update({f"{name}_{tag}": value for name, value in result.items()})
            e = result["e_m_s"][keep]
            integrate_mask = (
                (distance >= 0)
                & (distance <= behind_max)
                & np.isfinite(result["e_m_s"])
            )
            E_up, D_down = integrate_signed_crossing(
                case.x, result["e_m_s"], integrate_mask
            )
            summary.update(
                {
                    f"E_up_m2_s_{tag}": E_up,
                    f"D_down_m2_s_{tag}": D_down,
                    f"e_valid_points_{tag}": int(np.isfinite(e).sum()),
                }
            )
            if level == stress_alpha:
                data["tau_tangent_hypot_Pa"] = result["tau_tangent_hypot_Pa"]
                data["shields_tangent"] = result["shields_tangent"]
            print(
                f"  t={t-time_offset:g} (场 {t:g}) alpha={level:g}: "
                f"e有效={np.isfinite(e).sum()}, "
                f"E_up={E_up:.6g}, D_down={D_down:.6g} m2/s"
            )
        summaries.append(summary)
        target = out / f"e_comparison_t{t-time_offset:g}.csv"
        write_profile(target, data, keep)
        completed += 1
        print(f"  -> {target}")
    if not completed:
        raise RuntimeError("没有可输出的时刻；检查路径、times 及头部筛选参数")
    np.savetxt(
        out / "two_surfaces_summary.csv",
        [list(row.values()) for row in summaries],
        delimiter=",",
        header=",".join(summaries[0]),
        comments="",
        fmt="%.12g",
    )
    print(f"完成：{completed} 张完整指标 CSV 及 1 张 e 积分汇总表。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SedFoam 界面后处理")
    parser.add_argument(
        "--stress-only",
        action="store_true",
        help="仅提取 alpha_s=0.08 等值线上的两相 xy 剪应力与张量模",
    )
    main(stress_only=parser.parse_args().stress_only)