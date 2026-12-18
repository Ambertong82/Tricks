"""单时刻等值面几何提取、两相切向剪应力投影与 Shields 数（不含时间差分 e）。"""

import numpy as np


def first_crossing(y: np.ndarray, a: np.ndarray, level: float) -> tuple[int, float]:
    """从底部连续浓床向上找首个 < level 的交点；返回 (下侧下标, 线性插值权重)。"""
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


def x_derivative_on_valid_runs(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    """在连续有限段上求 d(eta)/dx，不跨越 NaN 缺口。"""
    deriv = np.full(len(x), np.nan)
    valid = np.isfinite(values)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start >= 2:
            deriv[start:stop] = np.gradient(
                values[start:stop], x[start:stop], edge_order=2 if stop - start >= 3 else 1
            )
    return deriv


def sample_stress(field: np.ndarray | None, surface: tuple) -> np.ndarray:
    """在等值线上插值应力张量，返回 (9, nx)，顺序 xx,xy,xz,yx,yy,yz,zx,zy,zz。"""
    eta, left, right, weight = surface
    if field is None:
        return np.full((9, eta.size), np.nan)
    lower, upper = field[:, left], field[:, right]
    with np.errstate(invalid="ignore"):
        sampled = lower + weight * (upper - lower)
    sampled[:, weight == 0.0] = lower[:, weight == 0.0]
    sampled[:, weight == 1.0] = upper[:, weight == 1.0]
    sampled[~np.isfinite(sampled)] = np.nan
    if sampled.shape[0] == 6:
        sampled = sampled[[0, 1, 2, 1, 3, 4, 2, 4, 5]]
    return sampled


def projected_tangent(plane: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """二维界面切向投影 t·Tau·n；plane 行顺序为 xx, xy, yx, yy。"""
    xx, xy, yx, yy = plane
    m = slope
    return (-m * xx + xy - m * m * yx + m * yy) / (1.0 + m * m)


def raw_stress_columns(fluid: np.ndarray, solid: np.ndarray) -> dict[str, np.ndarray]:
    """提取固定网格 xy 剪应力及 Frobenius 范数。"""
    f_xy, s_xy = fluid[1], solid[1]
    return {
        "tau_f_xy_Pa": f_xy,
        "tau_s_xy_Pa": s_xy,
        "tau_f_abs_xy_Pa": np.abs(f_xy),
        "tau_s_abs_xy_Pa": np.abs(s_xy),
        "tau_xy_hypot_Pa": np.hypot(f_xy, s_xy),
        # "tau_f_frobenius_Pa": np.linalg.norm(fluid, axis=0),
        # "tau_s_frobenius_Pa": np.linalg.norm(solid, axis=0),
    }


def calculate_surface_geometry_stress(x: np.ndarray, surface: tuple, level: float,
                                      taub: np.ndarray | None, taua: np.ndarray | None,
                                      cfg) -> dict[str, np.ndarray]:
    """计算单时刻等值面高程 eta 及（stress_levels 中）坡度、两相切向剪应力与 Shields 数。"""
    eta = surface[0]
    res = {"eta_m": eta}
    if level in cfg.stress_levels:
        slope = x_derivative_on_valid_runs(x, eta)
        fluid = sample_stress(taub, surface)
        solid = sample_stress(taua, surface)
        plane = [0, 1, 3, 4]
        tau_f = projected_tangent(fluid[plane], slope)
        tau_s = projected_tangent(solid[plane], slope)
        tau_mag = np.hypot(tau_s, tau_f)
        res["tau_tangent_hypot_Pa"] = tau_mag
        res["shields_tangent"] = tau_mag / cfg.shields_denominator_pa
        res.update(raw_stress_columns(fluid, solid))
        res.update(eta_x=slope, tau_f_tangent_Pa=tau_f, tau_s_tangent_Pa=tau_s)
    return res