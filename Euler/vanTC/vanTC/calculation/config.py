"""全局配置与参数校验（日常切换算例只需修改此文件或使用命令行参数覆盖）。"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class PostConfig:
    # ---- 算例路径与时间 ----
    sol: str = "/media/amber/Elements/Scour/vanTC/equalibrium/case1031_18"
    output_dir: str = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields3118"
    times: tuple[float, ...] = field(default_factory=lambda: tuple(map(float, np.arange(17, 55, 2))))
    time_offset: float = 15.0               # 显示时间 = 原始场时间 - time_offset
    bed_ref_field_time: float | None = None # 初始床面场时间；None=自动尝试 time_offset -> 0 -> 首帧未扰动床面

    # ---- 网格与头部窗口 ----
    round_x: int = 9
    head_only: bool = True                  # CSV 是否只输出头部及后方（控制体收支始终用全流场）
    head_alpha: float = 1e-5
    head_y_min: float = -0.015

    # ---- 双层界面与分层口径 ----
    surface_levels: tuple[float, ...] = (0.08, 0.57)
    alpha_low: float = 0.08
    alpha_high: float = 0.57
    dilute_alpha: float = 1e-5
    dilute_upper_mode: str = "dilute_alpha" # "dilute_alpha" 或 "domain_top"
    velocity_weight_positive_only: bool = True

    # ---- 带厚、流变与应力口径 ----
    zero_velocity_tol: float = 5e-4         # |U.a| 低于此值视为静止 (m/s)
    muI_field: str = "muI"
    muI_low: float = 0.41
    muI_high: float = 0.85
    muI_search_y_min: float = -0.05
    stress_alpha: float = 0.08
    stress_contour: float = 0.08
    stress_levels: tuple[float, ...] = (0.08, 0.57)  # 计算切向应力/Shields 的等值面（a008 与 a057）

    # ---- 控制体窗口与颗粒物性 ----
    cv_x0_m: float = 0.30                   # 雷诺输运控制体左边界 x0 (m)，剔除近入口冲刷区
    cv_x1_m: float | None = None            # 控制体右边界 x1 (m)，None=计算域最右列
    d_m: float = 0.1e-3
    rho_s: float = 1530.0
    rho_f: float = 1000.0
    g_magnitude: float = 9.81

    @property
    def shields_denominator_pa(self) -> float:
        return (self.rho_s - self.rho_f) * self.g_magnitude * self.d_m

    def validate(self) -> None:
        if not (1 <= len(self.surface_levels) <= 2) or len(set(self.surface_levels)) != len(self.surface_levels):
            raise ValueError("surface_levels 必须包含 1 或 2 个互异的等值面阈值")
        if any(not 0.0 < s < 1.0 for s in self.surface_levels):
            raise ValueError("surface_levels 必须在 (0, 1) 内")
        if self.stress_alpha not in self.surface_levels:
            raise ValueError("stress_alpha 必须包含在 surface_levels 中")
        if not set(self.stress_levels) <= set(self.surface_levels):
            raise ValueError("stress_levels 必须全部包含在 surface_levels 中")
        if not (0.0 < self.dilute_alpha < self.alpha_low <= self.alpha_high <= 1.0):
            raise ValueError("需满足 0 < dilute_alpha < alpha_low <= alpha_high <= 1")
        if self.dilute_upper_mode not in ("dilute_alpha", "domain_top"):
            raise ValueError(f"未知的 dilute_upper_mode: {self.dilute_upper_mode}")
        if not (np.isfinite(self.zero_velocity_tol) and self.zero_velocity_tol > 0.0):
            raise ValueError("zero_velocity_tol 必须为正有限数")

    def to_metadata(self, bed_ref_source: str = "") -> dict:
        u_expr = "max(U.a_x, 0)" if self.velocity_weight_positive_only else "U.a_x"
        return {
            "case": self.sol,
            "surface_levels": list(self.surface_levels),
            "stress_levels": list(self.stress_levels),
            "field_times": list(self.times),
            "time_offset_s": self.time_offset,
            "bed_ref_source": bed_ref_source,
            "rho_s": self.rho_s,
            "rho_f": self.rho_f,
            "d_m": self.d_m,
            "g_magnitude": self.g_magnitude,
            "head_only": self.head_only,
            "head_alpha": self.head_alpha,
            "head_y_min": self.head_y_min,
            "alpha_band": [self.alpha_low, self.alpha_high],
            "dilute_alpha": self.dilute_alpha,
            "dilute_upper_mode": self.dilute_upper_mode,
            "velocity_weight_positive_only": self.velocity_weight_positive_only,
            "two_layer_partition": "strict concentration bands (bed: >0.57, dense: [0.08,0.57], dilute: <0.08)",
            "mean_alpha_dense": f"flux-weighted |U.a_x| mean alpha in dense band [{self.alpha_low}, {self.alpha_high}]",
            "mean_alpha_dilute": f"flux-weighted {u_expr} mean alpha in active dilute band",
            "R_rho": "mean_alpha_dilute / mean_alpha_dense",
            "R_B": "I_U_active / (I_L + I_U_active)",
            "R_F": f"F_U_pos / (F_L_pos + F_U_pos) using {u_expr}",
            "E_bed_cum_m": "cumulative net bed erosion solid volume per unit area: I_bed_ref - I_bed",
            "cv_window_m": [self.cv_x0_m, self.cv_x1_m],
            "zero_velocity_tol_m_s": self.zero_velocity_tol,
            "shields_denominator_Pa": self.shields_denominator_pa,
        }