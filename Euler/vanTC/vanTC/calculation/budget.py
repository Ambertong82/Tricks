"""基于雷诺输运定理的精确控制体固相通量收支（含三层守恒残差自检）。"""

import numpy as np

_trapz = getattr(np, "trapezoid", np.trapz)


def compute_control_volume_budget(
    snapshots: list[dict], x_grid: np.ndarray,
    x0_target: float = 0.30, x1_target: float | None = None,
) -> list[dict]:
    """计算固定控制体 [x0, x1] 在相邻输出时刻区间内的精确净界面固相交换通量 (m^2/s)。

      Q_bed_net = [F_bed(x0) - F_bed(x1)] - dV_bed/dt   (>0: 底床净侵蚀进入致密层)
      Q_int_net = [F_U(x0)   - F_U(x1)  ] - dV_U/dt     (>0: 上层净沉降进入致密层)
      Q_L_net   = dV_L/dt - [F_L(x0) - F_L(x1)]         (致密层总净垂向收支)
      residual  = (Q_bed_net + Q_int_net) - Q_L_net     (理论为 0，用于守恒验收)
    """
    if len(snapshots) < 2:
        return []
    j0 = int(np.argmin(np.abs(x_grid - x0_target)))
    j1 = (len(x_grid) - 1) if x1_target is None else int(np.argmin(np.abs(x_grid - x1_target)))
    if j1 <= j0:
        raise ValueError(f"控制体范围无效: x0={x_grid[j0]}, x1={x_grid[j1]}")

    x0, x1 = float(x_grid[j0]), float(x_grid[j1])
    xs = x_grid[j0 : j1 + 1]

    vols = [
        dict(
            time_s=float(s["time_display_s"]),
            V_bed=float(_trapz(s["I_bed"][j0 : j1 + 1], xs)),
            V_L=float(_trapz(s["I_L"][j0 : j1 + 1], xs)),
            V_U=float(_trapz(s["I_U_all"][j0 : j1 + 1], xs)),
            F_bed_in=float(s["F_bed"][j0] - s["F_bed"][j1]),
            F_L_in=float(s["F_L"][j0] - s["F_L"][j1]),
            F_U_in=float(s["F_U_all"][j0] - s["F_U_all"][j1]),
        )
        for s in sorted(snapshots, key=lambda item: item["time_display_s"])
    ]

    rows = []
    for a, b in zip(vols, vols[1:]):
        dt = b["time_s"] - a["time_s"]
        fb = 0.5 * (a["F_bed_in"] + b["F_bed_in"])
        fl = 0.5 * (a["F_L_in"] + b["F_L_in"])
        fu = 0.5 * (a["F_U_in"] + b["F_U_in"])

        dV_bed = (b["V_bed"] - a["V_bed"]) / dt
        dV_L = (b["V_L"] - a["V_L"]) / dt
        dV_U = (b["V_U"] - a["V_U"]) / dt

        q_bed = fb - dV_bed
        q_int = fu - dV_U
        q_L = dV_L - fl
        rows.append(dict(
            time_start_s=a["time_s"],
            time_end_s=b["time_s"],
            time_mid_s=0.5 * (a["time_s"] + b["time_s"]),
            dt_s=dt,
            x0_m=x0,
            x1_m=x1,
            Q_bed_net_m2_s=q_bed,
            Q_int_net_m2_s=q_int,
            Q_L_net_m2_s=q_L,
            F_L_in_m2_s=fl,
            dV_L_dt_m2_s=dV_L,
            mass_residual_m2_s=(q_bed + q_int) - q_L,
        ))
    return rows