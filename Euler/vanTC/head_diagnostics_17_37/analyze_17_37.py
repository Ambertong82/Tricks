"""Analyze the supplied SedFoam postprocessing CSVs, retaining their definitions.

Run: python analyze_17_37.py
     （默认读写都用 output_dir；可用 --data-dir / --out-dir 覆盖）
All analyses intentionally stop at 37 s. No OpenFOAM fields are required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

TIMES = list(range(4, 34, 2))
COLUMNS = [
    "band_thickness_m", "muI_thickness_m", "q_s_m2_s",
    "shields_tangent", "mean_Uax_minus_head_m_s", "e_positive_up_m_s",
]
output_dir = "/home/amber/postpro/Scour/vanTC/shields/alpha_band_shear_shields316test1e-5"


def rho(a: pd.Series, b: pd.Series) -> float:
    good = a.notna() & b.notna()
    return float(a[good].corr(b[good], method="spearman")) if good.sum() > 3 else np.nan


def exchange_integrals(df: pd.DataFrame) -> tuple[float, float, float]:
    """Erosion, deposition magnitude, signed net over x (all m2/s)."""
    z = df.sort_values("x_m")
    if len(z) < 2:
        return (np.nan, np.nan, np.nan)
    x, e = z.x_m.to_numpy(), z.e_positive_up_m_s.to_numpy()
    positive = float(np.trapz(np.maximum(e, 0), x))
    negative = float(np.trapz(np.maximum(-e, 0), x))
    return positive, negative, positive - negative


def median_x(df: pd.DataFrame, column: str) -> float:
    """返回 column 的中位数所对应的 x_m。

    按 column 排序取正中间的行：奇数行就是该行的 x；偶数行中位数落在中间
    两行之间，取这两行 x 的中点。NaN 行先剔除。
    """
    z = df[["x_m", column]].dropna().sort_values(column)
    n = len(z)
    if n == 0:
        return np.nan
    if n % 2:
        return float(z.x_m.iloc[n // 2])
    return float(0.5 * (z.x_m.iloc[n // 2 - 1] + z.x_m.iloc[n // 2]))


def upward_exchange_centroid(df: pd.DataFrame) -> float:
    z = df.sort_values("x_m")
    x = z.x_m.to_numpy()
    w = np.maximum(z.e_positive_up_m_s.to_numpy(), 0)
    area = np.trapz(w, x) if len(z) >= 2 else 0
    return (float(np.trapz(z.distance_behind_head_m.to_numpy() * w, x) / area)
            if area > 1e-6 else np.nan)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path(output_dir))
    p.add_argument("--out-dir", type=Path, default=Path(output_dir))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    stats = []
    for t in TIMES:
        df = pd.read_csv(args.data_dir / f"band_speed_bed_exchange_t{t}.csv")
        data[t] = df
        s = df.distance_behind_head_m
        active = df[(df.x_m >= 0.3)].copy()
        near = df[(df.x_m >= 0.3)& (s > 0.01) & (s <= 0.5)].copy()
        mid = df[(df.x_m >= 0.3) & (s > 0.5) & (s <= 1.0)].copy()
        wetted = df[(df.x_m >= 0.3) & (s >= 0.01) &
                   (df.x_m < df.head_x_m.iloc[0])].copy()
        peak = active.loc[active.band_thickness_m.idxmax()]
        n_up, n_down, n_net = exchange_integrals(near)
        m_up, m_down, m_net = exchange_integrals(mid)
        w_up, w_down, w_net = exchange_integrals(wetted)
        stats.append({
            "t_s": t,
            "head_x_m": float(df.head_x_m.iloc[0]),
            "head_speed_from_original_code_m_s": float(df.head_speed_m_s.iloc[0]),
            # "peak_band_x_m": peak.x_m,
            # "peak_distance_behind_head_m": peak.distance_behind_head_m,
            # "peak_band_thickness_mm": 1000 * peak.band_thickness_m,
            # "peak_band_relative_speed_m_s": peak.mean_Uax_minus_head_m_s,
            # "active_upward_exchange_centroid_distance_m":
            #     upward_exchange_centroid(active),
            # "near_head_n_columns": len(near),
            "near_head_band_median_mm": 1000 * near.band_thickness_m.median(),
            "near_head_band_median_x_m": median_x(near, "band_thickness_m"),
            "near_head_muI_median_mm": 1000 * near.muI_thickness_m.median(),
            "near_head_muI_median_x_m": median_x(near, "muI_thickness_m"),
            "near_head_q_total_median_m2_s": near.q_s_m2_s.median(),
            "near_head_q_total_median_x_m": median_x(near, "q_s_m2_s"),
            "near_head_shields_median": near.shields_tangent.median(),
            "near_head_shields_median_x_m": median_x(near, "shields_tangent"),
            "near_head_relative_speed_positive_fraction":
                float((near.mean_Uax_minus_head_m_s > 0).mean()),
            # "near_head_e_positive_integral_m2_s": n_up,
            # "near_head_e_negative_magnitude_integral_m2_s": n_down,
            # "near_head_e_net_integral_m2_s": n_net,
            # "mid_head_e_positive_integral_m2_s": m_up,
            # "mid_head_e_negative_magnitude_integral_m2_s": m_down,
            # "mid_head_e_net_integral_m2_s": m_net,
            # "wetted_e_positive_integral_m2_s": w_up,
            # "wetted_e_negative_magnitude_integral_m2_s": w_down,
            # "wetted_e_net_integral_m2_s": w_net,
            # "active_rho_band_q_total": rho(active.band_thickness_m, active.q_s_m2_s),
            # "active_rho_band_muI": rho(active.band_thickness_m, active.muI_thickness_m),
            # "active_rho_shields_q_total": rho(active.shields_tangent, active.q_s_m2_s),
            # "active_rho_band_e": rho(active.band_thickness_m, active.e_positive_up_m_s),
        })
    summary = pd.DataFrame(stats)
    summary.to_csv(args.out_dir / "summary_17_37.csv", index=False,
                   float_format="%.9g")

    # Preserve every supplied local e(x,t) value and mark exactly which rows
    # enter each spatial integral. This is a selection of source columns only.
    # local = pd.concat(
    #     [data[t][["x_m", "distance_behind_head_m", "e_positive_up_m_s"]]
    #      .assign(t_s=t) for t in TIMES], ignore_index=True)
    # s = local.distance_behind_head_m
    # interior = local.x_m >= 0.1
    # local["near_window"] = interior & s.between(0.05, 0.35)
    # local["rear_window"] = interior & (s > 0.35) & (s <= 0.80)
    # local["exposed_bed_window"] = interior & (s >= 0.03)
    # local = local[["t_s", "x_m", "distance_behind_head_m", "e_positive_up_m_s",
    #                "near_window", "rear_window", "exposed_bed_window"]]
    # local.to_csv(output_dir / "e_local_17_37.csv", index=False,
    #              float_format="%.10g")

    # plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
    #                      "axes.spines.right": False, "figure.dpi": 140})

    # # # Both maps use the same distance-behind-head interpolation. The plotted
    # # # snapshots are exactly the eleven supplied times, without intermediate data.
    # dist = np.arange(0.03, 0.801, 0.005)
    # maps = {name: np.full((len(TIMES), len(dist)), np.nan) for name in COLUMNS}
    # for row, t in enumerate(TIMES):
    #     df = data[t]
    #     z = df[(df.x_m >= 0.3)]
    #     z = z.sort_values("distance_behind_head_m")
    #     for name in COLUMNS:
    #         good = z[["distance_behind_head_m", name]].dropna()
    #         if len(good) < 2:
    #             continue
    #         v = np.interp(dist, good.distance_behind_head_m, good[name],
    #                       left=np.nan, right=np.nan)
    #         v[(dist < good.distance_behind_head_m.min()) |
    #           (dist > good.distance_behind_head_m.max())] = np.nan
    #         maps[name][row] = v

    # fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    # pic = axs[0, 0].pcolormesh(
    #     dist, TIMES, maps["e_positive_up_m_s"] * 1000,
    #     shading="nearest", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
    # fig.colorbar(pic, ax=axs[0, 0], shrink=0.82, extend="both",
    #              label="e (mm/s; positive = upward)")
    # axs[0, 0].set_title("Signed exchange across the moving phi=0.57 contour")
    # pic = axs[0, 1].pcolormesh(
    #     dist, TIMES, maps["band_thickness_m"] * 1000, shading="nearest",
    #     cmap="Blues", vmin=0, vmax=22)
    # fig.colorbar(pic, ax=axs[0, 1], shrink=0.82, extend="max", label="Thickness (mm)")
    # axs[0, 1].set_title("Concentration-band thickness: existing definition")
    # for ax in axs[0]:
    #     ax.set(xlabel="Distance behind head (m)", ylabel="Time (s)",
    #            xlim=(0, 0.8), ylim=(min(TIMES) - 1, max(TIMES) + 1))
    #     ax.set_facecolor("#ededed")

    # scale = 1e6  # m2/s -> 10^-6 m2/s
    # ax = axs[1, 0]
    # ax.plot(summary.t_s, summary.near_head_e_positive_integral_m2_s * scale,
    #         "o-", color="#b84236", label="Upward (+)")
    # ax.plot(summary.t_s, -summary.near_head_e_negative_magnitude_integral_m2_s * scale,
    #         "o-", color="#35698d", label="Downward (-)")
    # ax.plot(summary.t_s, summary.near_head_e_net_integral_m2_s * scale,
    #         "ko-", label="Net")
    # ax.axhline(0, color="#777777", lw=0.8)
    # ax.set(xlabel="Time (s)", ylabel="Integrated exchange (10^-6 m2/s)",
    #        title="0.05-0.35 m behind head: separate erosion and deposition")
    # ax.legend(frameon=False, fontsize=8, loc="upper left")
    # ax = axs[1, 1]
    # for col, lab, clr in [
    #     ("near_head_e_net_integral_m2_s", "Near: 0.05-0.35 m", "#b84236"),
    #     ("mid_head_e_net_integral_m2_s", "Rear: 0.35-0.80 m", "#35698d"),
    #     ("wetted_e_net_integral_m2_s", "Exposed bed: x>=0.10 m", "#333333"),
    # ]:
    #     ax.plot(summary.t_s, summary[col] * scale, "o-", label=lab, color=clr)
    # ax.axhline(0, color="#777777", lw=0.8)
    # ax.set(xlabel="Time (s)", ylabel="Net exchange (10^-6 m2/s)",
    #        title="Local net erosion and deposition can coexist")
    # ax.legend(frameon=False, fontsize=8, loc="upper left")
    # for ax in axs[1]:
    #     ax.grid(alpha=0.18)
    #     ax.set_xticks(TIMES[::2])
    # fig.savefig(args.out_dir / "exchange_17_37.png", dpi=190)
    # plt.close(fig)

    # # Local profiles make the signed input e(x,t) to the integrals inspectable;
    # # four groups retain legible vertical scales, with all 11 times displayed.
    # groups = [list(g) for g in np.array_split(TIMES, 4)]
    # fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True,
    #                         constrained_layout=True)
    # for ax, group in zip(axs, groups):
    #     ax.axvspan(0.05, 0.35, color="#d4e9f2", alpha=0.55,
    #                label="Near-head integration window")
    #     ax.axhline(0, color="#333333", lw=0.8)
    #     for t in group:
    #         z = data[t]
    #         z = z[(z.x_m >= 0.1) &
    #               z.distance_behind_head_m.between(0.03, 0.80)]
    #         z = z.sort_values("distance_behind_head_m")
    #         ax.plot(z.distance_behind_head_m,
    #                 1000 * z.e_positive_up_m_s, lw=1.3, label=f"{t} s")
    #     ax.set_ylabel("Local e (mm/s)")
    #     ax.set_title(f"Actual snapshots: {', '.join(map(str, group))} s", fontsize=10)
    #     ax.grid(alpha=0.17)
    #     ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=4)
    # axs[-1].set(xlabel="Distance behind head (m)", xlim=(0.03, 0.80))
    # fig.savefig(args.out_dir / "local_e_profiles_17_37.png", dpi=190)
    # plt.close(fig)

    # fig, axs = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    # late = summary[summary.t_s >= 29]
    # points = axs[0, 0].scatter(
    #     summary.t_s, summary.peak_distance_behind_head_m,
    #     c=summary.peak_band_thickness_mm, cmap="Blues", s=60,
    #     vmin=0, vmax=22, edgecolor="black", lw=0.35,
    #     label="Band-thickness peak (11 snapshots)")
    # axs[0, 0].scatter(summary.t_s,
    #                   summary.active_upward_exchange_centroid_distance_m,
    #                   c="#b84236", marker="^", s=42,
    #                   label="Upward-exchange centroid")
    # fig.colorbar(points, ax=axs[0, 0], shrink=0.8, label="Peak thickness (mm)")
    # axs[0, 0].set(xlabel="Time (s)", ylabel="Distance behind head (m)",
    #               title="Observed band peak and upward-exchange position")
    # axs[0, 0].legend(frameon=False, fontsize=7, loc="upper right")

    # ax = axs[0, 1]
    # ax.plot(summary.t_s, summary.near_head_e_net_integral_m2_s * 1e6,
    #         "o-", c="#b84236", label="Net exchange")
    # ax.set(xlabel="Time (s)", ylabel="Net exchange (10^-6 m2/s)",
    #        title="Near-head net exchange and concentration-band thickness")
    # ax2 = ax.twinx()
    # ax2.plot(summary.t_s, summary.near_head_band_median_mm,
    #          "s--", c="#385f89", label="Concentration-band thickness")
    # ax2.set_ylabel("Median band thickness (mm)")
    # ax.legend(loc="upper left", frameon=False, fontsize=8)
    # ax2.legend(loc="upper center", frameon=False, fontsize=8)

    # ax = axs[1, 0]
    # ax.plot(summary.t_s, summary.near_head_e_net_integral_m2_s * 1e6,
    #         "o-", c="#b84236", label="Net exchange")
    # ax.set(xlabel="Time (s)", ylabel="Net exchange (10^-6 m2/s)",
    #        title="Near-head net exchange and full-column flux")
    # ax2 = ax.twinx()
    # ax2.plot(summary.t_s, summary.near_head_q_total_median_m2_s * 1e4,
    #          "s--", c="#85622e", label="Full-column sediment flux")
    # ax2.set_ylabel("Median full-column flux (10^-4 m2/s)")
    # ax.legend(loc="upper left", frameon=False, fontsize=8)
    # ax2.legend(loc="upper center", frameon=False, fontsize=8)

    # ax = axs[1, 1]
    # ax.plot(summary.t_s, summary.near_head_shields_median,
    #         "s--", c="#385f89", label="Shields")
    # ax.set(xlabel="Time (s)", ylabel="Median Shields indicator",
    #        title="Near-head Shields and muI-band thickness")
    # ax2 = ax.twinx()
    # ax2.plot(summary.t_s, summary.near_head_muI_median_mm,
    #          "o-", c="#614273", label="muI-band thickness")
    # ax2.set_ylabel("Median muI-band thickness (mm)")
    # ax.legend(loc="upper left", frameon=False, fontsize=8)
    # ax2.legend(loc="upper center", frameon=False, fontsize=8)
    # for ax in axs.flat:
    #     ax.grid(alpha=0.18)
    #     ax.set_xticks(TIMES[::2])
    # fig.savefig(args.out_dir / "all_times_relationships_17_37.png", dpi=190)
    # plt.close(fig)

    # p1 = summary.iloc[-1]
    # earlier = summary[summary.t_s == p1.t_s - 8]
    # p0 = earlier.iloc[0] if len(earlier) else summary.iloc[0]
    # span = p1.t_s - p0.t_s
    # print("Loaded times:", TIMES)
    # print(f"Peak distance, {p0.t_s:g} -> {p1.t_s:g} s:",
    #       p0.peak_distance_behind_head_m,
    #       "->", p1.peak_distance_behind_head_m, "m")
    # print(f"Peak speed {p0.t_s:g}-{p1.t_s:g}:",
    #       (p1.peak_band_x_m - p0.peak_band_x_m) / span,
    #       "m/s; head speed:", (p1.head_x_m - p0.head_x_m) / span, "m/s")
    # print("Late-time per-snapshot Spearman band-flux:",
    #       late.active_rho_band_q_total.round(3).tolist())
    # print("Late-time per-snapshot Spearman band-muI:",
    #       late.active_rho_band_muI.round(3).tolist())
    # print("Late-time per-snapshot Spearman Shields-flux:",
    #       late.active_rho_shields_q_total.round(3).tolist())
    # print("Near-head net exchange by time (10^-6 m2/s):",
    #       list(zip(TIMES, (summary.near_head_e_net_integral_m2_s * 1e6).round(1))))


if __name__ == "__main__":
    main()