from pathlib import Path
import fluidfoam as fl
import numpy as np

CASE_DIR = "/media/amber/Elements/Scour/vanTC/equalibrium/case1031_19"  # 改为 Case 3 路径
TIME_OFFSET = 15.0
DISP_TIMES = (30.0, 32.0, 34.0, 36.0)
HEAD_ALPHA = 1e-5
HEAD_Y_MIN = -0.015

def read_vec(folder, t_str, name, n):
    v = np.asarray(fl.readvector(folder, t_str, name, verbose=False), dtype=float)
    if v.ndim == 2 and v.shape[1] == 3 and v.shape[0] == n:
        v = v.T
    return v[:2]

X, Y, _ = [np.asarray(v, dtype=float).ravel() for v in fl.readmesh(CASE_DIR, verbose=False)]
n = len(X)
y_bot = float(Y.min())

# 1. 取 t_disp = 30 s 作为突变前基准床层掩膜 (alpha > 0.57)
t0_str = f"{DISP_TIMES[0] + TIME_OFFSET:g}"
a_prev = np.asarray(fl.readscalar(CASE_DIR, t0_str, "alpha.a", verbose=False), dtype=float).ravel()
bed_prev = a_prev > 0.57

print(f"网格底壁中心 y_bot = {y_bot:.5f} m | 基准 t={DISP_TIMES[0]:g}s 床层单元数 = {bed_prev.sum()}")
print("-" * 108)

for td in DISP_TIMES:
    tf = td + TIME_OFFSET
    ts = f"{tf:g}"
    if not ((Path(CASE_DIR) / ts / "alpha.a").is_file() or (Path(CASE_DIR) / ts / "alpha.a.gz").is_file()):
        print(f"t={td:g}s (场 {ts}s): 缺少文件，跳过")
        continue

    a = np.asarray(fl.readscalar(CASE_DIR, ts, "alpha.a", verbose=False), dtype=float).ravel()
    ua = read_vec(CASE_DIR, ts, "U.a", n)
    speed = np.hypot(ua[0], ua[1])

    # 读取可选颗粒摩擦压力 pff（若存在）
    pff = None
    for pname in ("pff", "pa"):
        if (Path(CASE_DIR) / ts / pname).is_file() or (Path(CASE_DIR) / ts / f"{pname}.gz").is_file():
            pff = np.asarray(fl.readscalar(CASE_DIR, ts, pname, verbose=False), dtype=float).ravel()
            break

    head_mask = (Y > HEAD_Y_MIN) & (a > HEAD_ALPHA)
    head_x = float(X[head_mask].max()) if np.any(head_mask) else np.nan

    # 本时刻相比基准(30s)跌穿 0.57 的原床层单元
    dropped = bed_prev & (a <= 0.57)
    drop_behind = dropped & (X <= head_x + 0.05)
    drop_ahead = dropped & (X > head_x + 0.10)

    # 检查是否已经冲穿动床触底（底壁最下层单元出现 alpha <= 0.57）
    bottom_cells = Y <= (y_bot + 1e-4)
    exposed_bottom = bottom_cells & (a <= 0.57) & (X >= 0.30)

    print(
        f"t={td:4.1f}s (场 {tf:4.1f}s) | head_x={head_x:.3f}m | "
        f"全局 alpha=[{a.min():.4f}, {a.max():.4f}] | 触底暴露单元(x>=0.3m)={exposed_bottom.sum()}"
    )
    for tag, m in (("头部及后方跌穿", drop_behind), ("头部前方静床跌穿", drop_ahead)):
        if np.any(m):
            pff_msg = f" | med(pff)={np.median(pff[m]):.2e}" if pff is not None else ""
            print(
                f"   [{tag:8s}] n={m.sum():6d} | x=[{X[m].min():.2f}, {X[m].max():.2f}]m | "
                f"alpha: med={np.median(a[m]):.4f}, p10={np.percentile(a[m], 10):.4f} | "
                f"|U.a|: med={np.median(speed[m])*1e3:6.2f}, p90={np.percentile(speed[m], 90)*1e3:6.2f} mm/s"
                f"{pff_msg}"
            )
        else:
            print(f"   [{tag:8s}] n=     0")