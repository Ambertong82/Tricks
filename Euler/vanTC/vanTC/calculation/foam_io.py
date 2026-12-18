"""OpenFOAM 二维列网格单时刻读取器及 CSV/JSON 写出工具。"""

import csv
import json
from pathlib import Path

import fluidfoam as fl
import numpy as np

from surfaces import first_crossing


class FoamCase:
    """无状态单时刻读取器：只读一次网格，按需读取单帧场与等值面。"""

    def __init__(self, folder, levels, *, round_x=9, head_only=True,
                 head_alpha=1e-5, head_y_min=-0.015):
        self.folder = str(folder)
        self.levels = tuple(levels)
        self.round_x = round_x
        self.head_only = head_only
        self.head_alpha = head_alpha
        self.head_y_min = head_y_min

        self.X, self.Y, Z = [
            np.asarray(v, dtype=float).ravel()
            for v in fl.readmesh(self.folder, verbose=False)
        ]
        self.n = len(self.X)
        if not (len(self.Y) == len(Z) == self.n):
            raise ValueError("网格坐标长度不一致")
        if np.unique(np.round(Z, round_x)).size != 1:
            raise ValueError("仅适用于 z 方向单层单元的二维算例")

        self.x, group = np.unique(np.round(self.X, round_x), return_inverse=True)
        order = np.lexsort((self.Y, group))
        starts = np.r_[0, np.cumsum(np.bincount(group))]
        self.columns = [order[starts[j] : starts[j + 1]] for j in range(len(self.x))]
        self.ycols = [self.Y[ids] for ids in self.columns]
        if any(len(y) < 2 or not np.all(np.diff(y) > 0) for y in self.ycols):
            raise ValueError("每个 x 列至少需要两个严格递增的 y 网格中心")

    def exists(self, t: float, field: str) -> bool:
        p = Path(self.folder) / f"{float(t):g}" / field
        return p.is_file() or Path(f"{p}.gz").is_file()

    def scalar(self, t: float, name: str) -> np.ndarray:
        vals = np.asarray(
            fl.readscalar(self.folder, f"{float(t):g}", name, verbose=False), dtype=float
        ).ravel()
        if vals.size == 1:
            return np.full(self.n, vals[0])
        if vals.size != self.n:
            raise ValueError(f"{t:g}/{name} 单元数与网格不一致")
        return vals

    def read_field(self, t: float, name: str) -> np.ndarray:
        """读取向量场 U.* -> (2, n) 或应力张量场 -> (6|9, n)。"""
        is_vec = name.startswith("U.")
        reader = fl.readvector if is_vec else fl.readfield
        vals = np.asarray(reader(self.folder, f"{float(t):g}", name, verbose=False), dtype=float)
        supported = (3,) if is_vec else (6, 9)
        if vals.ndim == 1 and vals.size in supported:
            vals = vals[:, None]
        if vals.ndim != 2:
            raise ValueError(f"{t:g}/{name} 形状异常: {vals.shape}")
        if vals.shape[0] not in supported or vals.shape[1] not in (1, self.n):
            vals = vals.T
        if vals.shape[0] not in supported or vals.shape[1] not in (1, self.n):
            raise ValueError(f"{t:g}/{name} 形状异常: {vals.shape}")
        if vals.shape[1] == 1:
            vals = np.broadcast_to(vals, (vals.shape[0], self.n))
        return vals[:2] if is_vec else vals

    def read_stresses(self, t: float):
        out = []
        for name in ("Taub", "Taua"):
            if self.exists(t, name):
                out.append(self.read_field(t, name))
            else:
                print(f"t={t:g}: 缺少 {name}，该相应力记为 NaN")
                out.append(None)
        return out[0], out[1]

    def head_from_alpha(self, a: np.ndarray) -> float:
        mask = (self.Y > self.head_y_min) & (a > self.head_alpha)
        return float(np.max(self.X[mask])) if np.any(mask) else np.nan

    def output_window(self, head_x: float):
        dist = head_x - self.x
        dist[np.abs(dist) < 10.0 ** -self.round_x] = 0.0
        keep = (dist >= 0.0) if self.head_only else np.ones(len(self.x), dtype=bool)
        return dist, keep

    def extract_surfaces(self, a: np.ndarray) -> dict:
        nx = len(self.x)
        res = {}
        for level in self.levels:
            eta = np.full(nx, np.nan)
            weight = np.full(nx, np.nan)
            left = np.zeros(nx, dtype=int)
            right = np.zeros(nx, dtype=int)
            for j, (ids, y) in enumerate(zip(self.columns, self.ycols)):
                k, f = first_crossing(y, a[ids], level)
                if k >= 0:
                    left[j], right[j], weight[j] = ids[k], ids[k + 1], f
                    eta[j] = y[k] + f * (y[k + 1] - y[k])
            res[level] = (eta, left, right, weight)
        return res


def write_profile_csv(path: Path, columns: dict[str, np.ndarray], keep: np.ndarray) -> None:
    np.savetxt(
        path,
        np.column_stack(list(columns.values()))[keep],
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.12g",
    )


def write_records_csv(path: Path, records: list[dict]) -> None:
    if not records:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({k: (f"{v:.12g}" if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})


def write_metadata_json(path: Path, metadata: dict) -> None:
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")