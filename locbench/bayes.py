"""Bayesian sensor-layout optimisation on the specimen box faces.

Given the sensor count, the selected outer faces of the specimen box, the
edge distance and the minimum sensor spacing, search the sensor coordinates
to minimise a user-supplied objective -- in locbench, the root-mean-square
of ALL localization errors of the current scenario.  The Bayesian optimiser
is Optuna's Tree-structured Parzen Estimator (TPE,
``optuna.samplers.TPESampler``) on a mixed search space: one categorical
face index plus two continuous in-plane coordinates in ``[0, 1]`` per
sensor.

Geometry constraints:

* every sensor centre lies on one of the selected faces, inside the face
  inset by ``edge_margin`` from every specimen edge (so its distance to
  the nearest specimen edge is >= edge_margin);
* every pair of sensor centres is at least ``min_spacing`` apart.

Initial designs are sampled feasible.  When all selected faces have the
same in-plane dimensions they are stacked into a 3-D space -- (u, v,
layer), the first two dimensions the in-face sizes and the last dimension
the face layers -- and the initial layouts are Latin-hypercube samples in
that space; otherwise the sequential feasible sampler is used.  Optuna
proposals that violate the pairwise spacing are deterministically repaired
to a feasible layout before the objective is evaluated, so the objective
never sees an invalid design and every trial corresponds to a real
objective evaluation.

All coordinates in this module are SI (metres), matching ``locbench``.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import optuna

__all__ = ["FACE_NAMES", "FaceSpec", "face_specs", "map_points",
           "layout_feasible", "bayes_optimize_sensors"]

#: the six outer faces of the specimen box ``[0, lx] x [0, ly] x [0, lz]``
#: (正/背: y=0/y=ly, 左/右: x=0/x=lx, 底/顶: z=0/z=lz)
FACE_NAMES: Tuple[str, ...] = ("正面", "背面", "左侧", "右侧", "底面", "顶面")
_FACE_AXES = {
    "正面": (1, 0.0),
    "背面": (1, 1.0),
    "左侧": (0, 0.0),
    "右侧": (0, 1.0),
    "底面": (2, 0.0),
    "顶面": (2, 1.0),
}


@dataclass(frozen=True)
class FaceSpec:
    """One selected box face, with its inset placement rectangle (metres)."""
    name: str
    axis: int                 # constant specimen-coordinate axis
    coord: float              # constant coordinate value (0 or dims[axis])
    u_axis: int               # first in-plane axis
    v_axis: int               # second in-plane axis
    lo_u: float
    hi_u: float
    lo_v: float
    hi_v: float


def face_specs(dims: Sequence[float], faces: Sequence[str],
               edge_margin: float) -> List[FaceSpec]:
    """Build the inset placement rectangles for the selected box faces.

    Each face's in-plane rectangle is shrunk by ``edge_margin`` on all
    four sides (distance of the sensor centre to every specimen edge).
    Raises :class:`ValueError` (Chinese message) for an empty/unknown
    face selection, a non-positive edge margin, or a face too small to
    hold the inset (side length <= 2 * edge_margin).
    """
    dims = np.asarray(dims, dtype=float)
    if dims.shape != (3,):
        raise ValueError("可布置区域需要三维试样尺寸 (lx, ly, lz)")
    if not np.all(np.isfinite(dims)) or not (dims > 0).all():
        raise ValueError("试样尺寸必须为正数")
    if not np.isfinite(edge_margin) or edge_margin <= 0:
        raise ValueError("边界距离必须为正数")
    faces = list(faces)
    unknown = [f for f in faces if f not in _FACE_AXES]
    if unknown:
        raise ValueError(f"未知的可布置面：{unknown}")
    selected = [f for f in FACE_NAMES if f in set(faces)]
    if not selected:
        raise ValueError("贝叶斯优化至少需要勾选一个可布置面")
    margin = float(edge_margin)
    specs: List[FaceSpec] = []
    for name in selected:
        axis, side = _FACE_AXES[name]
        others = [a for a in range(3) if a != axis]
        u_axis, v_axis = others[0], others[1]
        lu, lv = float(dims[u_axis]), float(dims[v_axis])
        if lu <= 2.0 * margin or lv <= 2.0 * margin:
            raise ValueError(
                f"面「{name}」边长不足以满足圆心离试样棱边 >= 边界距离"
                f"（需边长 > 2×边界距离）")
        specs.append(FaceSpec(
            name=name, axis=axis,
            coord=float(dims[axis]) if side else 0.0,
            u_axis=u_axis, v_axis=v_axis,
            lo_u=margin, hi_u=lu - margin,
            lo_v=margin, hi_v=lv - margin))
    return specs


def map_points(face_idx: np.ndarray, uv: np.ndarray,
               specs: Sequence[FaceSpec]) -> np.ndarray:
    """World coordinates ``(n, 3)`` for face indices ``(n,)`` and normalized
    in-plane coordinates ``uv (n, 2)`` in ``[0, 1]^2`` (metres)."""
    face_idx = np.asarray(face_idx, dtype=int)
    uv = np.asarray(uv, dtype=float)
    p = np.empty((len(face_idx), 3), dtype=float)
    for j, sp in enumerate(specs):
        m = face_idx == j
        if not m.any():
            continue
        p[m, sp.axis] = sp.coord
        p[m, sp.u_axis] = sp.lo_u + uv[m, 0] * (sp.hi_u - sp.lo_u)
        p[m, sp.v_axis] = sp.lo_v + uv[m, 1] * (sp.hi_v - sp.lo_v)
    return p


def _dist_matrix(p: np.ndarray) -> np.ndarray:
    if len(p) == 0:
        return np.zeros((0, 0))
    sq = (p * p).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (p @ p.T)
    return np.sqrt(np.maximum(d2, 0.0))


def layout_feasible(points: np.ndarray, dims: Sequence[float],
                    faces: Sequence[str], edge_margin: float,
                    min_spacing: float, tol: float = 1e-12) -> bool:
    """True when ``points (n, 3)`` satisfy the design constraints: each
    point lies on one of the selected faces at least ``edge_margin`` from
    every specimen edge, and pairwise centre distances are at least
    ``min_spacing``."""
    try:
        specs = face_specs(dims, faces, edge_margin)
    except ValueError:
        return False
    p = np.atleast_2d(np.asarray(points, dtype=float))
    if p.shape[1] != 3:
        return False
    on_face = np.zeros(len(p), dtype=bool)
    for sp in specs:
        same_plane = np.isclose(p[:, sp.axis], sp.coord, atol=1e-9, rtol=0)
        in_u = (p[:, sp.u_axis] >= sp.lo_u - tol) & \
               (p[:, sp.u_axis] <= sp.hi_u + tol)
        in_v = (p[:, sp.v_axis] >= sp.lo_v - tol) & \
               (p[:, sp.v_axis] <= sp.hi_v + tol)
        on_face |= same_plane & in_u & in_v
    if not on_face.all():
        return False
    if len(p) < 2:
        return True
    d = _dist_matrix(p)
    np.fill_diagonal(d, np.inf)
    return bool(d.min() >= min_spacing - tol)


def _map_one(face: int, uv: np.ndarray, specs: Sequence[FaceSpec]) -> np.ndarray:
    sp = specs[face]
    p = np.empty(3, dtype=float)
    p[sp.axis] = sp.coord
    p[sp.u_axis] = sp.lo_u + float(uv[0]) * (sp.hi_u - sp.lo_u)
    p[sp.v_axis] = sp.lo_v + float(uv[1]) * (sp.hi_v - sp.lo_v)
    return p


def _sample_feasible(rng: np.random.Generator, specs: Sequence[FaceSpec],
                     n: int, min_spacing: float, balanced: bool = False,
                     max_restarts: int = 300,
                     slot_tries: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Random feasible genotype ``(face_idx, uv)`` by sequential rejection."""
    k = len(specs)
    if balanced:
        n_rounds = (n + k - 1) // k
        face_seq = np.array([j for _ in range(n_rounds) for j in range(k)])[:n]
    else:
        face_seq = None
    for _ in range(max_restarts):
        face_idx = np.empty(n, dtype=int)
        uv = np.empty((n, 2), dtype=float)
        pts = np.empty((n, 3), dtype=float)
        ok = True
        for i in range(n):
            placed = False
            for _ in range(slot_tries):
                f = (int(face_seq[i]) if face_seq is not None
                     else int(rng.integers(k)))
                cand_uv = rng.random(2)
                p = _map_one(f, cand_uv, specs)
                if i == 0 or np.linalg.norm(pts[:i] - p, axis=1).min() >= min_spacing:
                    face_idx[i] = f
                    uv[i] = cand_uv
                    pts[i] = p
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok:
            return face_idx, uv
    raise ValueError(
        "在所选可布置面、传感器数量与间距约束下无法生成可行布置；"
        "请减少传感器数量、减小传感器间距或多选布置面")


def _latin_hypercube(rng: np.random.Generator, n: int,
                     dims: int) -> np.ndarray:
    """Latin-hypercube sample ``(n, dims)`` in ``[0, 1)``: every dimension
    has exactly one sample in each of its ``n`` equal strata (independent
    random stratum permutation per dimension)."""
    out = np.empty((n, dims), dtype=float)
    for d in range(dims):
        strata = rng.permutation(n)
        out[:, d] = (strata + rng.random(n)) / n
    return out


def _same_face_size(specs: Sequence[FaceSpec]) -> bool:
    """True when all selected faces share the same in-plane dimensions (so
    they can be stacked as layers of one 3-D sampling box)."""
    if len(specs) < 2:
        return True
    w0 = specs[0].hi_u - specs[0].lo_u
    h0 = specs[0].hi_v - specs[0].lo_v
    return all(np.isclose(sp.hi_u - sp.lo_u, w0)
               and np.isclose(sp.hi_v - sp.lo_v, h0)
               for sp in specs[1:])


def _lhs_stacked_raw(rng: np.random.Generator,
                     specs: Sequence[FaceSpec],
                     n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Stack equal-sized faces into a 3-D box ``(u_size, v_size, layers)``
    and draw one Latin-hypercube layout of ``n`` sensors there: the first
    two LHS dimensions are the in-face coordinates, the third is the layer
    index (face) in ``[0, K)``."""
    k = len(specs)
    if k == 1:
        return np.zeros(n, dtype=int), _latin_hypercube(rng, n, 2)
    lhs = _latin_hypercube(rng, n, 3)
    layer = np.minimum((lhs[:, 2] * k).astype(int), k - 1)
    return layer, lhs[:, :2]


def _lhs_stacked_layout(rng: np.random.Generator,
                        specs: Sequence[FaceSpec], n: int,
                        min_spacing: float, max_attempts: int = 200
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Feasible Latin-hypercube initial layout for equal-sized faces.
    Draws LHS layouts until the pairwise spacing is satisfied; as a last
    resort repairs the last LHS draw to feasibility."""
    last = None
    for _ in range(max_attempts):
        fi, uv = _lhs_stacked_raw(rng, specs, n)
        if n < 2:
            return fi, uv
        d = _dist_matrix(map_points(fi, uv, specs))
        np.fill_diagonal(d, np.inf)
        if d.min() >= min_spacing:
            return fi, uv
        last = (fi, uv)
    if last is not None:
        return _repair_genotype(last[0], last[1], specs, n, min_spacing,
                                seed=int(rng.integers(0, 2 ** 32)))
    raise ValueError(
        "在所选可布置面、传感器数量与间距约束下无法生成可行布置；"
        "请减少传感器数量、减小传感器间距或多选布置面")


def _repair_genotype(face_idx: np.ndarray, uv: np.ndarray,
                     specs: Sequence[FaceSpec], n: int, min_spacing: float,
                     seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Map an arbitrary Optuna proposal to a feasible geometry.

    A proposal already satisfying the pairwise spacing is returned as-is;
    otherwise the sensors involved in the worst violation are resampled
    (with a deterministic RNG keyed by the proposal itself, so the same
    proposal always maps to the same layout)."""
    fi = np.asarray(face_idx, dtype=int).copy()
    u = np.asarray(uv, dtype=float).copy()
    pts = map_points(fi, u, specs)
    if n < 2:
        return fi, u
    d = _dist_matrix(pts)
    np.fill_diagonal(d, np.inf)
    if d.min() >= min_spacing:
        return fi, u
    digest = hashlib.sha1(
        fi.astype(np.int64).tobytes()
        + np.round(u, 12).astype(np.float64).tobytes()
        + str(int(seed)).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    k = len(specs)
    for _ in range(max(20, 4 * n)):
        d = _dist_matrix(pts)
        np.fill_diagonal(d, np.inf)
        if d.min() >= min_spacing:
            return fi, u
        ii, jj = np.unravel_index(int(np.argmin(d)), d.shape)
        bad = int(rng.choice((ii, jj)))
        repaired = False
        for _ in range(160):
            f = int(rng.integers(k))
            cand_uv = rng.random(2)
            p = _map_one(f, cand_uv, specs)
            mask = np.ones(n, dtype=bool)
            mask[bad] = False
            if np.linalg.norm(pts[mask] - p, axis=1).min() >= min_spacing:
                fi[bad] = f
                u[bad] = cand_uv
                pts[bad] = p
                repaired = True
                break
        if not repaired:
            return _sample_feasible(rng, specs, n, min_spacing)
    return _sample_feasible(rng, specs, n, min_spacing)


def _sensors_dict(geno: Tuple[np.ndarray, np.ndarray],
                  specs: Sequence[FaceSpec]) -> Dict[int, Tuple[float, float, float]]:
    pts = map_points(geno[0], geno[1], specs)
    return {i + 1: (float(p[0]), float(p[1]), float(p[2]))
            for i, p in enumerate(pts)}


def bayes_optimize_sensors(
        dims: Sequence[float], faces: Sequence[str], n_sensors: int,
        n_iter: int,
        objective: Callable[[Dict[int, Tuple[float, float, float]]], float],
        edge_margin: float, min_spacing: float,
        seed: int = 0, n_init: Optional[int] = None,
        progress: Optional[Callable[[dict], None]] = None) -> dict:
    """Optimise sensor coordinates on the selected specimen faces.

    Optuna's TPE sampler (``optuna.samplers.TPESampler``) optimises the
    mixed categorical/continuous search space.

    Args:
        dims: specimen box side lengths ``(lx, ly, lz)`` in metres.
        faces: subset of :data:`FACE_NAMES` -- the allowed outer faces.
        n_sensors: number of sensors to place.
        n_iter: number of Bayesian-optimisation iterations after the
            initial design.
        objective: callable ``sensors -> float`` (minimised), where
            ``sensors`` is ``{1: (x, y, z), ...}`` in metres.  If it raises
            (e.g. a localization trial produced no result), the optimisation
            stops and returns the best design found so far together with
            ``aborted`` set to the error text.
        edge_margin: minimum distance (metres) from a sensor centre to
            every specimen edge.
        min_spacing: minimum distance (metres) between any two sensor
            centres.
        seed: RNG seed for the initial design, Optuna's sampler and the
            proposed-layout repairs.
        n_init: size of the initial feasible design (default
            ``min(10, max(4, n_sensors))``).
        progress: optional callback invoked after every evaluation attempt
            with a snapshot dict (``history`` copy, ``n_evals``,
            ``n_attempts``, ``best_value``, ``n_init``, ``n_iter``,
            ``total`` planned attempts, ``aborted``) -- used for live UI
            updates.

    Returns:
        dict with keys ``best_sensors`` (``None`` if no evaluation
        succeeded), ``best_value`` (best objective value or None),
        ``n_evals`` (successful evaluations), ``n_attempts`` (all objective
        calls including the failed one), ``history`` (one dict per attempt:
        ``eval``, ``phase``, ``rmse``, ``best``, ``error``), ``aborted``
        (error text or None), ``n_init``, ``n_iter``, ``faces``.
    """
    if n_sensors < 1:
        raise ValueError("传感器数量必须为正整数")
    if not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
        raise ValueError("迭代次数必须为正整数")
    if not np.isfinite(edge_margin) or edge_margin <= 0:
        raise ValueError("边界距离必须为正数")
    if not np.isfinite(min_spacing) or min_spacing <= 0:
        raise ValueError("传感器间距必须为正数")
    specs = face_specs(dims, faces, edge_margin)
    n = int(n_sensors)
    min_spacing = float(min_spacing)
    rng = np.random.default_rng(seed)
    if n_init is None:
        n_init = min(10, max(4, n))
    n_init = max(2, int(n_init))

    init_genos: List[Tuple[np.ndarray, np.ndarray]] = []
    errors: Optional[Exception] = None
    stackable = _same_face_size(specs)
    for i in range(n_init):
        try:
            if stackable:
                init_genos.append(_lhs_stacked_layout(
                    rng, specs, n, min_spacing))
            else:
                init_genos.append(_sample_feasible(
                    rng, specs, n, min_spacing, balanced=(i % 2 == 0)))
        except ValueError as exc:
            errors = exc
            break
    if not init_genos:
        raise errors if errors is not None else ValueError("无法生成可行布置")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(
        seed=int(seed), n_startup_trials=len(init_genos), multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    face_choices = list(range(len(specs)))
    for fi, uv in init_genos:
        params: Dict[str, object] = {}
        for i in range(n):
            params[f"f{i}"] = int(fi[i])
            params[f"u{i}"] = float(uv[i, 0])
            params[f"v{i}"] = float(uv[i, 1])
        study.enqueue_trial(params)

    evaluated: List[Tuple[Tuple[np.ndarray, np.ndarray], float]] = []
    history: List[dict] = []
    best_value = float("inf")
    best_geno = None
    aborted: Optional[str] = None
    planned_total = len(init_genos) + int(n_iter)

    def snapshot() -> dict:
        return {
            "history": [dict(row) for row in history],
            "n_evals": len(evaluated),
            "n_attempts": len(history),
            "best_value": (float(best_value) if best_geno is not None
                           else None),
            "n_init": len(init_genos),
            "n_iter": int(n_iter),
            "total": planned_total,
            "aborted": aborted,
        }

    def run_trial(phase: str) -> bool:
        nonlocal best_value, best_geno, aborted
        k = len(history) + 1
        trial = study.ask()
        fi = np.empty(n, dtype=int)
        uv = np.empty((n, 2), dtype=float)
        for i in range(n):
            fi[i] = trial.suggest_categorical(f"f{i}", face_choices)
            uv[i, 0] = trial.suggest_float(f"u{i}", 0.0, 1.0)
            uv[i, 1] = trial.suggest_float(f"v{i}", 0.0, 1.0)
        geno = _repair_genotype(fi, uv, specs, n, min_spacing, seed=seed)
        try:
            value = float(objective(_sensors_dict(geno, specs)))
            if not np.isfinite(value):
                raise ValueError("目标函数返回了非有限值")
        except Exception as exc:
            aborted = str(exc) or type(exc).__name__
            try:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            except Exception:
                pass
            history.append({
                "eval": k, "phase": phase, "rmse": float("nan"),
                "best": float(best_value) if np.isfinite(best_value)
                else float("nan"),
                "error": aborted})
            if progress is not None:
                progress(snapshot())
            return False
        study.tell(trial, value)
        evaluated.append((geno, value))
        if value < best_value:
            best_value = value
            best_geno = geno
        history.append({
            "eval": k, "phase": phase, "rmse": value,
            "best": float(best_value), "error": ""})
        if progress is not None:
            progress(snapshot())
        return True

    for _ in range(len(init_genos)):
        if not run_trial("初始"):
            break
    if aborted is None:
        for _ in range(int(n_iter)):
            if not run_trial("贝叶斯"):
                break

    best_sensors = (_sensors_dict(best_geno, specs)
                    if best_geno is not None else None)
    return {
        "best_sensors": best_sensors,
        "best_value": float(best_value) if best_geno is not None else None,
        "n_evals": len(evaluated),
        "n_attempts": len(history),
        "history": history,
        "aborted": aborted,
        "n_init": len(init_genos),
        "n_iter": int(n_iter),
        "faces": tuple(sp.name for sp in specs),
    }
