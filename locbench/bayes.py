"""Bayesian sensor-layout optimisation on the specimen box faces.

Given the sensor count, sensor diameter and a subset of the specimen box's
six outer faces, search the sensor coordinates with a Gaussian-process
Bayesian optimiser (mixed continuous/categorical kernel + Expected
Improvement) to minimise a user-supplied objective -- in locbench, the
root-mean-square of ALL localization errors of the current scenario.

Geometry constraints:

* every sensor centre lies on one of the selected faces, inside the face
  inset by ``1.5 * diameter`` from every specimen edge (so its distance
  to the nearest specimen edge is >= 1.5 * diameter);
* every pair of sensor centres is at least ``diameter`` apart.

The optimisation variables are one categorical face index plus two
continuous in-plane coordinates in ``[0, 1]`` per sensor.  Proposals and
initial designs are always feasible by construction (edge margins are
baked into the face insets; pairwise spacing is rejection-sampled /
repaired), so the objective is never called on an invalid layout.

All coordinates in this module are SI (metres), matching ``locbench``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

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
               diameter: float) -> List[FaceSpec]:
    """Build the inset placement rectangles for the selected box faces.

    Each face's in-plane rectangle is shrunk by ``1.5 * diameter`` on all
    four sides (distance of the sensor centre to every specimen edge).
    Raises :class:`ValueError` (Chinese message) for an empty/unknown
    face selection, a non-positive diameter, or a face too small to hold
    the inset (side length <= 3 * diameter).
    """
    dims = np.asarray(dims, dtype=float)
    if dims.shape != (3,):
        raise ValueError("可布置区域需要三维试样尺寸 (lx, ly, lz)")
    if not np.all(np.isfinite(dims)) or not (dims > 0).all():
        raise ValueError("试样尺寸必须为正数")
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("传感器直径必须为正数")
    faces = list(faces)
    unknown = [f for f in faces if f not in _FACE_AXES]
    if unknown:
        raise ValueError(f"未知的可布置面：{unknown}")
    selected = [f for f in FACE_NAMES if f in set(faces)]
    if not selected:
        raise ValueError("贝叶斯优化至少需要勾选一个可布置面")
    margin = 1.5 * float(diameter)
    specs: List[FaceSpec] = []
    for name in selected:
        axis, side = _FACE_AXES[name]
        others = [a for a in range(3) if a != axis]
        u_axis, v_axis = others[0], others[1]
        lu, lv = float(dims[u_axis]), float(dims[v_axis])
        if lu <= 2.0 * margin or lv <= 2.0 * margin:
            raise ValueError(
                f"面「{name}」边长不足以满足圆心离试样棱边 >= 1.5×传感器直径"
                f"（需边长 > 3×直径）")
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
                    faces: Sequence[str], diameter: float,
                    tol: float = 1e-12) -> bool:
    """True when ``points (n, 3)`` satisfy the design constraints: each
    point lies on one of the selected faces at least ``1.5 * diameter``
    from every specimen edge, and pairwise centre distances are at least
    ``diameter``."""
    try:
        specs = face_specs(dims, faces, diameter)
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
    return bool(d.min() >= diameter - tol)


def _map_one(face: int, uv: np.ndarray, specs: Sequence[FaceSpec]) -> np.ndarray:
    sp = specs[face]
    p = np.empty(3, dtype=float)
    p[sp.axis] = sp.coord
    p[sp.u_axis] = sp.lo_u + float(uv[0]) * (sp.hi_u - sp.lo_u)
    p[sp.v_axis] = sp.lo_v + float(uv[1]) * (sp.hi_v - sp.lo_v)
    return p


def _sample_feasible(rng: np.random.Generator, specs: Sequence[FaceSpec],
                     n: int, diameter: float, balanced: bool = False,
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
                if i == 0 or np.linalg.norm(pts[:i] - p, axis=1).min() >= diameter:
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
        "在所选可布置面、传感器数量与直径约束下无法生成可行布置；"
        "请减少传感器数量、减小直径或多选布置面")


def _mutate(geno: Tuple[np.ndarray, np.ndarray],
            rng: np.random.Generator, specs: Sequence[FaceSpec], n: int,
            diameter: float, sigma: float,
            p_face: float = 0.1) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Perturb a feasible genotype (continuous jitter + occasional face
    change), then repair any spacing violation by resampling the offending
    sensors.  Returns None when no feasible repair was found."""
    face_idx, uv = geno
    k = len(specs)
    fi = np.asarray(face_idx, dtype=int).copy()
    u = np.asarray(uv, dtype=float).copy()
    move = rng.random(n) < 0.6
    if not move.any():
        move[int(rng.integers(n))] = True
    u[move] += rng.normal(0.0, sigma, size=(int(move.sum()), 2))
    u = np.abs(u)                       # reflect at 0 then at 1
    u = np.where(u > 1.0, 2.0 - u, u)
    u = np.clip(u, 0.0, 1.0)
    if k > 1 and p_face > 0:
        fc = rng.random(n) < p_face
        if fc.any():
            fi[fc] = rng.integers(k, size=int(fc.sum()))
    pts = map_points(fi, u, specs)
    for _ in range(max(10, 4 * n)):
        d = _dist_matrix(pts)
        np.fill_diagonal(d, np.inf)
        if d.min() >= diameter:
            return fi, u
        # resample one sensor involved in the worst violation
        ii, jj = np.unravel_index(int(np.argmin(d)), d.shape)
        bad = int(rng.choice((ii, jj)))
        repaired = False
        for _ in range(80):
            f = int(rng.integers(k))
            cand_uv = rng.random(2)
            p = _map_one(f, cand_uv, specs)
            mask = np.ones(n, dtype=bool)
            mask[bad] = False
            if np.linalg.norm(pts[mask] - p, axis=1).min() >= diameter:
                fi[bad] = f
                u[bad] = cand_uv
                pts[bad] = p
                repaired = True
                break
        if not repaired:
            return None
    return None


def _sensors_dict(geno: Tuple[np.ndarray, np.ndarray],
                  specs: Sequence[FaceSpec]) -> Dict[int, Tuple[float, float, float]]:
    pts = map_points(geno[0], geno[1], specs)
    return {i + 1: (float(p[0]), float(p[1]), float(p[2]))
            for i, p in enumerate(pts)}


# ---------------------------------------------------------------- GP & EI
def _kernel(xc: np.ndarray, xf: np.ndarray,
            yc: np.ndarray, yf: np.ndarray,
            length: float, lam: float, sf: float) -> np.ndarray:
    """Mixed product kernel: RBF on the continuous coordinates times a
    Hamming categorical kernel on the face assignments."""
    sq_x = (xc * xc).sum(axis=1)[:, None]
    sq_y = (yc * yc).sum(axis=1)[None, :]
    d2 = np.maximum(sq_x + sq_y - 2.0 * (xc @ yc.T), 0.0)
    k = np.exp(-0.5 * d2 / (length * length))
    if xf.shape[1]:
        h = np.count_nonzero(xf[:, None, :] != yf[None, :, :], axis=2)
        k = k * np.exp(-lam * h)
    return sf * k


def _fit_gp(xc: np.ndarray, xf: np.ndarray, y: np.ndarray) -> dict:
    """Fit a zero-mean GP on standardized y (hyperparameters by maximum
    marginal likelihood: lengthscale, categorical decay, signal, noise)."""
    mu = float(np.mean(y))
    sd = float(np.std(y))
    if not np.isfinite(sd) or sd < 1e-12:
        sd = 1.0
    yn = (y - mu) / sd
    m = len(yn)

    def nll(theta):
        length, lam, sf, sn = np.exp(theta)
        if not np.all(np.isfinite((length, lam, sf, sn))):
            return 1e12
        km = _kernel(xc, xf, xc, xf, length, lam, sf)
        km[np.diag_indices(m)] += sn + 1e-8
        try:
            chol = np.linalg.cholesky(km)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, yn))
        val = (0.5 * float(yn @ alpha)
               + float(np.sum(np.log(np.diag(chol))))
               + 0.5 * m * np.log(2.0 * np.pi))
        return val if np.isfinite(val) else 1e12

    theta0 = np.log([0.3, 0.5, 1.0, 1e-3])
    bounds = [(np.log(0.01), np.log(5.0)),
              (np.log(0.02), np.log(10.0)),
              (np.log(0.05), np.log(10.0)),
              (np.log(1e-6), np.log(0.5))]
    try:
        res = minimize(nll, theta0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 40})
        theta = res.x if np.all(np.isfinite(res.x)) else theta0
    except Exception:
        theta = theta0
    length, lam, sf, sn = np.exp(theta)
    km = _kernel(xc, xf, xc, xf, length, lam, sf)
    jitter = sn + 1e-8
    for _ in range(8):
        km_j = km.copy()
        km_j[np.diag_indices(m)] += jitter
        try:
            chol = np.linalg.cholesky(km_j)
            break
        except np.linalg.LinAlgError:
            jitter *= 10.0
    else:
        km_j = km + 1e-4 * np.eye(m)
        chol = np.linalg.cholesky(km_j)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, yn))
    return {"xc": xc, "xf": xf, "length": float(length), "lam": float(lam),
            "sf": float(sf), "chol": chol, "alpha": alpha,
            "mu": mu, "sd": sd}


def _predict(model: dict, xc: np.ndarray, xf: np.ndarray):
    ks = _kernel(model["xc"], model["xf"], xc, xf,
                 model["length"], model["lam"], model["sf"])
    mean_s = ks.T @ model["alpha"]
    v = np.linalg.solve(model["chol"], ks)
    var_s = np.maximum(model["sf"] - np.sum(v * v, axis=0), 1e-12)
    mean = model["mu"] + model["sd"] * mean_s
    std = model["sd"] * np.sqrt(var_s)
    return mean, std


def _ei(mu: np.ndarray, std: np.ndarray, best: float) -> np.ndarray:
    """Expected improvement for minimisation."""
    std = np.maximum(std, 1e-12)
    imp = best - mu
    z = imp / std
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return np.maximum(imp * ndtr(z) + std * phi, 0.0)


def _ei_scores(pool, model: dict, best: float):
    xc = np.stack([g[1].reshape(-1) for g in pool])
    xf = np.stack([g[0] for g in pool])
    mu, std = _predict(model, xc, xf)
    return _ei(mu, std, best), mu


def _propose(evaluated, model: dict, rng: np.random.Generator,
             specs: Sequence[FaceSpec], n: int, diameter: float,
             best: float) -> Tuple[np.ndarray, np.ndarray]:
    """Pick the next feasible genotype by maximising EI over a pool of
    fresh random layouts, mutations of evaluated designs, and a local
    refinement around the current acquisition winner."""
    pool: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(48):
        try:
            pool.append(_sample_feasible(rng, specs, n, diameter,
                                         balanced=(i % 4 == 0)))
        except ValueError:
            pass
    if evaluated:
        for _ in range(160):
            parent = evaluated[int(rng.integers(len(evaluated)))][0]
            sigma = float(rng.choice([0.02, 0.05, 0.1, 0.2, 0.35]))
            g = _mutate(parent, rng, specs, n, diameter, sigma)
            if g is not None:
                pool.append(g)
    if not pool:
        raise ValueError("无法生成可行的候选布置（布置区域过小或传感器过多）")
    scores, mean = _ei_scores(pool, model, best)
    pick = int(np.argmax(scores))
    if scores[pick] <= 0.0:
        pick = int(np.argmin(mean))
    winner = pool[pick]
    win_score = float(scores[pick])
    best_mean = float(mean[pick])
    for _ in range(2):
        local: List[Tuple[np.ndarray, np.ndarray]] = []
        for _ in range(60):
            sigma = float(rng.choice([0.01, 0.02, 0.04]))
            g = _mutate(winner, rng, specs, n, diameter, sigma)
            if g is not None:
                local.append(g)
        if not local:
            continue
        sc, mu = _ei_scores(local, model, best)
        j = int(np.argmax(sc))
        if win_score <= 0.0:
            improved = float(mu[j]) < best_mean
        else:
            improved = float(sc[j]) > win_score
        if improved:
            winner = local[j]
            win_score = float(sc[j])
            best_mean = float(mu[j])
    return winner


def bayes_optimize_sensors(
        dims: Sequence[float], faces: Sequence[str], n_sensors: int,
        diameter: float, n_iter: int,
        objective: Callable[[Dict[int, Tuple[float, float, float]]], float],
        seed: int = 0, n_init: Optional[int] = None) -> dict:
    """Optimise sensor coordinates on the selected specimen faces.

    Args:
        dims: specimen box side lengths ``(lx, ly, lz)`` in metres.
        faces: subset of :data:`FACE_NAMES` -- the allowed outer faces.
        n_sensors: number of sensors to place.
        diameter: sensor diameter (metres); centres stay >= 1.5*diameter
            from every specimen edge and >= diameter from each other.
        n_iter: number of Bayesian-optimisation iterations after the
            initial design.
        objective: callable ``sensors -> float`` (minimised), where
            ``sensors`` is ``{1: (x, y, z), ...}`` in metres.  If it raises
            (e.g. a localization trial produced no result), the optimisation
            stops and returns the best design found so far together with
            ``aborted`` set to the error text.
        seed: RNG seed for the initial design and candidate proposals.
        n_init: size of the initial feasible design (default
            ``min(10, max(4, n_sensors))``).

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
    specs = face_specs(dims, faces, diameter)
    n = int(n_sensors)
    diameter = float(diameter)
    rng = np.random.default_rng(seed)
    if n_init is None:
        n_init = min(10, max(4, n))
    n_init = max(2, int(n_init))

    init_genos: List[Tuple[np.ndarray, np.ndarray]] = []
    errors: Optional[Exception] = None
    for i in range(n_init):
        try:
            init_genos.append(_sample_feasible(
                rng, specs, n, diameter, balanced=(i % 2 == 0)))
        except ValueError as exc:
            errors = exc
            break
    if not init_genos:
        raise errors if errors is not None else ValueError("无法生成可行布置")

    evaluated: List[Tuple[Tuple[np.ndarray, np.ndarray], float]] = []
    history: List[dict] = []
    best_value = float("inf")
    best_geno = None
    aborted: Optional[str] = None

    def evaluate(geno, phase: str) -> bool:
        nonlocal best_value, best_geno, aborted
        k = len(history) + 1
        try:
            value = float(objective(_sensors_dict(geno, specs)))
            if not np.isfinite(value):
                raise ValueError("目标函数返回了非有限值")
        except Exception as exc:
            aborted = str(exc) or type(exc).__name__
            history.append({
                "eval": k, "phase": phase, "rmse": float("nan"),
                "best": float(best_value) if np.isfinite(best_value)
                else float("nan"),
                "error": aborted})
            return False
        evaluated.append((geno, value))
        if value < best_value:
            best_value = value
            best_geno = geno
        history.append({
            "eval": k, "phase": phase, "rmse": value,
            "best": float(best_value), "error": ""})
        return True

    for geno in init_genos:
        if not evaluate(geno, "初始"):
            break
    if aborted is None:
        for _ in range(int(n_iter)):
            y = np.array([v for _, v in evaluated], dtype=float)
            xc = np.stack([g[1].reshape(-1) for g, _ in evaluated])
            xf = np.stack([g[0] for g, _ in evaluated])
            model = _fit_gp(xc, xf, y)
            geno = _propose(evaluated, model, rng, specs, n, diameter,
                            float(y.min()))
            if not evaluate(geno, "贝叶斯"):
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
        "n_init": int(n_init),
        "n_iter": int(n_iter),
        "faces": tuple(sp.name for sp in specs),
    }
