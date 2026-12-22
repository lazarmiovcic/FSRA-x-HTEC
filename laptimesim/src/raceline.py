"""Minimum-curvature racing line in an assumed constant-width corridor."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


CAR_WIDTH = 1.45
CLEARANCE = 0.15


def track_normals(points):
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    if np.any(length < 1e-6):
        raise ValueError("Staza sadrži povratak u istu tačku; ispravi putanju prije optimizacije.")
    return np.column_stack((tangent[:, 1], -tangent[:, 0])) / length[:, None]


def curvature_cost(points):
    previous = points - np.roll(points, 1, axis=0)
    following = np.roll(points, -1, axis=0) - points
    a, b = np.linalg.norm(previous, axis=1), np.linalg.norm(following, axis=1)
    c = np.linalg.norm(previous + following, axis=1)
    curvature = 2.0 * (previous[:, 0] * following[:, 1] - previous[:, 1] * following[:, 0])
    curvature /= np.maximum(a * b * c, 1e-9)
    return curvature * np.sqrt((a + b) / 2)


def corridor(points, width):
    if not 2.0 <= width <= 20.0:
        raise ValueError("Širina koridora mora biti između 2 i 20 m.")
    offset = track_normals(points) * (width / 2)
    return points - offset, points + offset


def distance_to_centerline(samples, centerline):
    """Distance from samples to nearby centerline segments."""
    segments = np.roll(centerline, -1, axis=0) - centerline
    _, nearest = cKDTree(centerline).query(samples, k=min(6, len(centerline)))
    candidate = np.concatenate((nearest, (nearest - 1) % len(centerline)), axis=1)
    vectors = segments[candidate]
    relative = samples[:, None, :] - centerline[candidate]
    fraction = np.clip(np.sum(relative * vectors, axis=2) / np.sum(vectors ** 2, axis=2), 0, 1)
    return np.linalg.norm(relative - fraction[:, :, None] * vectors, axis=2).min(axis=1)


def inside_corridor(points, centerline, width):
    """Check clearance against the centerline, including segment midpoints."""
    samples = np.vstack((points, (points + np.roll(points, -1, axis=0)) / 2))
    return bool(np.all(distance_to_centerline(samples, centerline) <= (width - CAR_WIDTH) / 2 + 0.02))


def _tumftm(points, width, step):
    import trajectory_planning_helpers as tph

    ref = np.column_stack((points, np.full((len(points), 2), width / 2)))
    closed = np.vstack((points, points[0]))
    _, _, matrix, normals = tph.calc_splines.calc_splines(path=closed, use_dist_scaling=True)
    if tph.check_normals_crossing.check_normals_crossing(ref, normals, horizon=6):
        raise ValueError("Presijecaju se normale koridora.")
    offsets, reference, normals = tph.iqp_handler.iqp_handler(
        reftrack=ref, normvectors=normals, A=matrix, kappa_bound=0.8,
        w_veh=CAR_WIDTH + 2 * CLEARANCE, print_debug=False, plot_debug=False,
        stepsize_interp=step, iters_min=3, curv_error_allowed=0.025,
    )
    return reference[:, :2] + offsets[:, None] * normals


def _scipy_line(points, width):
    normals = track_normals(points)
    limit = width / 2 - CAR_WIDTH / 2 - CLEARANCE
    n = len(points)
    index = np.arange(n)
    pattern = coo_matrix((np.ones(6 * n), (
        np.r_[index, index, index, n + index, 2 * n + index, 2 * n + index],
        np.r_[(index - 1) % n, index, (index + 1) % n, index, index, (index + 1) % n],
    )), shape=(3 * n, n)).tocsr()

    def residual(offset):
        line = points + normals * offset[:, None]
        return np.r_[curvature_cost(line), 0.007 * offset, 0.10 * (np.roll(offset, -1) - offset)]

    result = least_squares(residual, np.zeros(n), jac_sparsity=pattern,
                           bounds=(-limit, limit), max_nfev=55, ftol=2e-6)
    return points + normals * result.x[:, None]


def optimize_raceline(points, width, step):
    """Prefer the upstream TUMFTM solver and report which backend was used."""
    corridor(points, width)
    original_cost = float(np.sum(curvature_cost(points) ** 2))
    note = None
    try:
        candidate = _tumftm(points, width, step)
        cost = float(np.sum(curvature_cost(candidate) ** 2))
        if np.isfinite(cost) and cost <= original_cost and inside_corridor(candidate, points, width):
            return candidate, {"solver": "TUMFTM IQP", "costBefore": original_cost, "costAfter": cost}
        note = "TUMFTM putanja nije prošla provjeru koridora ili zakrivljenosti."
    except ImportError:
        note = "Opcione TUMFTM zavisnosti nisu instalirane."
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        note = "TUMFTM IQP nije našao putanju u zadatom koridoru."

    candidate = _scipy_line(points, width)
    cost = float(np.sum(curvature_cost(candidate) ** 2))
    if not np.isfinite(cost) or cost >= original_cost or not inside_corridor(candidate, points, width):
        candidate, cost = points.copy(), original_cost
    return candidate, {"solver": "SciPy · minimum curvature", "note": note,
                       "costBefore": original_cost, "costAfter": cost}
