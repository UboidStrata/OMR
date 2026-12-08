"""Fixed goal-directed fork scenarios for the strategic-return comparison."""
import numpy as np

from .terrain import Terrain, fractal_noise

RECIPE = "omr_late_slip_fork_v1"
CONDITIONS = ("nominal", "late_slip", "broad_patch")


def make(seed, condition):
    """Return terrain and evaluator-only geometry descriptions."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown fork condition: {condition}")
    rng = np.random.default_rng(seed)
    n, res = 161, 0.5
    axis = (np.arange(n) - n // 2) * res
    x, y = np.meshgrid(axis, axis)
    fork = float(rng.integers(-12, -9))
    join = float(rng.integers(18, 21))
    bypass = float(rng.integers(12, 16)) * (-1 if seed % 2 else 1)
    slip_edge = float(rng.integers(2, 5))
    core = float(rng.uniform(.67, .73))
    main = [(-29., 0.), (28., 0.)]
    branch = [(fork, 0.), (fork, bypass), (join, bypass), (join, 0.)]

    def distance(points):
        result = np.full(x.shape, np.inf)
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            dx, dy = bx - ax, by - ay
            u = np.clip(((x - ax)*dx + (y - ay)*dy) / (dx*dx + dy*dy), 0, 1)
            result = np.minimum(result, np.hypot(x - ax - u*dx, y - ay - u*dy))
        return result

    width = 3.6
    dist = np.minimum(distance(main), distance(branch))
    # Cut the two routes into an elevated surface. Preserve the original
    # heightfield, sensing and traction pipelines.
    wall = np.clip((dist - width) / 1.25, 0, 1)
    height = (2.1 * wall + .015 * fractal_noise(n, rng)).astype(np.float32)
    height -= height.min()
    soft = np.zeros_like(height)
    if condition == "late_slip":
        longitudinal = np.minimum(x - slip_edge, 11 - x)
        blend = np.clip(longitudinal / 1.5, 0, 1)
        soft[:] = core * blend * (np.abs(y) <= width + 1.25)
    elif condition == "broad_patch":
        longitudinal = np.minimum(x - slip_edge, 16 - x)
        soft[:] = .90 * np.clip(longitudinal / 2.0, 0, 1)
    details = {
        "fork_xy": branch[0], "bypass_points_xy": branch,
        "corridor_half_width_m": width, "soft_start_x_m": slip_edge,
        "soft_end_x_m": {"nominal": None, "late_slip": 11.0, "broad_patch": 16.0}[condition],
        "soft_core": {"nominal": 0.0, "late_slip": core, "broad_patch": .90}[condition],
    }
    terrain = Terrain(condition, seed, n, res, height, soft, np.zeros_like(soft, dtype=bool),
                      soft > 0, (*main[0], 0.), main[1], {"recipe": RECIPE})
    return terrain, details
