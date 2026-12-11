"""
Procedural desert / off-road terrain with hidden hazards.

Everything is a regular grid of N x N cells with resolution `res` (metres).
Index convention: arrays are indexed [iy, ix]; world x grows with ix, y with iy,
and the grid is centred on the world origin.

Ground truth that the simulator knows but the robot does not:
  H      height field (m)
  soft   softness in [0, 1] — 0 = firm desert pavement, ~0.9 = loose sand that bogs
         a wheeled UGV down. Soft sand is (by design) almost invisible to geometry
         and only weakly visible to appearance; it is strongly visible to
         proprioception (wheel slip, speed deficit) once the vehicle is on it.
  rock   boolean mask of rock cells (steep local bumps).

Scenarios (all 80 m x 80 m, start on the west edge, goal on the east edge):
  soft_field  a wide patch of graded soft sand across the direct route, firm detours
  lee_dune    a transverse dune with a gentle windward face and a steep, loose lee
              (slip) face that is hidden behind the crest until the robot is close;
              the dune tapers to nothing at one end so a go-around exists
  dead_end    a ridge with two gaps; the near gap leads into an L-shaped pocket
              that is closed off out of line of sight; the far gap goes through
  mixed       random combination of the above hazards
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

SLOPE_LETHAL_DEG = 32.0   # ground-truth: steeper than this is not traversable for the UGV
SOFT_LETHAL = 0.85        # ground-truth: softer than this bogs the UGV down (physics: steady speed 2(1-s) < 0.3 m/s)


# ----------------------------------------------------------------------------- helpers
def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def fractal_noise(N, rng, octaves=4, base_cells=4, persistence=0.5):
    """Sum of cubic-interpolated random grids. Output roughly in [-1, 1]."""
    out = np.zeros((N, N), dtype=np.float64)
    amp, total = 1.0, 0.0
    cells = base_cells
    for _ in range(octaves):
        g = rng.standard_normal((cells + 3, cells + 3))
        coords = np.linspace(1.0, cells + 1.0, N)
        YY, XX = np.meshgrid(coords, coords, indexing="ij")
        z = ndimage.map_coordinates(g, [YY, XX], order=3, mode="reflect")
        out += amp * z
        total += amp
        amp *= persistence
        cells *= 2
    out /= total
    return out / (np.std(out) + 1e-9) * 0.5


def _line_frame(X, Y, p0, p1):
    """Along-track parameter s (0..L) and signed cross-track distance d for every cell."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    v = p1 - p0
    L = np.linalg.norm(v) + 1e-9
    t = v / L
    n = np.array([-t[1], t[0]])
    dx, dy = X - p0[0], Y - p0[1]
    s = dx * t[0] + dy * t[1]
    d = dx * n[0] + dy * n[1]
    return s, d, L


def add_bump(H, X, Y, cx, cy, radius, height):
    r = np.hypot(X - cx, Y - cy)
    H += height * (0.5 + 0.5 * np.cos(np.pi * np.clip(r / radius, 0, 1))) * (r < radius)


def add_ridge(H, X, Y, p0, p1, half_width, height, gaps=(), taper=4.0, sign=+1.0):
    """Symmetric ridge (sign=+1) or wash/ditch (sign=-1) along p0->p1.
    gaps: list of (s_centre_m, gap_width_m) openings where the ridge drops to zero."""
    s, d, L = _line_frame(X, Y, p0, p1)
    prof = 1.0 - smoothstep(np.abs(d) / half_width)        # 1 on the crest, 0 at |d| >= half_width
    along = smoothstep(s / taper) * smoothstep((L - s) / taper)
    gap_mask = np.ones_like(prof)
    for sc, gw in gaps:
        gap_mask *= smoothstep((np.abs(s - sc) - gw * 0.5) / (gw * 0.5) + 0.0)
    H += sign * height * prof * along * gap_mask


def add_dune(H, X, Y, p0, p1, amp, windward_deg=11.0, lee_deg=34.0, taper=6.0):
    """Asymmetric transverse dune. Windward (gentle) face is on the negative-d side,
    lee (steep slip) face on the positive-d side. Tapers to zero at both ends."""
    s, d, L = _line_frame(X, Y, p0, p1)
    Lw = amp / math.tan(math.radians(windward_deg))
    Ll = amp / math.tan(math.radians(lee_deg))
    prof = np.zeros_like(d)
    w = (d < 0) & (d > -Lw)
    prof[w] = (d[w] + Lw) / Lw
    l = (d >= 0) & (d < Ll)
    prof[l] = 1.0 - d[l] / Ll
    # soften the crest and the foot a little so the mesh is not razor sharp
    prof = np.clip(prof, 0, 1)
    along = smoothstep(s / taper) * smoothstep((L - s) / taper)
    H += amp * prof * along


def add_soft_patch(S, X, Y, cx, cy, rx, ry, angle, core=0.85, edge=4.0):
    """Elliptical soft-sand patch with a graded edge (softness ramps from 0 to `core`
    over `edge` metres measured inward from the boundary)."""
    c, s_ = math.cos(angle), math.sin(angle)
    u = (X - cx) * c + (Y - cy) * s_
    v = -(X - cx) * s_ + (Y - cy) * c
    rho = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)          # 1 on the boundary
    # approximate metric distance inward from the boundary
    r_eff = math.sqrt(rx * ry)
    dist_in = (1.0 - rho) * r_eff
    val = core * smoothstep(dist_in / edge)
    S[:] = np.maximum(S, val)


def slope_deg_from_height(H, res):
    gy, gx = np.gradient(H, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


# ----------------------------------------------------------------------------- terrain
@dataclass
class Terrain:
    name: str
    seed: int
    N: int
    res: float
    H: np.ndarray
    soft: np.ndarray
    rock: np.ndarray
    hidden: np.ndarray    # soft cells the appearance sensor cannot tell from firm ground
    start: tuple          # (x, y, yaw)
    goal: tuple           # (x, y)
    notes: dict = field(default_factory=dict)

    # ---- geometry helpers
    @property
    def extent(self):
        half = (self.N - 1) * self.res / 2.0
        return (-half, half, -half, half)

    def xy_to_ij(self, x, y):
        half = (self.N - 1) * self.res / 2.0
        ix = np.clip(np.round((np.asarray(x) + half) / self.res).astype(int), 0, self.N - 1)
        iy = np.clip(np.round((np.asarray(y) + half) / self.res).astype(int), 0, self.N - 1)
        return iy, ix

    def ij_to_xy(self, iy, ix):
        half = (self.N - 1) * self.res / 2.0
        return np.asarray(ix) * self.res - half, np.asarray(iy) * self.res - half

    def height_at(self, x, y):
        """Bilinear height."""
        half = (self.N - 1) * self.res / 2.0
        fx = np.clip((np.asarray(x, float) + half) / self.res, 0, self.N - 1.001)
        fy = np.clip((np.asarray(y, float) + half) / self.res, 0, self.N - 1.001)
        out = ndimage.map_coordinates(self.H, [np.atleast_1d(fy), np.atleast_1d(fx)], order=1, mode="nearest")
        return float(out[0]) if np.ndim(x) == 0 else out

    def soft_at(self, x, y):
        iy, ix = self.xy_to_ij(x, y)
        return self.soft[iy, ix]

    @property
    def slope_deg(self):
        if "slope" not in self.notes:
            self.notes["slope"] = slope_deg_from_height(self.H, self.res)
        return self.notes["slope"]

    @property
    def lethal(self):
        """Ground-truth non-traversable cells."""
        return (self.slope_deg > SLOPE_LETHAL_DEG) | self.rock | (self.soft > SOFT_LETHAL)

    @property
    def hazard(self):
        """Ground-truth hazard cells (where a plan that goes through is a poor decision)."""
        return self.lethal | (self.soft > 0.5) | (self.slope_deg > 26.0)

    def world_grid(self):
        half = (self.N - 1) * self.res / 2.0
        xs = np.arange(self.N) * self.res - half
        X, Y = np.meshgrid(xs, xs)   # X varies along columns (ix), Y along rows (iy)
        return X, Y


def _base_desert(N, res, rng, amp=0.8, rough=0.04):
    X, Y = np.meshgrid(np.arange(N) * res - (N - 1) * res / 2, np.arange(N) * res - (N - 1) * res / 2)
    H = amp * fractal_noise(N, rng, octaves=3, base_cells=3, persistence=0.5)
    H += rough * fractal_noise(N, rng, octaves=2, base_cells=24, persistence=0.5)
    return X, Y, H


def _scatter_rocks(H, rock, X, Y, rng, n, res, keep_clear, forbid=None):
    N = H.shape[0]
    half = (N - 1) * res / 2
    placed = 0
    tries = 0
    while placed < n and tries < n * 20:
        tries += 1
        cx, cy = rng.uniform(-half + 3, half - 3, size=2)
        if any(np.hypot(cx - px, cy - py) < r for (px, py, r) in keep_clear):
            continue
        if forbid is not None:
            iy, ix = int(round((cy + half) / res)), int(round((cx + half) / res))
            if forbid[iy, ix]:
                continue
        radius = rng.uniform(0.5, 1.1)
        height = rng.uniform(0.45, 0.9)
        add_bump(H, X, Y, cx, cy, radius, height)
        rock |= np.hypot(X - cx, Y - cy) < radius * 0.8
        placed += 1


def _finish(name, seed, N, res, H, soft, rock, start, goal, notes, hidden=None):
    H = ndimage.gaussian_filter(H, sigma=0.7)   # take the razor edges off the mesh
    H -= H.min()
    if hidden is None:
        hidden = np.zeros((N, N), dtype=bool)
    t = Terrain(name=name, seed=seed, N=N, res=res, H=H.astype(np.float32), soft=soft.astype(np.float32),
                rock=rock, hidden=hidden, start=start, goal=goal, notes=notes)
    return t


# ----------------------------------------------------------------------------- scenarios
def make_terrain(kind="soft_field", seed=0, N=161, res=0.5):
    rng = np.random.default_rng(seed)
    X, Y, H = _base_desert(N, res, rng)
    soft = np.zeros((N, N))
    rock = np.zeros((N, N), dtype=bool)
    start = (-32.0, float(rng.uniform(-3, 3)), 0.0)
    goal = (32.0, float(rng.uniform(-3, 3)))
    notes = {"kind": kind}
    hidden = None
    clear = [(start[0], start[1], 5.0), (goal[0], goal[1], 5.0)]

    if kind == "soft_field":
        cx, cy = rng.uniform(-4, 4), rng.uniform(-4, 4)
        rx, ry = rng.uniform(10, 14), rng.uniform(10, 14)
        ang = rng.uniform(-0.5, 0.5)
        add_soft_patch(soft, X, Y, cx, cy, rx, ry, ang, core=0.9, edge=5.0)
        notes.update(soft_patch=(cx, cy, rx, ry, ang))
        _scatter_rocks(H, rock, X, Y, rng, 22, res, clear, forbid=soft > 0.05)

    elif kind == "feshfesh":
        # "fesh-fesh" / moon dust: fine powder sand under a crust that looks exactly like the firm
        # desert pavement around it; only the wheels can tell. Graded like soft_field.
        cx, cy = rng.uniform(-4, 4), rng.uniform(-4, 4)
        rx, ry = rng.uniform(9, 13), rng.uniform(9, 13)
        ang = rng.uniform(-0.5, 0.5)
        add_soft_patch(soft, X, Y, cx, cy, rx, ry, ang, core=0.9, edge=5.0)
        hidden = soft > 0.0
        notes.update(soft_patch=(cx, cy, rx, ry, ang))
        _scatter_rocks(H, rock, X, Y, rng, 22, res, clear, forbid=soft > 0.05)

    elif kind == "lee_dune":
        xd = rng.uniform(-6, 2)
        side = rng.choice([-1, 1])                    # which end tapers out (go-around side)
        y0, y1 = (-36.0, 26.0) if side > 0 else (-26.0, 36.0)
        # dune runs along y; with the line direction -y the positive-d (lee) side is +x, i.e. the
        # steep slip face points away from the approaching robot and is hidden behind the crest
        add_dune(H, X, Y, (xd, y1), (xd, y0), amp=2.8, windward_deg=11.0, lee_deg=40.0, taper=8.0)
        # the slip face is loose sand: moderately soft band just past the crest
        s_, d_, _ = _line_frame(X, Y, (xd, y1), (xd, y0))
        band = (d_ > 0.3) & (d_ < 4.2) & (s_ > 6) & (s_ < (y1 - y0) - 6)
        soft[band] = np.maximum(soft[band], 0.55)
        notes.update(dune_x=xd, taper_side=int(side))
        _scatter_rocks(H, rock, X, Y, rng, 16, res, clear, forbid=np.abs(X - xd) < 10)

    elif kind == "dead_end":
        xr = rng.uniform(-8, -2)
        gap_y_near = rng.uniform(-3, 3)
        far_side = rng.choice([-1, 1])
        gap_y_far = far_side * rng.uniform(14, 18)
        # front ridge along y at x = xr, with two gaps
        p0, p1 = (xr, -40.0), (xr, 40.0)
        add_ridge(H, X, Y, p0, p1, half_width=3.2, height=2.6,
                  gaps=[(gap_y_near + 40.0, 4.5), (gap_y_far + 40.0, 4.5)], taper=2.0)
        # L-shaped pocket behind the near gap: a corridor that turns away from the far gap
        turn = -far_side
        # back wall of the entry corridor (parallel to the ridge), 9 m behind it
        xb = xr + 9.0
        add_ridge(H, X, Y, (xb, gap_y_near - 5.0 * (turn < 0) - 3.0 * (turn > 0) - 1.0),
                  (xb, gap_y_near + 5.0 * (turn > 0) + 3.0 * (turn < 0) + 1.0),
                  half_width=3.0, height=2.6, taper=1.0)
        # side wall closing the pocket on the far-gap side (so the only way is the turn)
        add_ridge(H, X, Y, (xr + 1.0, gap_y_near - turn * 4.5), (xb + 1.0, gap_y_near - turn * 4.5),
                  half_width=3.0, height=2.6, taper=1.0)
        # the turn: corridor runs along y for ~16 m and then is closed by a wall
        yc_end = gap_y_near + turn * 18.0
        add_ridge(H, X, Y, (xb, gap_y_near + turn * 2.0), (xb, yc_end + turn * 3.0),
                  half_width=3.0, height=2.6, taper=1.0)
        add_ridge(H, X, Y, (xr + 1.0, gap_y_near + turn * 5.5), (xr + 1.0, yc_end + turn * 3.0),
                  half_width=3.0, height=2.6, taper=1.0)
        add_ridge(H, X, Y, (xr - 1.0, yc_end), (xb + 1.5, yc_end), half_width=3.0, height=2.6, taper=1.0)
        notes.update(ridge_x=xr, gap_near=gap_y_near, gap_far=gap_y_far, turn=int(turn))
        _scatter_rocks(H, rock, X, Y, rng, 14, res, clear, forbid=np.abs(X - xr) < 14)

    elif kind == "mixed":
        # soft patch somewhere on the direct route + a wash with one crossing. The crossing is kept
        # clear of the patch (a crossing inside the patch would make the instance infeasible).
        cx, cy = rng.uniform(-14, 6), rng.uniform(-5, 5)
        rx, ry = rng.uniform(7, 10), rng.uniform(7, 10)
        add_soft_patch(soft, X, Y, cx, cy, rx, ry, rng.uniform(-0.6, 0.6), core=0.9, edge=4.0)
        hidden = (soft > 0.0) if rng.random() < 0.5 else None
        xw = rng.uniform(max(14.0, cx + rx + 5.0), 22.0)
        cross = rng.uniform(-6, 6)
        add_ridge(H, X, Y, (xw, -40.0), (xw, 40.0), half_width=2.5, height=1.8,
                  gaps=[(cross + 40.0, 4.0)], taper=2.0, sign=-1.0)
        notes.update(soft_patch=(cx, cy), wash_x=xw, crossing_y=cross)
        _scatter_rocks(H, rock, X, Y, rng, 18, res, clear, forbid=(soft > 0.05) | (np.abs(X - xw) < 5))

    elif kind == "open":
        _scatter_rocks(H, rock, X, Y, rng, 20, res, clear)
    else:
        raise ValueError(kind)

    return _finish(kind, seed, N, res, H, soft, rock, start, goal, notes, hidden)


def appearance_texture(t: Terrain, rng=None, upsample=4):
    """RGB texture (uint8) for the terrain visual. Soft sand is only subtly different
    from firm ground (slightly paler/yellower) so an appearance classifier is unreliable
    at range, which is the point of the study."""
    rng = rng or np.random.default_rng(t.seed + 1000)
    N = t.N * upsample
    soft = ndimage.zoom(np.where(t.hidden, 0.0, t.soft), upsample, order=1)
    slope = ndimage.zoom(t.slope_deg, upsample, order=1)
    rock = ndimage.zoom(t.rock.astype(float), upsample, order=0) > 0.5
    base = np.array([196, 168, 118], float)          # firm desert pavement
    sand = np.array([216, 194, 136], float)          # loose sand, a bit paler
    rockc = np.array([120, 104, 88], float)
    img = base[None, None, :] * (1 - soft[..., None]) + sand[None, None, :] * soft[..., None]
    img = np.where(rock[..., None], rockc, img)
    # shading from slope + grain noise
    img *= (1.0 - 0.012 * slope)[..., None]
    img += rng.normal(0, 6.0, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":   # quick self-check
    for k in ["soft_field", "lee_dune", "dead_end", "mixed"]:
        t = make_terrain(k, 0)
        print(k, "H range", t.H.min(), t.H.max(), "max slope %.1f" % t.slope_deg.max(),
              "lethal %%: %.1f" % (100 * t.lethal.mean()), "soft>0.5 %%: %.1f" % (100 * (t.soft > 0.5).mean()))
