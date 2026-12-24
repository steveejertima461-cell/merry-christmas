#!/usr/bin/env python3
"""
cozy_pixel_room.py — a tiny CPU 3D renderer for a cozy pixel-art Christmas room
==============================================================================

Required packages
    pip install pygame numpy
Optional (only used if pygame's mixer cannot open an audio device)
    pip install sounddevice

Run
    python cozy_pixel_room.py            # 540x720 window, music on
    python cozy_pixel_room.py --mute     # visuals only
    python cozy_pixel_room.py --scale 4  # bigger window (720x960)

Controls:  Esc or closing the window quits  ·  M toggles mute

How it works
------------
1. GEOMETRY / RAY CASTING. The room is built from analytic primitives
   (planes, boxes, ellipsoids, cones). The camera never moves, so every camera
   ray is traced exactly ONCE at start-up into a "G-buffer": hit position,
   surface normal, procedural albedo (planks, bricks, rug, wallpaper...) and a
   tag marking special surfaces (fire opening, window glass, glowing embers).
   Albedo is traced at 2x2 supersampling and averaged, so textures stay crisp
   instead of shimmering.

2. BAKED LIGHT TRANSPORT. For every light L and pixel p we also bake once
        G[p, L] = shadow(p, L) * wrappedLambert(N, dir) / (1 + (dist/radius)^2)
   using real shadow rays against the scene. Because the lights never move,
   per-frame lighting is a single matrix product:
        light_rgb[p] = ambient[p] * ambient_rgb + G[p, :] @ (intensity * colour)
   so flickering fire, twinkling bulbs and the room lights dimming cost ~0.

3. DYNAMIC LAYERS drawn on top each frame:
   * a Doom-style fire simulation, sampled perspective-correctly into the
     firebox through the hit point's world coordinates,
   * a night sky + falling snow particles visible only through the window glass,
   * fairy bulbs projected to screen space with a depth test (bulbs on the far
     side of the tree are hidden), twinkling and flashing on melody notes,
   * a sleeping cat re-traced every frame in a small screen patch so it can
     breathe (its ellipsoid radii pulse slowly).

4. POST. Tone curve + vignette, ordered (Bayer) dithering to a limited palette
   for the pixel-art look, nearest-neighbour upscale, then a cheap bloom made by
   shrinking and re-enlarging the emissive buffer and adding it back.

5. AUDIO. "Silent Night" (Franz Gruber, 1818 — public domain) is synthesised
   as a music box: each note is a few decaying sine partials plus an
   inharmonic "tine" click, over a soft arpeggiated accompaniment, a quiet fire
   crackle, and a circular multi-tap reverb so the 48 s loop is seamless. The
   whole animation timeline is exactly one pass of the song.
"""

import argparse
import math
import sys
import time

import numpy as np

try:
    import pygame
except ImportError:  # the renderer core still works headless (for testing)
    pygame = None


# =============================================================================
# Configuration
# =============================================================================
LOW_W, LOW_H = 180, 240          # internal pixel-art resolution (portrait)
DEFAULT_SCALE = 3                 # window = 540 x 720
FPS = 30
BPM = 90
BEATS_PER_LOOP = 72               # 24 bars of 3/4
LOOP_SECONDS = BEATS_PER_LOOP * 60.0 / BPM   # = 48 s: one song == one cycle
SAMPLE_RATE = 44100
PALETTE_LEVELS = 20               # per-channel levels after dithering

EPS = 1e-4
INF = 1e9

# Fixed pinhole camera looking into the back-left corner of the room.
CAM_EYE = (1.35, 2.25, -0.35)
CAM_TARGET = (-0.70, 1.20, 4.00)
FOCAL = 128.0                     # focal length in low-res pixels

# Room shell: x in [-ROOM_X, ROOM_X], y in [0, ROOM_Y], back wall at z=ROOM_Z
ROOM_X, ROOM_Y, ROOM_Z = 2.4, 4.0, 5.0

# Key layout anchors (world units ~ metres)
FIREBOX = dict(x=-1.90, z0=2.35, z1=3.05, y0=0.08, y1=0.92)   # opening in fireplace face
WINDOW = dict(x0=-0.15, x1=1.55, y0=1.30, y1=3.15)              # glass on back wall
TREE_C = (-1.20, 4.05)                                          # (x, z) of the tree axis
TREE_TIERS = [  # (base_y, apex_y, base_radius) — stacked cones
    (0.32, 1.65, 0.85), (0.90, 2.20, 0.70), (1.45, 2.70, 0.54),
    (1.95, 3.10, 0.38), (2.40, 3.38, 0.23)]
STAR_POS = (TREE_C[0], 3.47, TREE_C[1])
CAT_BODY = (1.47, 0.78, 2.30)

# Light indices (order of LIGHTS in build_scene)
L_ROOM, L_FIRE, L_TREE_WARM, L_TREE_RED, L_TREE_BLUE, L_STAR, L_MOON, L_CANDLE = range(8)

# Fairy-bulb colour groups; melody notes flash the matching group.
BULB_COLOURS = np.array([
    (1.00, 0.86, 0.55),   # warm white
    (1.00, 0.55, 0.14),   # amber
    (1.00, 0.20, 0.16),   # red
    (0.35, 1.00, 0.40),   # green
    (0.35, 0.58, 1.00),   # blue
])


# =============================================================================
# Small math helpers
# =============================================================================
def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def frac(x):
    return x - np.floor(x)


def hash2(a, b, seed=0.0):
    """Deterministic pseudo-random value in [0,1) from two numbers (classic
    GLSL sin-hash, fine for texture variation)."""
    return frac(np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def C(*c):
    return np.array(c, dtype=np.float64)


# =============================================================================
# Camera — pinhole model with an orthonormal basis
# =============================================================================
class Camera:
    """Ray for pixel (px, py):  d = fwd + (px-cx)/f * right + (cy-py)/f * up.
    Projection is the inverse: x_screen = cx + f * (rel.right)/(rel.fwd), etc."""

    def __init__(self, eye, target, focal, w, h):
        self.eye = np.asarray(eye, float)
        f = normalize(np.asarray(target, float) - self.eye)
        r = normalize(np.cross([0.0, 1.0, 0.0], f))
        self.fwd, self.right, self.up = f, r, np.cross(f, r)
        self.focal, self.cx, self.cy = focal, w / 2.0, h / 2.0
        self.w, self.h = w, h

    def rays(self, ss=1):
        ys, xs = np.mgrid[0:self.h * ss, 0:self.w * ss].astype(np.float64)
        a = (((xs + 0.5) / ss - self.cx) / self.focal).reshape(-1, 1)
        b = ((self.cy - (ys + 0.5) / ss) / self.focal).reshape(-1, 1)
        return normalize(self.fwd + a * self.right + b * self.up)

    def project(self, P):
        rel = np.asarray(P, float) - self.eye
        zc = rel @ self.fwd
        sx = self.cx + self.focal * (rel @ self.right) / zc
        sy = self.cy - self.focal * (rel @ self.up) / zc
        return sx, sy, np.linalg.norm(rel, axis=-1)


# =============================================================================
# Primitives — each returns ray distance t (INF on miss) and the normal
# =============================================================================
class Primitive:
    def __init__(self, mat, casts=True, **props):
        self.mat, self.casts, self.props = mat, casts, props


class Plane(Primitive):
    """Axis-aligned infinite plane: t = (value - O[axis]) / D[axis]."""

    def __init__(self, axis, value, normal, mat):
        super().__init__(mat, casts=False)
        self.axis, self.value, self.normal = axis, value, C(*normal)

    def intersect(self, O, D, want_normal=True):
        d = D[:, self.axis]
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        t = (self.value - O[..., self.axis]) / d
        t = np.where(t > EPS, t, INF)
        return t, (np.broadcast_to(self.normal, D.shape) if want_normal else None)


class Box(Primitive):
    """Axis-aligned box via the slab method: the ray is inside the box between
    the largest entry distance and the smallest exit distance over x, y, z."""

    def __init__(self, lo, hi, mat, **kw):
        super().__init__(mat, **kw)
        self.lo, self.hi = C(*lo), C(*hi)

    def intersect(self, O, D, want_normal=True):
        inv = 1.0 / np.where(np.abs(D) < 1e-12, 1e-12, D)
        t1, t2 = (self.lo - O) * inv, (self.hi - O) * inv
        tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
        tn, tf = tmin.max(axis=1), tmax.min(axis=1)
        t = np.where((tf >= tn) & (tn > EPS), tn, INF)
        N = None
        if want_normal:
            axis = tmin.argmax(axis=1)
            rows = np.arange(len(D))
            N = np.zeros_like(D)
            N[rows, axis] = -np.sign(D[rows, axis])
        return t, N


class Ellipsoid(Primitive):
    """Ellipsoid (sphere if radii equal): scale space by 1/R so it becomes a unit
    sphere, solve the quadratic, normal = gradient (P-c)/R^2."""

    def __init__(self, c, R, mat, casts=False, **kw):
        super().__init__(mat, casts=casts, **kw)
        self.c = C(*c)
        self.R = C(*R) if np.ndim(R) else C(R, R, R)

    def intersect(self, O, D, want_normal=True):
        o, d = (O - self.c) / self.R, D / self.R
        a = np.sum(d * d, axis=-1)
        b = np.sum(o * d, axis=-1)
        cc = np.sum(o * o, axis=-1) - 1.0
        disc = b * b - a * cc
        sq = np.sqrt(np.maximum(disc, 0.0))
        t0, t1 = (-b - sq) / a, (-b + sq) / a
        t = np.where(t0 > EPS, t0, np.where(t1 > EPS, t1, INF))
        t = np.where(disc > 0, t, INF)
        N = None
        if want_normal:
            P = O + D * t[:, None]
            N = normalize((P - self.c) / self.R ** 2)
        return t, N


class Cone(Primitive):
    """Upright cone (apex up) clipped to [base_y, apex_y].
    Implicit form: (x-ax)^2 + (z-az)^2 = k^2 (ay - y)^2 with k = radius/height.
    The bottom rim is scalloped by angle so each tree tier has branch tips."""

    def __init__(self, apex, base_y, base_r, mat, notches=9, phase=0.0, **kw):
        super().__init__(mat, **kw)
        self.A = C(*apex)
        self.base_y = base_y
        self.h = apex[1] - base_y
        self.k = base_r / self.h
        self.notches, self.phase = notches, phase

    def intersect(self, O, D, want_normal=True):
        o = O - self.A
        k2 = self.k ** 2
        ox, oy, oz = o[..., 0], o[..., 1], o[..., 2]
        dx, dy, dz = D[:, 0], D[:, 1], D[:, 2]
        a = dx * dx + dz * dz - k2 * dy * dy
        b = 2.0 * (ox * dx + oz * dz - k2 * oy * dy)
        c = ox * ox + oz * oz - k2 * oy * oy
        disc = b * b - 4.0 * a * c
        sq = np.sqrt(np.maximum(disc, 0.0))
        a = np.where(np.abs(a) < 1e-9, 1e-9, a)
        r0, r1 = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
        lo, hi = np.minimum(r0, r1), np.maximum(r0, r1)

        def valid(r):
            y = oy + r * dy                         # height relative to apex (<= 0)
            ang = np.arctan2(oz + r * dz, ox + r * dx)
            scallop = 0.5 + 0.5 * np.cos(ang * self.notches + self.phase)
            ymin = -self.h * (1.0 - 0.14 * scallop)  # wavy lower rim
            return (disc >= 0) & (r > EPS) & (y <= 0) & (y >= ymin)

        t = np.where(valid(lo), lo, np.where(valid(hi), hi, INF))
        N = None
        if want_normal:
            P = O + D * t[:, None]
            X, Z = P[:, 0] - self.A[0], P[:, 2] - self.A[2]
            N = normalize(np.stack([X, k2 * (self.A[1] - P[:, 1]), Z], -1))
        return t, N


def trace(prims, O, D):
    """Closest hit over all primitives: returns t, normal, primitive index."""
    n = len(D)
    best_t = np.full(n, INF)
    best_N = np.zeros((n, 3))
    best_i = np.full(n, -1)
    for i, p in enumerate(prims):
        t, N = p.intersect(O, D)
        m = t < best_t
        best_t[m], best_N[m], best_i[m] = t[m], N[m], i
    return best_t, best_N, best_i


# =============================================================================
# Scene construction
# =============================================================================
class Light:
    def __init__(self, name, pos, colour, radius, wrap=0.2, shadows=True, shadow_floor=0.12):
        self.name, self.pos, self.colour = name, C(*pos), C(*colour)
        self.radius, self.wrap, self.shadows, self.shadow_floor = radius, wrap, shadows, shadow_floor


def tree_radius(y):
    """Outer radius of the stacked tree cones at height y (for decorations)."""
    r = 0.0
    for by, ay, br in TREE_TIERS:
        if by <= y <= ay:
            r = max(r, br * (ay - y) / (ay - by))
    return r


def build_scene():
    S = []
    add = S.append

    # --- Room shell (normals point inward) ---------------------------------
    add(Plane(1, 0.0, (0, 1, 0), "floor"))
    add(Plane(1, ROOM_Y, (0, -1, 0), "ceiling"))
    add(Plane(0, -ROOM_X, (1, 0, 0), "stonewall"))
    add(Plane(0, ROOM_X, (-1, 0, 0), "wall"))
    add(Plane(2, ROOM_Z, (0, 0, -1), "wall"))
    for zc in (1.25, 2.65, 4.05):                       # ceiling beams
        add(Box((-ROOM_X, 3.78, zc - 0.13), (ROOM_X, ROOM_Y, zc + 0.13), "wood"))

    # --- Fireplace on the left wall -----------------------------------------
    add(Box((-2.4, 0.0, 2.0), (-1.9, 1.25, 3.4), "fireplace"))
    add(Box((-2.4, 0.0, 1.9), (-1.70, 0.07, 3.5), "stone"))           # hearth
    add(Box((-2.4, 1.25, 1.92), (-1.80, 1.36, 3.48), "wood"))         # mantel
    add(Box((-2.4, 1.36, 2.15), (-2.12, ROOM_Y, 3.25), "stonewall"))  # chimney breast
    add(Box((-1.97, 0.08, 2.45), (-1.84, 0.19, 2.95), "log", casts=False))
    add(Box((-1.95, 0.18, 2.55), (-1.86, 0.27, 2.85), "log", casts=False))
    # candles on the mantel
    for z in (2.05, 3.35):
        add(Box((-2.22, 1.36, z - 0.04), (-2.14, 1.55, z + 0.04), "solid", casts=False,
                colour=C(0.92, 0.86, 0.74)))
    # wreath: ring of green spheres on the chimney breast + a red bow
    wc = np.array([-2.07, 2.45, 2.70])
    for i in range(20):
        a = i / 20 * 2 * math.pi
        p = wc + np.array([0.0, 0.31 * math.sin(a), 0.31 * math.cos(a)])
        add(Ellipsoid(p, 0.075, "garland"))
        if i % 4 == 1:
            add(Ellipsoid(p + [0.06, 0.02, 0.0], 0.025, "solid", colour=C(0.85, 0.1, 0.1)))
    add(Ellipsoid(wc + [0.03, -0.31, 0.0], (0.04, 0.06, 0.1), "solid", colour=C(0.8, 0.08, 0.08)))
    # garland swags along the mantel front, with bulbs
    bulbs = []
    for s in range(3):
        z0 = 1.95 + s * 0.5
        for j in range(9):
            fz = j / 8
            y = 1.24 - 0.13 * math.sin(math.pi * fz)
            add(Ellipsoid((-1.77, y, z0 + fz * 0.5), 0.055, "garland"))
        for j in range(1, 6):
            fz = j / 6
            y = 1.20 - 0.13 * math.sin(math.pi * fz)
            bulbs.append(((-1.71, y, z0 + fz * 0.5), j % 2))
        add(Ellipsoid((-1.74, 1.25, z0), (0.03, 0.05, 0.06), "solid", colour=C(0.8, 0.08, 0.08)))
    # stockings
    for z, col in ((2.15, C(0.72, 0.10, 0.09)), (2.70, C(0.12, 0.45, 0.22)), (3.25, C(0.72, 0.10, 0.09))):
        add(Box((-1.80, 0.78, z - 0.07), (-1.74, 1.20, z + 0.07), "stocking", colour=col, top=1.20))
        add(Box((-1.80, 0.78, z - 0.19), (-1.74, 0.89, z + 0.07), "stocking", colour=col, top=1.20))

    # --- Christmas tree in the back-left corner -----------------------------
    tx, tz = TREE_C
    for i, (by, ay, br) in enumerate(TREE_TIERS):
        add(Cone((tx, ay, tz), by, br, "tree", notches=9 + 2 * i, phase=i * 1.7))
    add(Box((tx - 0.08, 0.14, tz - 0.08), (tx + 0.08, 0.34, tz + 0.08), "solid", colour=C(0.30, 0.18, 0.10)))
    add(Box((tx - 0.22, 0.0, tz - 0.22), (tx + 0.22, 0.16, tz + 0.22), "basket"))
    # ornaments (golden-angle spiral so they spread evenly)
    orn_cols = [C(0.80, 0.08, 0.08), C(0.90, 0.68, 0.20), C(0.18, 0.32, 0.80), C(0.80, 0.80, 0.86)]
    for k in range(26):
        y = 0.55 + k / 26 * 2.55
        a = k * 2.39996 + 0.4
        r = tree_radius(y) + 0.015
        add(Ellipsoid((tx + r * math.cos(a), y, tz + r * math.sin(a)), 0.05 + 0.012 * (k % 3 == 0),
                      "solid", colour=orn_cols[k % 4]))
    # fairy bulbs on a spiral (bottom -> top)
    for k in range(64):
        s = (k + 0.5) / 64
        y = 0.42 + s * 2.85
        a = -2.1 + s * 2 * math.pi * 7.0
        r = tree_radius(y) + 0.03
        bulbs.append(((tx + r * math.cos(a), y, tz + r * math.sin(a)), k % 5))

    # --- Presents ------------------------------------------------------------
    gifts = [((-1.65, 0, 1.50), (-1.30, 0.30, 1.82), C(0.72, 0.10, 0.10), C(0.92, 0.72, 0.25)),
             ((-1.25, 0, 1.62), (-0.98, 0.20, 1.90), C(0.12, 0.45, 0.22), C(0.85, 0.15, 0.12)),
             ((-1.00, 0, 3.32), (-0.68, 0.26, 3.62), C(0.18, 0.28, 0.64), C(0.88, 0.88, 0.92)),
             ((-0.60, 0, 3.58), (-0.30, 0.22, 3.86), C(0.88, 0.66, 0.22), C(0.80, 0.10, 0.10)),
             ((-1.55, 0, 3.28), (-1.25, 0.30, 3.58), C(0.45, 0.18, 0.50), C(0.92, 0.72, 0.25)),
             ((-0.95, 0, 3.74), (-0.70, 0.16, 3.96), C(0.88, 0.84, 0.76), C(0.15, 0.50, 0.25))]
    for lo, hi, col, rib in gifts:
        add(Box(lo, hi, "present", colour=col, ribbon=rib))

    # --- Window with curtains on the back wall -------------------------------
    w = WINDOW
    add(Box((w["x0"] - 0.07, w["y0"] - 0.08, 4.84), (w["x1"] + 0.07, w["y0"], 5.0), "paint"))  # sill
    add(Box((w["x0"] - 0.35, 0.95, 4.86), (w["x0"] + 0.03, 3.36, 4.98), "curtain"))
    add(Box((w["x1"] - 0.03, 0.95, 4.86), (w["x1"] + 0.35, 3.36, 4.98), "curtain"))
    add(Box((w["x0"] - 0.45, 3.36, 4.90), (w["x1"] + 0.45, 3.41, 4.95), "solid",
            colour=C(0.25, 0.15, 0.08)))

    # --- Teal armchair (faces the fire) with a plaid throw -------------------
    add(Box((1.05, 0.10, 1.75), (2.10, 0.58, 2.85), "fabric"))
    add(Box((1.10, 0.58, 1.88), (1.85, 0.68, 2.72), "cushion"))
    add(Box((1.82, 0.58, 1.75), (2.15, 1.42, 2.85), "fabric"))
    add(Ellipsoid((1.985, 1.42, 2.30), (0.165, 0.09, 0.55), "fabric", casts=True))
    for z0, z1 in ((1.60, 1.88), (2.72, 3.00)):
        add(Box((1.02, 0.58, z0), (2.15, 0.84, z1), "fabric"))
        add(Ellipsoid((1.585, 0.84, (z0 + z1) / 2), (0.565, 0.06, 0.14), "fabric", casts=True))
    add(Box((1.78, 0.70, 2.38), (2.20, 1.52, 2.74), "plaid"))
    for x in (1.10, 1.98):
        for z in (1.66, 2.86):
            add(Box((x, 0.0, z), (x + 0.07, 0.10, z + 0.07), "solid", colour=C(0.25, 0.14, 0.07)))

    # --- Lights --------------------------------------------------------------
    lights = [
        Light("room", (0.40, 3.40, 1.20), (1.00, 0.86, 0.66), 4.8, wrap=0.35),
        Light("fire", (-1.62, 0.45, 2.70), (1.00, 0.50, 0.18), 1.7),
        Light("tree_warm", (-0.70, 0.95, 3.20), (1.00, 0.72, 0.38), 1.3, shadows=False),
        Light("tree_red", (-1.05, 1.75, 3.33), (1.00, 0.30, 0.22), 1.1, shadows=False),
        Light("tree_blue", (-0.55, 1.55, 3.55), (0.35, 0.60, 1.00), 1.1, shadows=False),
        Light("star", (STAR_POS[0], 3.52, STAR_POS[2] - 0.15), (1.00, 0.85, 0.50), 1.0, shadows=False),
        Light("moon", (0.70, 2.25, 4.78), (0.45, 0.58, 1.00), 3.0, wrap=0.2, shadows=False),
        Light("candles", (-2.00, 1.62, 2.70), (1.00, 0.68, 0.35), 0.9, shadows=False),
    ]
    return S, lights, bulbs


# =============================================================================
# Procedural materials (albedo + special-surface tags)
# =============================================================================
TAG_NONE, TAG_FIRE, TAG_GLASS, TAG_EMBER = 0, 1, 2, 4


def brick(P, N, base, mortar, bw=0.24, bh=0.10, var=0.35):
    """Running-bond bricks: pick the two in-plane coordinates from the normal,
    offset every other row by half a brick, mortar where the fraction is small."""
    ax = np.abs(N)
    s = np.where(ax[:, 0] > 0.5, P[:, 2], P[:, 0])
    t = np.where(ax[:, 1] > 0.5, P[:, 2], P[:, 1])
    row = np.floor(t / bh)
    ss = s + (row % 2) * bw * 0.5
    col = np.floor(ss / bw)
    fs, ft = ss / bw - col, t / bh - row
    h = hash2(row, col)
    rgb = base * (1.0 - var + 2 * var * h)[:, None]
    m = (fs < 0.07) | (ft < 0.13)
    rgb[m] = mortar
    return rgb


def rug_pattern(lx, lz, hx, hz):
    RED, DARK, GREEN = C(0.64, 0.12, 0.09), C(0.34, 0.05, 0.05), C(0.14, 0.40, 0.22)
    CREAM, GOLD = C(0.90, 0.82, 0.64), C(0.88, 0.62, 0.24)
    ax, az = np.abs(lx), np.abs(lz)
    out = np.tile(RED, (len(lx), 1))
    # diamond lattice field
    p, q = frac((lx + lz) * 3.0), frac((lx - lz) * 3.0)
    out[(np.abs(p - 0.5) < 0.06) | (np.abs(q - 0.5) < 0.06)] = DARK
    dots = np.minimum(p, 1 - p) ** 2 + np.minimum(q, 1 - q) ** 2 < 0.012
    out[dots] = GOLD
    # central medallion (diamond metric)
    dm = ax / hx + az / hz
    out[dm < 0.62] = GREEN
    out[(dm < 0.50) & (dm > 0.44)] = CREAM
    out[dm < 0.22] = RED
    out[dm < 0.10] = GOLD
    # borders, outside-in
    edge = np.minimum(hx - ax, hz - az)
    along = np.where(hx - ax < hz - az, lz, lx)
    zig = (np.floor(along * 9 + edge * 18) % 2) == 0
    out[(edge < 0.20) & (edge >= 0.08)] = np.where(zig[(edge < 0.20) & (edge >= 0.08), None], CREAM, GREEN)
    out[(edge < 0.08) | ((edge >= 0.20) & (edge < 0.24))] = GREEN * 0.75
    out[edge < 0.03] = CREAM * 0.85
    return out


def paint(prim, P, N):
    """Return (albedo rgb, tag) for the hits P/N of one primitive."""
    n = len(P)
    tag = np.zeros(n, np.int8)
    m = prim.mat
    x, y, z = P[:, 0], P[:, 1], P[:, 2]

    if m == "floor":                                   # perspective-correct planks
        pw, pl = 0.30, 1.30
        ci = np.floor(x / pw)
        zz = z + hash2(ci, 3.0) * pl
        ri = np.floor(zz / pl)
        h = hash2(ci, ri)
        tone = 0.74 + 0.38 * h + 0.05 * np.sin(zz * 21 + h * 9 + np.sin(x * 37))
        rgb = C(0.66, 0.40, 0.19) * tone[:, None]
        rgb[((x / pw - ci) < 0.06) | ((zz / pl - ri) < 0.018)] *= 0.45
        rx, rz, hx, hz = -0.35, 2.55, 1.15, 0.80
        lx, lz = x - rx, z - rz
        rug = (np.abs(lx) <= hx) & (np.abs(lz) <= hz)
        if rug.any():
            rgb[rug] = rug_pattern(lx[rug], lz[rug], hx, hz)
        fringe = (np.abs(lz) <= hz) & (np.abs(lx) > hx) & (np.abs(lx) < hx + 0.07) & (np.floor(lz * 30) % 2 == 0)
        rgb[fringe] = C(0.86, 0.80, 0.66)

    elif m == "ceiling":
        rgb = np.tile(C(0.74, 0.66, 0.54), (n, 1)) * (0.94 + 0.06 * hash2(np.floor(x * 9), np.floor(z * 9)))[:, None]

    elif m == "wall":                                  # warm plaster + window
        s = np.where(np.abs(N[:, 2]) > 0.5, x, z)
        rgb = np.tile(C(0.82, 0.73, 0.58), (n, 1)) * (0.95 + 0.05 * hash2(np.floor(s * 12), np.floor(y * 12)))[:, None]
        rgb[y < 0.13] = C(0.36, 0.21, 0.11)
        back = N[:, 2] < -0.5
        w = WINDOW
        inside = back & (x > w["x0"]) & (x < w["x1"]) & (y > w["y0"]) & (y < w["y1"])
        fw = 0.06
        frame = inside & ((x < w["x0"] + fw) | (x > w["x1"] - fw) | (y < w["y0"] + fw) | (y > w["y1"] - fw))
        cols = (w["x1"] - w["x0"]) / 4
        mull = inside & ((np.abs(frac((x - w["x0"]) / cols + 0.5) - 0.5) * cols < 0.022) |
                         (np.abs(y - (w["y0"] + w["y1"]) / 2) < 0.025))
        glass = inside & ~frame & ~mull
        rgb[inside] = C(0.88, 0.84, 0.76)
        rgb[glass] = C(0.02, 0.02, 0.03)
        tag[glass] = TAG_GLASS

    elif m == "stonewall":                             # pale sandstone blocks
        rgb = brick(P, N, C(0.80, 0.72, 0.58), C(0.56, 0.50, 0.42), bw=0.36, bh=0.17, var=0.12)

    elif m == "fireplace":                             # red brick + arched opening
        rgb = brick(P, N, C(0.62, 0.27, 0.16), C(0.55, 0.50, 0.44))
        fb = FIREBOX
        front = N[:, 0] > 0.5
        zc, hw = (fb["z0"] + fb["z1"]) / 2, (fb["z1"] - fb["z0"]) / 2
        arch_top = 0.72 + 0.20 * np.sqrt(np.clip(1 - ((z - zc) / hw) ** 2, 0, 1))
        opening = front & (np.abs(z - zc) < hw) & (y > fb["y0"]) & (y < arch_top)
        soot = front & (np.abs(z - zc) < hw + 0.07) & (y < arch_top + 0.07) & ~opening
        rgb[soot] *= 0.55
        rgb[opening] = C(0.05, 0.03, 0.02)
        tag[opening] = TAG_FIRE

    elif m == "stone":
        rgb = brick(P, N, C(0.52, 0.49, 0.45), C(0.40, 0.38, 0.35), bw=0.30, bh=0.30, var=0.1)

    elif m == "wood":
        g = np.sin((x + z) * 33 + y * 7 + 3 * np.sin(x * 3))
        rgb = C(0.42, 0.24, 0.12) * (0.86 + 0.1 * g)[:, None]

    elif m == "log":
        rgb = C(0.20, 0.11, 0.06) * (0.8 + 0.3 * hash2(np.floor(z * 25), np.floor(y * 40)))[:, None]
        ember = hash2(np.floor(z * 18), np.floor(y * 30), 2.0) > 0.72
        tag[ember] = TAG_EMBER

    elif m == "tree":
        ang = np.arctan2(z - TREE_C[1], x - TREE_C[0])
        apex = prim.A[1]
        u = np.clip((apex - y) / prim.h, 0, 1)           # 0 at tier top .. 1 at rim
        h = hash2(np.floor(ang * 16), np.floor(y * 30))
        tone = (0.5 + 0.65 * u ** 0.8) * (0.72 + 0.5 * h)
        rgb = C(0.10, 0.36, 0.16) * tone[:, None]
        rgb[h > 0.94] = C(0.30, 0.58, 0.30)

    elif m == "garland":
        rgb = C(0.08, 0.30, 0.12) * (0.7 + 0.5 * hash2(np.floor(x * 50 + z * 37), np.floor(y * 50)))[:, None]

    elif m == "present":
        c = (prim_lo(prim) + prim_hi(prim)) / 2
        rgb = np.tile(prim.props["colour"], (n, 1))
        w = 0.035
        rib = ((np.abs(x - c[0]) < w) & (np.abs(N[:, 0]) < 0.5)) | ((np.abs(z - c[2]) < w) & (np.abs(N[:, 2]) < 0.5))
        rgb[rib] = prim.props["ribbon"]

    elif m == "stocking":
        rgb = np.tile(prim.props["colour"], (n, 1))
        rgb[y > prim.props["top"] - 0.08] = C(0.92, 0.90, 0.86)

    elif m == "curtain":                               # vertical folds
        rgb = C(0.66, 0.12, 0.10) * (0.78 + 0.22 * np.sin(x * 55))[:, None]

    elif m == "fabric":
        rgb = C(0.14, 0.46, 0.42) * (0.88 + 0.18 * hash2(np.floor((x + z) * 22), np.floor(y * 22)))[:, None]

    elif m == "cushion":
        rgb = C(0.18, 0.54, 0.48) * (0.9 + 0.12 * hash2(np.floor(x * 20), np.floor(z * 20)))[:, None]

    elif m == "plaid":
        a = frac((y + z) * 6) < 0.25
        b = frac((y - z) * 6 + 0.3) < 0.25
        rgb = np.tile(C(0.90, 0.85, 0.72), (n, 1))
        rgb[a | b] = C(0.72, 0.30, 0.22)
        rgb[a & b] = C(0.48, 0.16, 0.12)

    elif m == "basket":
        rgb = C(0.58, 0.34, 0.16) * (0.8 + 0.25 * ((np.floor(x * 18) + np.floor(y * 18) + np.floor(z * 18)) % 2))[:, None]

    elif m == "paint":
        rgb = np.tile(C(0.88, 0.84, 0.76), (n, 1))

    else:  # "solid" — flat colour (ornaments, trunk, candles, bows ...)
        rgb = np.tile(prim.props["colour"], (n, 1))

    return rgb, tag


def prim_lo(p):
    return p.lo


def prim_hi(p):
    return p.hi


def paint_all(prims, P, N, idx):
    rgb = np.zeros((len(P), 3))
    tag = np.zeros(len(P), np.int8)
    for i, p in enumerate(prims):
        m = idx == i
        if m.any():
            rgb[m], tag[m] = paint(p, P[m], N[m])
    return rgb, tag


# =============================================================================
# Lighting
# =============================================================================
def light_terms(P, N, lights, casters=()):
    """G[p, L] = shadow * wrapped-Lambert * 1/(1+(d/r)^2).
    Shadow rays start slightly off the surface and test every caster up to the
    light's distance; blocked pixels keep a little light (shadow_floor) so
    shadows read as soft and not pitch black."""
    G = np.zeros((len(P), len(lights)), np.float32)
    for li, L in enumerate(lights):
        v = L.pos - P
        dist = np.linalg.norm(v, axis=1) + 1e-9
        l = v / dist[:, None]
        lam = np.clip((np.sum(N * l, axis=1) + L.wrap) / (1 + L.wrap), 0, 1)
        g = lam / (1.0 + (dist / L.radius) ** 2)
        if casters and L.shadows:
            sel = np.nonzero(g > 2e-3)[0]
            O = P[sel] + N[sel] * 0.004
            Dl, md = l[sel], dist[sel] - 0.02
            blocked = np.zeros(len(sel), bool)
            for p in casters:
                todo = np.nonzero(~blocked)[0]
                if len(todo) == 0:
                    break
                t, _ = p.intersect(O[todo], Dl[todo], want_normal=False)
                blocked[todo[t < md[todo]]] = True
            g[sel[blocked]] *= L.shadow_floor
        G[:, li] = g
    return G


# =============================================================================
# Animation timeline (one loop == one pass of the song)
# =============================================================================
def timeline(t):
    """Scalar 'director' values for time t in [0, LOOP_SECONDS)."""
    room = 1.0 - smoothstep(5.0, 13.0, t) + smoothstep(42.5, 47.5, t)   # lights dim, then return
    bulbs = smoothstep(1.5, 15.0, t) * (1.0 - smoothstep(44.0, 47.6, t))  # string lights up in order
    return dict(
        room=room,
        bulbs=bulbs,
        star=smoothstep(0.9, 1.0, bulbs),
        fire=0.45 + 0.50 * (1.0 - room),               # fire builds as the room darkens
        snow=30 + 140 * smoothstep(3.0, 26.0, t) - 140 * smoothstep(43.0, 47.5, t),
    )


# =============================================================================
# Fire — classic "Doom fire" cellular automaton
# =============================================================================
class FireSim:
    """Heat 0..36 per cell. Each step every cell copies the heat of the cell
    below it, minus a random decay, shifted sideways by -1..+1 (wind). The
    bottom row is the fuel line, scaled by the fire level."""

    def __init__(self, w=18, h=24, seed=1):
        self.w, self.h = w, h
        self.heat = np.zeros((h, w), np.int16)
        self.rng = np.random.default_rng(seed)
        keys = [(0, (0, 0, 0)), (5, (0.22, 0.02, 0.01)), (11, (0.58, 0.08, 0.02)), (18, (0.95, 0.30, 0.04)),
                (25, (1.0, 0.56, 0.12)), (31, (1.0, 0.82, 0.36)), (36, (1.0, 0.96, 0.78))]
        xs, cs = [k for k, _ in keys], np.array([c for _, c in keys], float)
        self.palette = np.stack([np.interp(np.arange(37), xs, cs[:, i]) for i in range(3)], 1)
        xx = np.linspace(-1, 1, w)
        self.profile = np.clip(1.15 - 0.9 * xx ** 2, 0, 1)
        self.ema = None
        self.intensity = 0.0

    def step(self, level):
        rng, cols = self.rng, np.arange(self.w)
        src = level * 36 * self.profile * (0.7 + 0.3 * rng.random(self.w))
        self.heat[-1] = np.clip(src, 0, 36).astype(np.int16)
        for y in range(self.h - 1):
            dst = np.clip(cols + rng.integers(-1, 2, self.w), 0, self.w - 1)
            self.heat[y, dst] = np.maximum(self.heat[y + 1] - rng.integers(0, 3, self.w), 0)
        # live intensity = level modulated by how much heat is in the flames now
        m = float(self.heat[self.h // 3:].mean()) + 1e-3
        self.ema = m if self.ema is None else self.ema * 0.95 + m * 0.05
        self.intensity = float(np.clip(level * (m / self.ema) ** 0.6, 0, 1.2))


# =============================================================================
# Snow outside the window
# =============================================================================
class WindowSnow:
    """Particles live in window (u, v) space; they are mapped onto the glass
    plane in world space and projected, so they line up with the window."""

    def __init__(self, n=200, seed=3):
        rng = self.rng = np.random.default_rng(seed)
        self.u, self.v = rng.random(n), rng.random(n)
        self.speed = rng.uniform(0.05, 0.14, n)
        self.near = rng.random(n) < 0.25
        self.speed[self.near] *= 1.8
        self.phase = rng.random(n) * 6.28
        self.count = 30.0

    def update(self, dt, target):
        self.count += (target - self.count) * min(1.0, dt * 1.5)
        self.v -= self.speed * dt
        wrap = self.v < -0.03
        self.v[wrap] += 1.06
        self.u[wrap] = self.rng.random(wrap.sum())

    def world_points(self, t):
        n = int(round(self.count))
        u = frac(self.u[:n] + 0.025 * np.sin(t * 0.8 + self.phase[:n]))
        w = WINDOW
        return np.stack([w["x0"] + u * (w["x1"] - w["x0"]),
                         w["y0"] + self.v[:n] * (w["y1"] - w["y0"]),
                         np.full(n, ROOM_Z - 0.002)], 1), self.near[:n]


def sky_colour(u, v, rng_seed=7):
    """Night view: gradient sky, moon, stars, snowy hills with pines."""
    top, horizon = C(0.04, 0.06, 0.16), C(0.20, 0.17, 0.34)
    rgb = top + (horizon - top) * (1 - v)[:, None] ** 1.5
    star = hash2(np.floor(u * 40), np.floor(v * 60), 5.0) > 0.975
    rgb[star & (v > 0.45)] = C(0.75, 0.75, 0.9)
    moon = (u - 0.78) ** 2 + ((v - 0.80) * 0.9) ** 2 < 0.007
    rgb[moon] = C(0.98, 0.95, 0.82)
    ground = 0.24 + 0.05 * np.sin(u * 8 + 1) + 0.025 * np.sin(u * 23)
    for cx, hgt, wd in ((0.12, 0.30, 0.09), (0.33, 0.20, 0.07), (0.58, 0.34, 0.10), (0.9, 0.24, 0.08)):
        tri = (v > ground - 0.02) & (v < ground + hgt * (1 - np.abs(u - cx) / wd))
        rgb[tri] = C(0.04, 0.07, 0.10)
        cap = tri & (frac((v - ground) * 14) < 0.25)
        rgb[cap] = C(0.42, 0.48, 0.62)
    snow = v < ground
    rgb[snow] = C(0.50, 0.58, 0.76) * (0.75 + 0.25 * v[snow, None] / 0.3)
    return rgb


# =============================================================================
# The sleeping cat (re-traced each frame so it can breathe)
# =============================================================================
class SleepingCat:
    def __init__(self, cam, depth):
        self.cam = cam
        cx, cy, cz = CAT_BODY
        corners = np.array([[cx + dx, cy + dy, cz + dz] for dx in (-0.4, 0.3)
                            for dy in (-0.15, 0.25) for dz in (-0.4, 0.35)])
        sx, sy, _ = cam.project(corners)
        x0, x1 = max(int(sx.min()) - 2, 0), min(int(sx.max()) + 3, cam.w)
        y0, y1 = max(int(sy.min()) - 2, 0), min(int(sy.max()) + 3, cam.h)
        ys, xs = np.mgrid[y0:y1, x0:x1]
        self.idx = (ys * cam.w + xs).ravel()
        self.D = cam.rays()[self.idx]
        self.depth = depth.ravel()[self.idx]
        self.head_screen = cam.project(np.array([cx - 0.15, cy + 0.12, cz - 0.24]))[:2]

    def parts(self, t):
        b = math.sin(2 * math.pi * t / 3.6)           # slow sleepy breathing
        cx, cy, cz = CAT_BODY
        return [
            ("body", (cx, cy + 0.006 * b, cz), (0.19 * (1 + 0.03 * b), 0.12 * (1 + 0.06 * b), 0.25)),
            ("head", (cx - 0.15, cy + 0.045 + 0.004 * b, cz - 0.23), (0.10, 0.09, 0.10)),
            ("ear", (cx - 0.15, cy + 0.13, cz - 0.28), (0.03, 0.05, 0.03)),
            ("ear", (cx - 0.15, cy + 0.13, cz - 0.18), (0.03, 0.05, 0.03)),
            ("tail", (cx - 0.12, cy - 0.07, cz + 0.12), (0.06, 0.045, 0.20)),
        ]

    def trace(self, t):
        O = self.cam.eye
        best = np.full(len(self.D), INF)
        N = np.zeros((len(self.D), 3))
        which = np.full(len(self.D), -1)
        parts = self.parts(t)
        for k, (_, c, R) in enumerate(parts):
            tt, NN = Ellipsoid(c, R, "cat").intersect(O, self.D)
            m = tt < best
            best[m], N[m], which[m] = tt[m], NN[m], k
        hit = best < self.depth - 0.003
        P = O + self.D[hit] * best[hit, None]
        k = which[hit]
        # orange tabby: stripes from a sine of position, cream muzzle
        rgb = np.tile(C(0.86, 0.48, 0.19), (hit.sum(), 1))
        stripes = np.sin(P[:, 2] * 46 + P[:, 1] * 12) > 0.45
        rgb[stripes] = C(0.55, 0.27, 0.10)
        head_c = parts[1][1]
        muzzle = (k == 1) & (P[:, 0] < head_c[0] - 0.05)
        rgb[muzzle] = C(0.96, 0.82, 0.64)
        return self.idx[hit], P, N[hit], rgb


# =============================================================================
# Tiny 3x5 pixel font for the HUD
# =============================================================================
FONT_ROWS = {  # each glyph: 5 rows of 3 pixels
    "A": (".#.", "#.#", "###", "#.#", "#.#"), "B": ("##.", "#.#", "##.", "#.#", "##."),
    "E": ("###", "#..", "##.", "#..", "###"), "F": ("###", "#..", "##.", "#..", "#.."),
    "G": (".##", "#..", "#.#", "#.#", ".##"), "H": ("#.#", "#.#", "###", "#.#", "#.#"),
    "I": ("###", ".#.", ".#.", ".#.", "###"), "L": ("#..", "#..", "#..", "#..", "###"),
    "M": ("#.#", "###", "###", "#.#", "#.#"), "N": ("##.", "#.#", "#.#", "#.#", "#.#"),
    "O": (".#.", "#.#", "#.#", "#.#", ".#."), "P": ("##.", "#.#", "##.", "#..", "#.."),
    "R": ("##.", "#.#", "##.", "#.#", "#.#"), "S": (".##", "#..", ".#.", "..#", "##."),
    "T": ("###", ".#.", ".#.", ".#.", ".#."), "U": ("#.#", "#.#", "#.#", "#.#", "###"),
    "W": ("#.#", "#.#", "###", "###", "#.#"), "Z": ("###", "..#", ".#.", "#..", "###"),
    "0": ("###", "#.#", "#.#", "#.#", "###"), "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("##.", "..#", ".#.", "#..", "###"), "3": ("##.", "..#", ".#.", "..#", "##."),
    "4": ("#.#", "#.#", "###", "..#", "..#"), "5": ("###", "#..", "##.", "..#", "##."),
    "6": (".##", "#..", "###", "#.#", "###"), "7": ("###", "..#", ".#.", ".#.", ".#."),
    "8": ("###", "#.#", "###", "#.#", "###"), "9": ("###", "#.#", "###", "..#", "##."),
    ".": ("...", "...", "...", "...", ".#."), "/": ("..#", "..#", ".#.", "#..", "#.."),
    ":": ("...", ".#.", "...", ".#.", "..."), "%": ("#.#", "..#", ".#.", "#..", "#.#"),
    "-": ("...", "...", "###", "...", "..."), "·": ("...", "...", ".#.", "...", "..."),
    " ": ("...", "...", "...", "...", "..."),
}
GLYPHS = {ch: [(r, c) for r in range(5) for c in range(3) if rows[r][c] == "#"]
          for ch, rows in FONT_ROWS.items()}


def draw_text(img, text, x, y, colour, shadow=True):
    """Blit text into a uint8 HxWx3 image, 4 px per character."""
    H, W = img.shape[:2]
    col = np.array(colour, np.uint8)
    for ch in text:
        for r, c in GLYPHS.get(ch, ()):
            yy, xx = y + r, x + c
            if shadow and 0 <= yy + 1 < H and 0 <= xx + 1 < W:
                img[yy + 1, xx + 1] = (18, 10, 8)
            if 0 <= yy < H and 0 <= xx < W:
                img[yy, xx] = col
        x += 4
    return x


# =============================================================================
# Music: score + music-box synthesis
# =============================================================================
def silent_night_score():
    """Silent Night (Gruber, 1818) in C, 3/4. Returns melody [(beat, midi, beats)]
    and chords [(beat, (bass, tone1, tone2))]. Middle line is one octave up for
    a music-box register."""
    G, A, E, D2, B, C2, F2, E2, F, D, Cl = 79, 81, 76, 86, 83, 84, 89, 88, 77, 74, 72
    bars = [
        [(G, 1.5), (A, .5), (G, 1)], [(E, 3)], [(G, 1.5), (A, .5), (G, 1)], [(E, 3)],
        [(D2, 2), (D2, 1)], [(B, 3)], [(C2, 2), (C2, 1)], [(G, 3)],
        [(A, 2), (A, 1)], [(C2, 1.5), (B, .5), (A, 1)], [(G, 1.5), (A, .5), (G, 1)], [(E, 3)],
        [(A, 2), (A, 1)], [(C2, 1.5), (B, .5), (A, 1)], [(G, 1.5), (A, .5), (G, 1)], [(E, 3)],
        [(D2, 2), (D2, 1)], [(F2, 1.5), (D2, .5), (B, 1)], [(C2, 3)], [(E2, 3)],
        [(C2, 1), (G, 1), (E, 1)], [(G, 1.5), (F, .5), (D, 1)], [(Cl, 3)], [(None, 3)],
    ]
    harmony = "CCCC GGCC FCCC FCCC GGCC CGCC".replace(" ", "")
    chord_notes = {"C": (48, 64, 67), "G": (43, 62, 65), "F": (41, 57, 65)}
    melody, chords, beat = [], [], 0.0
    for bar, hc in zip(bars, harmony):
        chords.append((beat, chord_notes[hc]))
        for midi, dur in bar:
            if midi is not None:
                melody.append((beat, midi, dur))
            beat += dur
    return melody, chords


class MusicBox:
    """Additive synthesis into one loop-length buffer. Notes that ring past the
    end wrap around to the start, and the reverb uses circular delays, so the
    loop is seamless."""

    def __init__(self, sr=SAMPLE_RATE):
        self.sr = sr
        self.n = int(round(LOOP_SECONDS * sr))
        self.spb = 60.0 / BPM

    @staticmethod
    def hz(m):
        return 440.0 * 2 ** ((m - 69) / 12.0)

    def _add(self, buf, start_s, sig):
        i0 = int(start_s * self.sr) % self.n
        idx = (i0 + np.arange(len(sig))) % self.n
        np.add.at(buf, idx, sig)

    def tine(self, f, amp, length=2.6):
        """Music-box tine: bright attack, a near-octave partial, a short
        inharmonic 'ping' (5.4x) and a slightly detuned copy for shimmer."""
        t = np.arange(int(length * self.sr)) / self.sr
        decay = 1.15 * (523.0 / f) ** 0.35
        env = (1 - np.exp(-t / 0.002)) * np.exp(-t / decay)
        w = 2 * np.pi * f * t
        s = (np.sin(w) + 0.25 * np.sin(w * 1.003)
             + 0.40 * np.sin(2 * w) * np.exp(-t / (decay * 0.5))
             + 0.10 * np.sin(3 * w) * np.exp(-t / (decay * 0.3)))
        if 5.4 * f < self.sr / 2:
            s += 0.22 * np.sin(5.4 * w) * np.exp(-t / 0.03)
        return amp * env * s

    def soft_piano(self, f, amp, length=3.0):
        t = np.arange(int(length * self.sr)) / self.sr
        env = (1 - np.exp(-t / 0.01)) * np.exp(-t / 1.4)
        w = 2 * np.pi * f * t
        return amp * env * (np.sin(w) + 0.3 * np.sin(2 * w) * np.exp(-t / 0.5) + 0.08 * np.sin(3 * w) * np.exp(-t / 0.3))

    def render(self):
        melody, chords = silent_night_score()
        dry = np.zeros(self.n)
        for beat, midi, _ in melody:
            self._add(dry, beat * self.spb, self.tine(self.hz(midi), 0.30))
        for beat, (bass, t1, t2) in chords:            # gentle oom-pah-pah arpeggio
            self._add(dry, beat * self.spb, self.soft_piano(self.hz(bass), 0.20))
            self._add(dry, (beat + 1) * self.spb, self.soft_piano(self.hz(t1), 0.07))
            self._add(dry, (beat + 2) * self.spb, self.soft_piano(self.hz(t2), 0.07))
        # quiet fire crackle: sparse decaying noise bursts
        rng = np.random.default_rng(11)
        crackle = np.zeros(self.n)
        for pos in rng.uniform(0, LOOP_SECONDS, int(LOOP_SECONDS * 4)):
            ln = int(self.sr * rng.uniform(0.003, 0.012))
            burst = rng.standard_normal(ln) * np.exp(-np.arange(ln) / (ln / 4)) * rng.uniform(0.01, 0.035)
            self._add(crackle, pos, burst)
        # circular multi-tap "room" reverb, different taps per ear for width
        def space(x, taps):
            wet = np.zeros_like(x)
            for d, g in taps:
                wet += g * np.roll(x, int(d * self.sr))
            k = 8
            return np.convolve(np.concatenate([wet[-k:], wet]), np.ones(k) / k, "same")[k:]
        L = dry + 0.5 * space(dry, [(0.043, .34), (0.097, .26), (0.151, .2), (0.233, .15), (0.347, .1), (0.52, .07)])
        R = dry + 0.5 * space(dry, [(0.051, .33), (0.083, .26), (0.167, .2), (0.251, .15), (0.371, .1), (0.55, .07)])
        L += crackle * 0.9
        R += np.roll(crackle, 37) * 1.1
        stereo = np.stack([L, R], 1)
        stereo *= 0.85 / (np.abs(stereo).max() + 1e-9)
        return stereo.astype(np.float32)


def note_events():
    """(onset seconds, bulb colour group) for every melody note — drives the
    bulbs flashing in time with the music, even when muted."""
    melody, _ = silent_night_score()
    spb = 60.0 / BPM
    return np.array([b * spb for b, _, _ in melody]), np.array([(m - 72) % 5 for _, m, _ in melody])


# =============================================================================
# The renderer
# =============================================================================
class CozyRoom:
    def __init__(self, log=print):
        W, H = LOW_W, LOW_H
        self.W, self.H = W, H
        self.cam = cam = Camera(CAM_EYE, CAM_TARGET, FOCAL, W, H)
        self.prims, self.lights, bulbs = build_scene()

        log("tracing G-buffer ...")
        D = cam.rays()
        t, N, idx = trace(self.prims, cam.eye, D)
        P = cam.eye + D * t[:, None]
        albedo, tag = paint_all(self.prims, P, N, idx)
        # 2x2 supersampled albedo (anti-aliased textures/edges); special
        # surfaces keep the centre-sample values so overlays line up exactly.
        D2 = cam.rays(ss=2)
        t2, N2, idx2 = trace(self.prims, cam.eye, D2)
        alb2, _ = paint_all(self.prims, cam.eye + D2 * t2[:, None], N2, idx2)
        alb2 = alb2.reshape(H, 2, W, 2, 3).mean(axis=(1, 3)).reshape(-1, 3)
        albedo = np.where((tag != 0)[:, None], albedo, alb2)

        # soft contact shadow under the (dynamic) cat
        d = ((P[:, 0] - CAT_BODY[0]) / 0.27) ** 2 + ((P[:, 2] - CAT_BODY[2]) / 0.34) ** 2
        under = (d < 1) & (np.abs(P[:, 1] - 0.68) < 0.03)
        albedo[under] *= (0.45 + 0.55 * d[under])[:, None]

        # cheap ambient occlusion: room surfaces darken near creases (distance
        # to the nearest *other* room plane); objects darken near the floor
        dist = np.stack([P[:, 1], ROOM_Y - P[:, 1], P[:, 0] + ROOM_X, ROOM_X - P[:, 0], ROOM_Z - P[:, 2]], 1)
        dist.sort(axis=1)
        d_ao = np.where(idx < 5, dist[:, 1], P[:, 1] + 0.15)
        ao = 0.55 + 0.45 * np.clip(d_ao / 0.7, 0, 1)
        self.ambient = (0.65 + 0.35 * N[:, 1]) * ao

        log("baking lights + shadows ...")
        casters = [p for p in self.prims if p.casts]
        self.G = light_terms(P, N, self.lights, casters)
        self.G[:, L_ROOM] *= ao
        self.albedo = albedo
        self.depth = t.reshape(H, W)

        # --- overlay lookup tables ------------------------------------------
        self.fire = FireSim()
        fb = FIREBOX
        self.fire_idx = np.nonzero(tag == TAG_FIRE)[0]
        Pf = P[self.fire_idx]
        self.fire_c = np.clip(((Pf[:, 2] - fb["z0"]) / (fb["z1"] - fb["z0"]) * self.fire.w).astype(int), 0, self.fire.w - 1)
        self.fire_r = np.clip(((1 - (Pf[:, 1] - fb["y0"]) / (fb["y1"] - fb["y0"])) * self.fire.h).astype(int), 0, self.fire.h - 1)

        self.ember_idx = np.nonzero(tag == TAG_EMBER)[0]
        self.ember_phase = hash2(self.ember_idx * 1.0, 4.0) * 6.28

        self.win_idx = np.nonzero(tag == TAG_GLASS)[0]
        Pw = P[self.win_idx]
        w = WINDOW
        self.sky = sky_colour((Pw[:, 0] - w["x0"]) / (w["x1"] - w["x0"]), (Pw[:, 1] - w["y0"]) / (w["y1"] - w["y0"]))
        self.win_mask = (tag == TAG_GLASS).reshape(H, W)
        self.snow = WindowSnow()

        # bulbs: project once, depth-test against the G-buffer
        bp = np.array([b[0] for b in bulbs])
        self.bulb_group = np.array([b[1] for b in bulbs])
        sx, sy, dd = cam.project(bp)
        ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
        inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        vis = inb.copy()
        vis[inb] = dd[inb] <= self.depth[iy[inb], ix[inb]] + 0.08
        self.bulb_ix, self.bulb_iy, self.bulb_vis = ix, iy, vis
        self.n_bulbs = len(bp)
        rng = np.random.default_rng(5)
        self.bulb_speed = rng.uniform(1.5, 4.0, self.n_bulbs)
        self.bulb_phase = rng.uniform(0, 6.28, self.n_bulbs)

        sx, sy, _ = cam.project(np.array(STAR_POS))
        self.star_xy = (int(sx), int(sy))
        self.candle_xy = [tuple(int(v) for v in cam.project(np.array([-2.18, 1.60, z]))[:2]) for z in (2.05, 3.35)]

        self.cat = SleepingCat(cam, self.depth)
        self.onsets, self.groups = note_events()

        # post-processing constants
        yy, xx = np.mgrid[0:H, 0:W]
        dx, dy = (xx / W - 0.5) * 1.5, (yy / H - 0.5) * 1.2
        self.vignette = np.clip(1.0 - 0.55 * (dx * dx + dy * dy), 0.55, 1.0)[..., None]
        bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0
        self.bayer = np.tile(bayer, (H // 4 + 1, W // 4 + 1))[:H, :W, None]
        self.stats = {}

    # ------------------------------------------------------------------------
    def music_pulse(self, t):
        """Envelope of the most recent melody note and its colour group."""
        i = np.searchsorted(self.onsets, t, side="right") - 1
        dt = t - self.onsets[i] if i >= 0 else t + LOOP_SECONDS - self.onsets[-1]
        return math.exp(-dt / 0.35), int(self.groups[i])

    def render(self, t, dt):
        """Render one frame. Returns (uint8 HxWx3 image, float HxWx3 emissive)."""
        W, H = self.W, self.H
        st = timeline(t)
        pulse, pgroup = self.music_pulse(t)

        # --- simulate -----------------------------------------------------------
        for _ in range(2):
            self.fire.step(st["fire"])
        fire_I = self.fire.intensity
        self.snow.update(dt, st["snow"])

        lit_n = int(round(st["bulbs"] * self.n_bulbs))
        lit = np.arange(self.n_bulbs) < lit_n           # garland first, then tree bottom -> top
        tw = 0.62 + 0.38 * np.sin(t * self.bulb_speed + self.bulb_phase)
        tw = tw + (self.bulb_group == pgroup) * 0.9 * pulse
        bright = lit * tw

        def group_level(groups):
            m = np.isin(self.bulb_group, groups)
            return float(bright[m].sum() / max(m.sum(), 1))

        flick = 0.85 + 0.15 * math.sin(t * 13.0) * math.sin(t * 7.3)
        star = st["star"] * (0.75 + 0.25 * math.sin(t * 2.2) + 0.35 * pulse)

        # --- per-light intensity * colour, then one matrix product -------------
        I = np.zeros(len(self.lights))
        I[L_ROOM] = 1.35 * st["room"]
        I[L_FIRE] = 1.9 * fire_I
        I[L_TREE_WARM] = 0.85 * group_level([0, 1])
        I[L_TREE_RED] = 0.75 * group_level([2])
        I[L_TREE_BLUE] = 0.75 * group_level([3, 4])
        I[L_STAR] = 0.6 * star
        I[L_MOON] = 0.35
        I[L_CANDLE] = 0.35 * flick
        coeff = I[:, None] * np.array([L.colour for L in self.lights])
        amb_rgb = st["room"] * 0.30 * C(1.0, 0.92, 0.80) + C(0.09, 0.09, 0.14)

        light = self.ambient[:, None] * amb_rgb + self.G @ coeff
        col = self.albedo * light

        # --- breathing cat patch ---------------------------------------------------
        cidx, cP, cN, crgb = self.cat.trace(t)
        if len(cidx):
            amb_c = (0.65 + 0.35 * cN[:, 1])[:, None] * amb_rgb
            col[cidx] = crgb * (amb_c + light_terms(cP, cN, self.lights) @ coeff)

        # --- emissive layer ------------------------------------------------------
        E = np.zeros_like(col)
        E[self.fire_idx] = self.fire.palette[self.fire.heat[self.fire_r, self.fire_c]] * 1.3
        glow = 0.5 + 0.5 * np.sin(t * 2.5 + self.ember_phase)
        E[self.ember_idx] = C(0.9, 0.25, 0.04) * (glow * st["fire"])[:, None]
        E[self.win_idx] = self.sky
        img = (col + E).reshape(H, W, 3)
        E2 = E.reshape(H, W, 3)

        def emit(x, y, c):
            if 0 <= x < W and 0 <= y < H:
                img[y, x] = np.maximum(img[y, x], c)
                E2[y, x] += c

        # snow through the glass
        pts, near = self.snow.world_points(t)
        if len(pts):
            sx, sy, _ = self.cam.project(pts)
            ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
            ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
            ix, iy, near = ix[ok], iy[ok], near[ok]
            ok = self.win_mask[iy, ix]
            for x, y, nr in zip(ix[ok], iy[ok], near[ok]):
                c = C(0.95, 0.97, 1.0) if nr else C(0.62, 0.66, 0.78)
                emit(x, y, c)
                if nr and self.win_mask[y, x + 1]:
                    emit(x + 1, y, c * 0.6)

        # fairy bulbs (1 px each, the bloom pass gives them their halo)
        for k in np.nonzero(lit & self.bulb_vis)[0]:
            emit(self.bulb_ix[k], self.bulb_iy[k], BULB_COLOURS[self.bulb_group[k]] * (0.6 + 0.7 * bright[k]))

        # star topper sprite
        if star > 0.02:
            sx, sy = self.star_xy
            gold = C(1.0, 0.85, 0.40) * star
            for dx, dy, a in ((0, 0, 1.4), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (2, 0, .5),
                              (-2, 0, .5), (0, -2, .5), (0, 2, .4), (1, 1, .35), (-1, 1, .35), (1, -1, .35), (-1, -1, .35)):
                emit(sx + dx, sy + dy, gold * a)

        # candle flames
        for k, (x, y) in enumerate(self.candle_xy):
            f = 0.8 + 0.2 * math.sin(t * 11 + k * 2) * math.sin(t * 5.7 + k)
            emit(x, y, C(1.0, 0.75, 0.35) * f)
            emit(x, y - 1, C(1.0, 0.55, 0.2) * f * 0.5)

        # --- post: vignette, soft shoulder tone curve, ordered dither ----------
        img = np.maximum(img, 0) * self.vignette
        img = np.where(img < 0.8, img, 0.8 + 0.2 * (1 - np.exp(-(img - 0.8) / 0.2)))
        img = np.floor(img * PALETTE_LEVELS + self.bayer) / PALETTE_LEVELS
        out = (np.clip(img, 0, 1) * 255).astype(np.uint8)

        self.stats = dict(lit=lit_n, total=self.n_bulbs, fire=fire_I, snow=int(round(self.snow.count)),
                          room=st["room"], t=t)
        self._hud(out, t)
        return out, E2

    # ------------------------------------------------------------------------
    def _hud(self, out, t):
        s = self.stats
        out[:16] = (out[:16] * 0.35).astype(np.uint8)
        out[15, : int(self.W * t / LOOP_SECONDS)] = (120, 80, 40)  # loop progress line
        label, value, dot = (230, 218, 192), (255, 196, 110), (130, 112, 96)
        parts = [("BULBS ", f"{s['lit']}/{s['total']}"), ("FIRE ", f"{s['fire']:.2f}"), ("SNOW ", f"{s['snow']}")]
        text_len = sum(len(a) + len(b) for a, b in parts) + 3 * (len(parts) - 1)
        x = (self.W - text_len * 4) // 2
        for i, (a, b) in enumerate(parts):
            if i:
                x = draw_text(out, " · ", x, 2, dot)
            x = draw_text(out, a, x, 2, label)
            x = draw_text(out, b, x, 2, value)
        mm, ss = divmod(int(t), 60)
        line2 = f"ROOM {s['room']:.2f} · SILENT NIGHT · {mm}:{ss:02d}"
        draw_text(out, line2, (self.W - len(line2) * 4) // 2, 9, dot)
        # drifting "Z"s above the sleeping cat
        hx, hy = self.cat.head_screen
        for k in range(3):
            ph = (t / 1.6 + k / 3) % 1.0
            a = math.sin(math.pi * ph) * (0.35 + 0.65 * (1 - s["room"]))
            if a < 0.08:
                continue
            x0, y0 = int(hx + 2 + ph * 6), int(hy - 6 - ph * 14)
            for r, c in GLYPHS["Z"]:
                yy, xx = y0 + r, x0 + c
                if 16 <= yy < self.H and 0 <= xx < self.W:
                    out[yy, xx] = (out[yy, xx] * (1 - a) + np.array([225, 230, 255]) * a).astype(np.uint8)


# =============================================================================
# Audio playback (pygame.mixer, falling back to sounddevice, then silence)
# =============================================================================
class AudioPlayer:
    def __init__(self, enabled=True, log=print):
        self.backend, self.muted, self.log = None, False, log
        self.start_time = None
        if not enabled:
            return
        try:
            if pygame is None:
                raise RuntimeError("pygame not available")
            if pygame.mixer.get_init() is None:
                pygame.mixer.init(SAMPLE_RATE, -16, 2, 1024)
            freq, fmt, ch = pygame.mixer.get_init()
            stereo = MusicBox(freq).render()
            data = stereo if ch == 2 else np.repeat(stereo.mean(1, keepdims=True), ch, 1)
            if ch == 1:
                data = data[:, 0]
            if fmt == -16:
                arr = (data * 32767).astype(np.int16)
            elif fmt == 16:
                arr = ((data * 32767) + 32768).astype(np.uint16)
            elif fmt == 8:
                arr = ((data * 127) + 128).astype(np.uint8)
            elif fmt == -8:
                arr = (data * 127).astype(np.int8)
            elif abs(fmt) == 32:
                arr = (data * 2147483647).astype(np.int32)
            else:  # SDL float formats report large flag values
                arr = data.astype(np.float32)
            self.sound = pygame.sndarray.make_sound(np.ascontiguousarray(arr))
            self.backend = "pygame"
            return
        except Exception as e:  # noqa: BLE001
            self.log(f"[audio] pygame.mixer unavailable ({e}); trying sounddevice ...")
        try:
            import sounddevice as sd
            self.sd = sd
            self.sr = SAMPLE_RATE
            self.data = MusicBox(self.sr).render()
            self.backend = "sounddevice"
        except Exception as e:  # noqa: BLE001
            self.log(f"[audio] no audio output available ({e}); running silently.")

    def start(self):
        if self.backend == "pygame":
            self.channel = self.sound.play(loops=-1)
        elif self.backend == "sounddevice":
            self.sd.play(self.data, self.sr, loop=True)
        self.start_time = time.perf_counter()
        return self.start_time

    def toggle_mute(self):
        self.muted = not self.muted
        if self.backend == "pygame" and self.channel is not None:
            self.channel.set_volume(0.0 if self.muted else 1.0)
        elif self.backend == "sounddevice":
            if self.muted:
                self.sd.stop()
            else:  # restart at the current loop position to stay in sync
                off = int(((time.perf_counter() - self.start_time) % LOOP_SECONDS) * self.sr)
                self.sd.play(np.roll(self.data, -off, axis=0), self.sr, loop=True)

    def stop(self):
        try:
            if self.backend == "pygame":
                pygame.mixer.stop()
            elif self.backend == "sounddevice":
                self.sd.stop()
        except Exception:  # noqa: BLE001
            pass


# =============================================================================
# Window / main loop
# =============================================================================
class App:
    def __init__(self, scale=DEFAULT_SCALE, mute=False):
        if pygame is None:
            sys.exit("pygame is required:  pip install pygame numpy")
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        self.size = (LOW_W * scale, LOW_H * scale)
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption("Cozy Pixel Room · Silent Night")
        self.font = pygame.font.SysFont("monospace", 16)
        self._loading("warming up the fireplace ...")
        self.room = CozyRoom(log=self._loading)
        self._loading("tuning the music box ...")
        self.audio = AudioPlayer(enabled=not mute, log=print)
        self.low = pygame.Surface((LOW_W, LOW_H))
        self.glow = pygame.Surface((LOW_W, LOW_H))

    def _loading(self, msg):
        self.screen.fill((14, 10, 8))
        txt = self.font.render(msg, True, (240, 200, 140))
        self.screen.blit(txt, txt.get_rect(center=(self.size[0] // 2, self.size[1] // 2)))
        pygame.display.flip()
        pygame.event.pump()

    def _bloom(self, E):
        """Glow = emissive buffer blurred by shrinking then enlarging (bilinear),
        added on top at two radii."""
        src = (np.clip(E * 0.85, 0, 1) * 255).astype(np.uint8)
        pygame.surfarray.blit_array(self.glow, src.transpose(1, 0, 2))
        for div, strength in ((3, 170), (9, 150)):
            small = pygame.transform.smoothscale(self.glow, (max(LOW_W // div, 1), max(LOW_H // div, 1)))
            big = pygame.transform.smoothscale(small, self.size)
            big.fill((strength,) * 3, special_flags=pygame.BLEND_MULT)
            self.screen.blit(big, (0, 0), special_flags=pygame.BLEND_ADD)

    def run(self):
        clock = pygame.time.Clock()
        start = self.audio.start()
        dt = 1.0 / FPS
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    running = False
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_m:
                    self.audio.toggle_mute()
            t = (time.perf_counter() - start) % LOOP_SECONDS   # audio clock drives the timeline
            frame, E = self.room.render(t, dt)
            pygame.surfarray.blit_array(self.low, frame.transpose(1, 0, 2))
            pygame.transform.scale(self.low, self.size, self.screen)     # crisp nearest-neighbour
            self._bloom(E)
            pygame.display.flip()
            dt = clock.tick(FPS) / 1000.0
        self.audio.stop()
        pygame.quit()


def main():
    ap = argparse.ArgumentParser(description="Cozy pixel-art 3D Christmas room with music-box carol.")
    ap.add_argument("--mute", action="store_true", help="run without audio")
    ap.add_argument("--scale", type=int, default=DEFAULT_SCALE, help="window scale factor (default 3 -> 540x720)")
    args = ap.parse_args()
    App(scale=max(1, args.scale), mute=args.mute).run()


if __name__ == "__main__":
    main()