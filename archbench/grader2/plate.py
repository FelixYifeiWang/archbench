"""Plate finite elements for floors and roofs (grader v3, structure).

A slab or roof is analysed as a Reissner-Mindlin plate on a regular grid of square MITC4 elements (Bathe and
Dvorkin 1985: bilinear deflection and rotations, transverse shear strains sampled at the edge midpoints, so thin
plates do not lock). Supports are vertical restraints (w = 0) at every node over a support found by the load
path; rotations stay free, so a slab is continuous over interior supports and simply supported at its edges.
A tiny spring on every degree of freedom keeps a mechanism (an unsupported corner, a floating island) solvable:
it then shows as a huge deflection, which fails the checks as it should.

    res = solve(inside, support, t, E, loads, cell_m, fe_m=0.2)
    res.w[case]            nodal deflection (m), one array per load case (down positive)
    res.M[case]            (Mx, My, Mxy) at element centres (kNm/m)
    res.Q[case]            (Qx, Qy) at element centres (kN/m)
    res.R[case]            vertical reaction at each restrained node (kN)
    res.cell_elem          for each raster cell inside the plate: its element index

Units: lengths m, E kPa, loads kN per raster cell (summed into the elements), moments kNm/m, shears kN/m.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NU = 0.2
KAPPA = 5.0 / 6.0
GAUSS = (-1 / math.sqrt(3), 1 / math.sqrt(3))
XI = np.array([-1.0, 1.0, 1.0, -1.0])     # node order: (i, j), (i+1, j), (i+1, j+1), (i, j+1); x = i, y = j
ETA = np.array([-1.0, -1.0, 1.0, 1.0])


def _bending_B(xi: float, eta: float, a: float) -> np.ndarray:
    """Curvatures (kx, ky, kxy) from the 12 element dofs (w, bx, by per node)."""
    dNx = 0.25 * XI * (1 + eta * ETA) * 2 / a
    dNy = 0.25 * ETA * (1 + xi * XI) * 2 / a
    B = np.zeros((3, 12))
    B[0, 1::3] = dNx
    B[1, 2::3] = dNy
    B[2, 1::3] = dNy
    B[2, 2::3] = dNx
    return B


def _shear_B(xi: float, eta: float, a: float) -> np.ndarray:
    """MITC4 transverse shear strains (gx, gy) = (dw/dx - bx, dw/dy - by), assumed fields on a square."""
    def g(nA, nB, comp):
        r = np.zeros(12)
        r[3 * nB] += 1 / a
        r[3 * nA] -= 1 / a
        r[3 * nA + comp] -= 0.5
        r[3 * nB + comp] -= 0.5
        return r
    gA, gC = g(0, 1, 1), g(3, 2, 1)     # gx on the edges y = -1 and y = +1
    gD, gB = g(0, 3, 2), g(1, 2, 2)     # gy on the edges x = -1 and x = +1
    B = np.zeros((2, 12))
    B[0] = 0.5 * (1 - eta) * gA + 0.5 * (1 + eta) * gC
    B[1] = 0.5 * (1 + xi) * gB + 0.5 * (1 - xi) * gD
    return B


def _unit_matrices(a: float):
    Db = np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    Kb = np.zeros((12, 12))
    Ks = np.zeros((12, 12))
    J = (a / 2) ** 2
    for xi in GAUSS:
        for eta in GAUSS:
            Bb = _bending_B(xi, eta, a)
            Bs = _shear_B(xi, eta, a)
            Kb += Bb.T @ Db @ Bb * J
            Ks += Bs.T @ Bs * J
    return Kb, Ks, Db


def _runs(g: np.ndarray):
    """For each True cell: length of its run along axis 1 and its position in the run."""
    H, W = g.shape
    L = np.zeros((H, W), int)
    P_ = np.zeros((H, W), int)
    pad = np.zeros((H, 1), bool)
    gg = np.hstack([pad, g, pad]).astype(np.int8)
    d = np.diff(gg, axis=1)
    for r in range(H):
        st_ = np.nonzero(d[r] == 1)[0]
        en_ = np.nonzero(d[r] == -1)[0]
        for a_, b_ in zip(st_, en_):
            L[r, a_:b_] = b_ - a_
            P_[r, a_:b_] = np.arange(b_ - a_)
    return L, P_


def _centre_lines(R: np.ndarray, thick: int) -> np.ndarray:
    """Thin a restraint mask: across a narrow support keep only its middle node (a pin line, a point for a column);
    where the support is at least `thick` nodes wide both ways, keep it all."""
    rx, px = _runs(R)
    ryT, pyT = _runs(R.T)
    ry, py = ryT.T, pyT.T
    cx = px == (rx - 1) // 2
    cy = py == (ry - 1) // 2
    wide = (rx >= thick) & (ry >= thick)
    keep = np.where(rx < ry, cx, np.where(ry < rx, cy, cx & cy))
    return R & (wide | keep)


@dataclass
class PlateResult:
    nodes_ij: np.ndarray            # (n, 2) coarse node (j, i)
    elems: np.ndarray               # (m, 4) node indices
    elem_ij: np.ndarray             # (m, 2) coarse element (j, i)
    restrained: np.ndarray          # node indices with w = 0
    cell_elem: np.ndarray           # per raster cell inside: element index
    D: np.ndarray                   # flexural rigidity per element (kNm)
    S: np.ndarray                   # shear rigidity per element (kN/m)
    t: np.ndarray                   # thickness per element (m)
    fe_m: float
    w: dict = field(default_factory=dict)
    restrained_id: np.ndarray = None
    free_edge_node: np.ndarray = None
    M: dict = field(default_factory=dict)
    Q: dict = field(default_factory=dict)
    R: dict = field(default_factory=dict)

    def w_centre(self, case):
        return self.w[case][self.elems].mean(1)

    def support_distance(self) -> np.ndarray:
        """Distance (m) from each element centre to the nearest restrained node."""
        from scipy.spatial import cKDTree
        if len(self.restrained) == 0:
            return np.full(len(self.elems), np.inf)
        p = self.nodes_ij[self.restrained][:, ::-1] * self.fe_m
        c = (self.elem_ij[:, ::-1] + 0.5) * self.fe_m
        d, _ = cKDTree(p).query(c)
        return d


def solve(inside: np.ndarray, support: np.ndarray, t: np.ndarray, E: float, loads: dict, cell_m: float,
          fe_m: float = 0.2, support_id: np.ndarray | None = None) -> PlateResult | None:
    """inside, support: bool rasters (H, W); t: thickness raster (m); loads: case -> raster of kN per cell.
    support_id (optional int raster): what each support cell rests on; gives res.restrained_id."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    c = max(1, int(round(fe_m / cell_m)))
    a = c * cell_m
    H, W = inside.shape
    Hc, Wc = -(-H // c), -(-W // c)
    pad = ((0, Hc * c - H), (0, Wc * c - W))
    ins = np.pad(inside, pad)
    blk = ins.reshape(Hc, c, Wc, c)
    active = blk.any(axis=(1, 3))
    if not active.any():
        return None
    ej, ei = np.nonzero(active)
    m = len(ej)
    tb = np.pad(np.where(inside, t, 0.0), pad).reshape(Hc, c, Wc, c).sum(axis=(1, 3))
    nb = blk.sum(axis=(1, 3))
    te = np.maximum(tb[ej, ei] / np.maximum(nb[ej, ei], 1), 0.02)
    # nodes
    gid = lambda j, i: j * (Wc + 1) + i
    raw = np.stack([gid(ej, ei), gid(ej, ei + 1), gid(ej + 1, ei + 1), gid(ej + 1, ei)], 1)
    used, inv = np.unique(raw, return_inverse=True)
    elems = inv.reshape(m, 4)
    n = len(used)
    nj, ni = used // (Wc + 1), used % (Wc + 1)
    # restraints: a support cell within half an element of the node
    sp = np.pad(support, pad)
    h = max(1, c // 2)
    restrained = np.zeros(n, bool)
    rid = np.full(n, -1, np.int64)
    sj, si = np.nonzero(sp)
    if len(sj):
        J = np.rint(sj / c).astype(int)
        I = np.rint(si / c).astype(int)
        near = (np.abs(sj - J * c) <= h) & (np.abs(si - I * c) <= h)
        key = gid(J[near], I[near])
        pos = np.searchsorted(used, key)
        ok = (pos < n) & (used[np.minimum(pos, n - 1)] == key)
        restrained[pos[ok]] = True
        if support_id is not None:
            sid = np.pad(support_id, pad, constant_values=-1)[sj[near][ok], si[near][ok]]
            rid[pos[ok]] = sid
    # A plate resting on a wall or column may rotate over it: restrain one line of nodes along a narrow support (its
    # skeleton), not its whole width, which would clamp the plate. Inside a wide bearing area (a slab on the ground,
    # a deep wall head) every node stays restrained.
    if restrained.any():
        Rg = np.zeros((Hc + 1, Wc + 1), bool)
        Rg[nj[restrained], ni[restrained]] = True
        keep = _centre_lines(Rg, thick=max(3, int(round(1.0 / a))))
        restrained &= keep[nj, ni]
        rid = np.where(restrained, rid, -1)
    # stiffness
    Kb, Ks, Db = _unit_matrices(a)
    G = E / (2 * (1 + NU))
    D = E * te ** 3 / (12 * (1 - NU ** 2))
    S = KAPPA * G * te
    dof = (3 * elems[:, :, None] + np.arange(3)[None, None, :]).reshape(m, 12)
    vals = D[:, None, None] * Kb[None] + S[:, None, None] * Ks[None]
    rows = np.repeat(dof, 12, axis=1).ravel()
    cols = np.tile(dof, (1, 12)).ravel()
    N = 3 * n
    K = sparse.csr_matrix((vals.ravel(), (rows, cols)), shape=(N, N))
    diag = K.diagonal()
    reg = 1e-9 * float(np.max(diag)) if len(diag) else 1.0
    fixed = np.zeros(N, bool)
    fixed[3 * np.nonzero(restrained)[0]] = True
    free = ~fixed
    Kff = (K[free][:, free] + sparse.identity(int(free.sum())) * reg).tocsc()
    lu = splu(Kff)
    # cell -> element
    cj, ci = np.nonzero(inside)
    emap = -np.ones((Hc, Wc), np.int64)
    emap[ej, ei] = np.arange(m)
    cell_elem = emap[cj // c, ci // c]
    res = PlateResult(np.column_stack([nj, ni]), elems, np.column_stack([ej, ei]), np.nonzero(restrained)[0],
                      cell_elem, D, S, te, a)
    res.restrained_id = rid[res.restrained]
    cnt = np.bincount(elems.ravel(), minlength=n)
    res.free_edge_node = (cnt < 4) & ~restrained
    Bc = _bending_B(0.0, 0.0, a)
    Bsc = _shear_B(0.0, 0.0, a)
    for case, lr in loads.items():
        pe = np.bincount(cell_elem, weights=lr[cj, ci], minlength=m)      # kN per element
        f = np.zeros(N)
        np.add.at(f, 3 * elems.ravel(), np.repeat(pe / 4.0, 4))
        u = np.zeros(N)
        u[free] = lu.solve(f[free])
        r = K @ u - f
        ue = u[dof]                                                       # (m, 12)
        kap = ue @ Bc.T                                                   # (m, 3)
        res.M[case] = (D[:, None] * (kap @ Db.T))
        res.Q[case] = S[:, None] * (ue @ Bsc.T)
        res.w[case] = u[0::3]
        res.R[case] = r[0::3][res.restrained]
    return res
