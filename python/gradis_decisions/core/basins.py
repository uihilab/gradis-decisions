"""Basin decomposition: depression hierarchy, stage-volume curves, fill-spill
routing, and the terrain decoder.

This module is the deterministic physics behind candidate generation. It
follows the depression-hierarchy / fill-spill-merge idea (Lhomme et al., 2008,
RFSM; Barnes et al., 2020-2021) and is written for clarity first; a compiled
priority-flood can replace ``_priority_flood`` later without changing the API.

Terminology
-----------
leaf
    A depression catchment draining to one regional minimum. Leaves carry
    labels ``1..L``; the same integers are their node ids.
OCEAN (0)
    Cells that drain freely off the domain edge or into nodata.
flood level ``f``
    For each cell, the lowest water-surface elevation at which the lake grown
    from the cell's own minimum reaches it (the minimax path height). ``f >= z``.
pass
    The lowest gate between two adjacent catchments:
    ``min over adjacent cell pairs of max(z_c, z_d)``.
spill
    A node's lowest pass. Above it, water leaves the node toward its
    ``receiver`` (its sibling in the hierarchy, or OCEAN).

Connectivity defaults to 4 (edge neighbours). That matches a finite-volume
shallow-water solver, where water crosses cell edges, not corners.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

OCEAN = 0
_EPS_VOL = 1e-9


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class Node:
    """A depression (leaf) or a merged depression (meta) in the hierarchy."""

    id: int
    leaf_labels: np.ndarray            # leaf labels covered by this node
    children: tuple[int, int] | None   # None for leaves
    min_elev: float
    parent: int | None = None
    spill: float = np.inf              # elevation of the lowest pass
    receiver: int | None = None        # sibling node id, or OCEAN
    receiver_leaf: int | None = None   # leaf where overflow enters, or OCEAN
    merge_level: float | None = None   # meta nodes: elevation where children join

    @property
    def is_leaf(self) -> bool:
        return self.children is None


class StageVolume:
    """Exact stage-volume relation for a set of cells.

    ``V(eta) = A * sum_{f_i < eta} (eta - z_i)``. A cell joins the lake when the
    level reaches its flood level ``f_i``. A cell with ``f_i > z_i`` (a pruned
    micro-pit) joins with depth ``f_i - z_i`` at once, so V has small upward
    jumps. In the inverse, the level holds at ``f_i`` while the pit fills.
    """

    def __init__(self, z: np.ndarray, f: np.ndarray, cell_area: float):
        order = np.argsort(f, kind="stable")
        self.f = f[order].astype(np.float64)
        self.z = z[order].astype(np.float64)
        self.area = float(cell_area)
        self.cumz = np.concatenate([[0.0], np.cumsum(self.z)])
        k = np.arange(self.f.size, dtype=np.float64)
        # Volume just before cell k joins (k cells flooded, level = f[k]).
        self.v_before = self.area * (k * self.f - self.cumz[:-1])
        # Volume just after cell k joins at the same level.
        self.v_after = self.v_before + self.area * (self.f - self.z)

    @property
    def n_cells(self) -> int:
        return self.f.size

    def volume(self, eta: float | np.ndarray) -> np.ndarray | float:
        eta = np.asarray(eta, dtype=np.float64)
        k = np.searchsorted(self.f, eta, side="left")      # count of f < eta
        v = self.area * (k * eta - self.cumz[k])
        return v if v.ndim else float(v)

    def level(self, vol: float | np.ndarray) -> np.ndarray | float:
        vol = np.asarray(vol, dtype=np.float64)
        if np.any(vol < -_EPS_VOL):
            raise ValueError("negative volume")
        vol = np.maximum(vol, 0.0)
        k = np.searchsorted(self.v_before, vol, side="right") - 1
        k = np.clip(k, 0, self.n_cells - 1)
        in_jump = vol <= self.v_after[k]
        eta_jump = self.f[k]
        eta_lin = (vol / self.area + self.cumz[k + 1]) / (k + 1)
        out = np.where(in_jump, eta_jump, eta_lin)
        return out if out.ndim else float(out)


@dataclass
class BasinHierarchy:
    z: np.ndarray                 # DEM (float64), NaN outside the domain
    valid: np.ndarray             # bool mask of in-domain cells
    labels: np.ndarray            # int32 leaf label per cell; OCEAN = 0; -1 invalid
    flood_level: np.ndarray       # f per cell; NaN for invalid
    cell_area: float
    nodes: dict[int, Node]        # node id -> Node (leaves 1..L, metas L+1..)
    n_leaves: int
    _sv_cache: dict[int, StageVolume] = field(default_factory=dict, repr=False)
    _leaf_cells: dict[int, np.ndarray] | None = field(default=None, repr=False)

    # ---- geometry ------------------------------------------------------
    def leaf_cells(self, leaf: int) -> np.ndarray:
        if self._leaf_cells is None:
            flat = self.labels.ravel()
            order = np.argsort(flat, kind="stable")
            sorted_labels = flat[order]
            bounds = np.searchsorted(sorted_labels, np.arange(self.n_leaves + 2))
            self._leaf_cells = {
                lab: order[bounds[lab]:bounds[lab + 1]]
                for lab in range(1, self.n_leaves + 1)
            }
        return self._leaf_cells[leaf]

    def node_cells(self, node_id: int) -> np.ndarray:
        node = self.nodes[node_id]
        return np.concatenate([self.leaf_cells(int(l)) for l in node.leaf_labels])

    def stage_volume(self, node_id: int) -> StageVolume:
        sv = self._sv_cache.get(node_id)
        if sv is None:
            cells = self.node_cells(node_id)
            sv = StageVolume(self.z.ravel()[cells], self.flood_level.ravel()[cells],
                             self.cell_area)
            self._sv_cache[node_id] = sv
        return sv

    def capacity(self, node_id: int) -> float:
        """Volume a node holds at its spill elevation."""
        return float(self.stage_volume(node_id).volume(self.nodes[node_id].spill))

    def roots(self) -> list[int]:
        return [n.id for n in self.nodes.values() if n.parent is None]


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------

def _footprint(connectivity: int) -> np.ndarray:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    return ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)


def _ocean_seed_mask(valid: np.ndarray, connectivity: int) -> np.ndarray:
    """Valid cells on the domain edge or touching an invalid cell."""
    padded = np.pad(~valid, 1, constant_values=True)
    touches_outside = ndimage.binary_dilation(padded, structure=_footprint(connectivity))[1:-1, 1:-1]
    return valid & touches_outside


def _regional_minima(z: np.ndarray, valid: np.ndarray, connectivity: int):
    """Label plateaus of cells with no lower neighbour (regional minima)."""
    fp = _footprint(connectivity)
    zz = np.where(valid, z, np.inf)
    lowest = ndimage.minimum_filter(zz, footprint=fp, mode="nearest")
    cand = valid & (zz <= lowest)
    plateaus, n = ndimage.label(cand, structure=fp)
    return plateaus, n


def _priority_flood(z: np.ndarray, valid: np.ndarray, seed_labels: np.ndarray,
                    connectivity: int):
    """Grow every seed outward in order of rising water level.

    Returns ``(labels, flood_level)``. Each cell takes the label of the seed
    whose lake reaches it first (lowest minimax path).
    """
    nrows, ncols = z.shape
    zl = z.ravel().tolist()
    vl = valid.ravel().tolist()
    lab = seed_labels.ravel().astype(np.int64).tolist()
    fl = [float("nan")] * (nrows * ncols)

    if connectivity == 4:
        offs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        offs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    heap: list[tuple[float, int, int]] = []
    seq = 0
    for i in np.flatnonzero(seed_labels.ravel() >= 0).tolist():
        fl[i] = zl[i]
        heap.append((zl[i], seq, i))
        seq += 1
    heapq.heapify(heap)

    pop, push = heapq.heappop, heapq.heappush
    while heap:
        lev, _, i = pop(heap)
        r, c = divmod(i, ncols)
        li = lab[i]
        for dr, dc in offs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < nrows and 0 <= nc < ncols:
                j = nr * ncols + nc
                if lab[j] == -1 and vl[j]:
                    zj = zl[j]
                    nl = zj if zj > lev else lev
                    lab[j] = li
                    fl[j] = nl
                    seq += 1
                    push(heap, (nl, seq, j))

    labels = np.asarray(lab, dtype=np.int32).reshape(z.shape)
    flood = np.asarray(fl, dtype=np.float64).reshape(z.shape)
    return labels, flood


def _passes(z: np.ndarray, labels: np.ndarray, connectivity: int):
    """Lowest pass between every pair of adjacent labels.

    Returns arrays ``(lo, hi, elev)`` with ``lo < hi`` label pairs.
    """
    shifts = [((slice(None), slice(None, -1)), (slice(None), slice(1, None))),   # right
              ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))]   # down
    if connectivity == 8:
        shifts += [((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
                   ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)))]
    los, his, elevs = [], [], []
    for s1, s2 in shifts:
        a, b = labels[s1], labels[s2]
        m = (a != b) & (a >= 0) & (b >= 0)
        if not m.any():
            continue
        za, zb = z[s1][m], z[s2][m]
        aa, bb = a[m], b[m]
        los.append(np.minimum(aa, bb))
        his.append(np.maximum(aa, bb))
        elevs.append(np.maximum(za, zb))
    if not los:
        return (np.empty(0, np.int64),) * 2 + (np.empty(0),)
    lo = np.concatenate(los).astype(np.int64)
    hi = np.concatenate(his).astype(np.int64)
    el = np.concatenate(elevs)
    key = lo * (int(labels.max()) + 1) + hi
    order = np.lexsort((el, key))
    key, lo, hi, el = key[order], lo[order], hi[order], el[order]
    first = np.concatenate([[True], key[1:] != key[:-1]])
    lo, hi, el = lo[first], hi[first], el[first]
    by_elev = np.argsort(el, kind="stable")     # union-find needs ascending passes
    return lo[by_elev], hi[by_elev], el[by_elev]


def _build_tree(z, labels, n_leaves, connectivity):
    """Union-find over passes sorted by elevation (depression hierarchy)."""
    nodes: dict[int, Node] = {}
    if n_leaves == 0:
        return nodes
    flat_l, flat_z = labels.ravel(), z.ravel()
    mins = ndimage.minimum(flat_z, flat_l, index=np.arange(1, n_leaves + 1))
    for lab in range(1, n_leaves + 1):
        nodes[lab] = Node(id=lab, leaf_labels=np.array([lab]), children=None,
                          min_elev=float(np.atleast_1d(mins)[lab - 1]))

    parent = list(range(n_leaves + 1))      # union-find over labels; 0 = OCEAN

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    group_node = {lab: lab for lab in range(1, n_leaves + 1)}   # group root -> node id
    next_id = n_leaves + 1

    lo, hi, el = _passes(z, labels, connectivity)
    for a, b, s in zip(lo.tolist(), hi.tolist(), el.tolist()):
        ga, gb = find(a), find(b)
        if ga == gb:
            continue
        if ga == OCEAN or gb == OCEAN:
            g = gb if ga == OCEAN else ga
            n = nodes[group_node[g]]
            n.spill, n.receiver, n.receiver_leaf = s, OCEAN, OCEAN
            parent[g] = OCEAN
            continue
        na, nb = nodes[group_node[ga]], nodes[group_node[gb]]
        m = Node(id=next_id,
                 leaf_labels=np.concatenate([na.leaf_labels, nb.leaf_labels]),
                 children=(na.id, nb.id),
                 min_elev=min(na.min_elev, nb.min_elev),
                 merge_level=s)
        nodes[next_id] = m
        na.spill, na.receiver, na.receiver_leaf, na.parent = s, nb.id, b, m.id
        nb.spill, nb.receiver, nb.receiver_leaf, nb.parent = s, na.id, a, m.id
        parent[gb] = ga
        group_node[ga] = m.id
        next_id += 1
    return nodes


def build_hierarchy(z: np.ndarray, valid: np.ndarray | None = None, *,
                    cell_area: float = 1.0, connectivity: int = 4,
                    min_depth: float = 0.0, max_prune_iter: int = 10) -> BasinHierarchy:
    """Build the depression hierarchy for a DEM.

    Parameters
    ----------
    z : 2-D array of ground elevation. NaN marks cells outside the domain.
    valid : optional mask of in-domain cells (default: ``~isnan(z)``).
    cell_area : area of one cell (m^2 for a projected DEM).
    connectivity : 4 (default, matches finite-volume solvers) or 8.
    min_depth : leaves whose depth ``spill - min_elev`` is below this are
        absorbed into their neighbours (removes DEM noise pits). Their volume
        is kept: it appears as small jumps in the absorbing basin's
        stage-volume curve.
    """
    z = np.asarray(z, dtype=np.float64)
    if valid is None:
        valid = ~np.isnan(z)
    valid = valid & ~np.isnan(z)
    zfill = np.where(valid, z, np.nan)

    ocean = _ocean_seed_mask(valid, connectivity)
    plateaus, n_plateaus = _regional_minima(zfill, valid, connectivity)
    touching = np.unique(plateaus[ocean & (plateaus > 0)])
    keep = np.setdiff1d(np.arange(1, n_plateaus + 1), touching)

    for _ in range(max_prune_iter):
        seeds = np.full(z.shape, -1, dtype=np.int32)
        seeds[ocean] = OCEAN
        relabel = np.zeros(n_plateaus + 1, dtype=np.int32)
        relabel[keep] = np.arange(1, keep.size + 1)
        in_kept = (plateaus > 0) & (relabel[plateaus] > 0) & ~ocean
        seeds[in_kept] = relabel[plateaus[in_kept]]
        n_leaves = int(keep.size)

        labels, flood = _priority_flood(zfill, valid, seeds, connectivity)
        nodes = _build_tree(zfill, labels, n_leaves, connectivity)

        shallow = [lab for lab in range(1, n_leaves + 1)
                   if nodes[lab].spill - nodes[lab].min_elev < min_depth]
        if not shallow or min_depth <= 0:
            break
        keep = np.setdiff1d(keep, keep[np.asarray(shallow) - 1])

    return BasinHierarchy(z=zfill, valid=valid, labels=labels, flood_level=flood,
                          cell_area=float(cell_area), nodes=nodes, n_leaves=n_leaves)


# --------------------------------------------------------------------------
# Fill-spill routing and terrain decoding
# --------------------------------------------------------------------------

@dataclass
class FillSpillState:
    content: dict[int, float]     # total water held in each node's subtree
    own: dict[int, float]         # water held at the node's own level (meta: above merge)
    lost: float                   # volume that left the domain
    levels: dict[int, float]      # water-surface elevation of each surface-owning node
    owner_of_leaf: dict[int, int] # leaf -> node whose lake covers it (absent if dry)


def fill_spill(h: BasinHierarchy, leaf_volume: dict[int, float] | np.ndarray) -> FillSpillState:
    """Route water volumes through the hierarchy to a static fill-spill state.

    ``leaf_volume`` gives the water entering each leaf, either as a mapping
    from leaf to volume or as an array indexed by label (index 0 is ignored).
    The final state does not depend on pouring order.
    """
    if isinstance(leaf_volume, np.ndarray):
        leaf_volume = {lab: float(leaf_volume[lab]) for lab in range(1, h.n_leaves + 1)}

    cap = {nid: h.capacity(nid) for nid in h.nodes}
    content = {nid: 0.0 for nid in h.nodes}
    own = {nid: 0.0 for nid in h.nodes}
    lost = 0.0

    def is_full(nid: int) -> bool:
        return content[nid] >= cap[nid] - _EPS_VOL * max(1.0, cap[nid])

    def add(nid: int, vol: float) -> None:
        own[nid] += vol
        cur = nid
        while cur is not None:
            content[cur] += vol
            cur = h.nodes[cur].parent

    for leaf, vol in leaf_volume.items():
        if vol < 0:
            raise ValueError(f"negative volume for leaf {leaf}")
        n, v = int(leaf), float(vol)
        while v > _EPS_VOL:
            node = h.nodes[n]
            room = max(cap[n] - content[n], 0.0)
            take = min(v, room)
            if take > 0:
                add(n, take)
                v -= take
            if v <= _EPS_VOL:
                break
            if node.receiver == OCEAN:
                lost += v
                break
            sib = node.receiver
            if is_full(sib):
                n = node.parent          # both full -> merged lake owns the water
            else:
                n = node.receiver_leaf   # overflow enters the sibling at the pass

    # Which node owns the water surface over each part of the domain.
    levels: dict[int, float] = {}
    owner_of_leaf: dict[int, int] = {}

    def owner(nid: int) -> int:
        """Climb while this node and its sibling are both full (merged lake)."""
        cur = nid
        while True:
            node = h.nodes[cur]
            if node.parent is None or node.receiver == OCEAN:
                return cur
            if is_full(cur) and is_full(node.receiver) and own[node.parent] > _EPS_VOL:
                cur = node.parent
                continue
            return cur

    for leaf in range(1, h.n_leaves + 1):
        if content[leaf] <= _EPS_VOL:
            continue
        o = owner(leaf)
        owner_of_leaf[leaf] = o
        if o not in levels:
            if is_full(o) and h.nodes[o].receiver is not None:
                levels[o] = float(h.nodes[o].spill)
            else:
                levels[o] = float(h.stage_volume(o).level(content[o]))

    return FillSpillState(content=content, own=own, lost=lost, levels=levels,
                          owner_of_leaf=owner_of_leaf)


def decode_depth(h: BasinHierarchy, state: FillSpillState) -> np.ndarray:
    """Terrain decoder: water depth at full DEM resolution from node levels."""
    depth = np.zeros(h.z.shape, dtype=np.float64)
    flat_d, flat_z, flat_f = depth.ravel(), h.z.ravel(), h.flood_level.ravel()
    for nid, eta in state.levels.items():
        cells = h.node_cells(nid)
        wet = flat_f[cells] < eta
        c = cells[wet]
        flat_d[c] = eta - flat_z[c]
    depth[~h.valid] = np.nan
    return depth


def load_dem(path: str):
    """Read a single-band GeoTIFF into ``(z, valid, cell_area, profile)``.

    The DEM must use a projected CRS (cell size in metres). Nodata becomes NaN.
    """
    import rasterio  # optional dependency

    with rasterio.open(path) as src:
        if src.crs is not None and src.crs.is_geographic:
            raise ValueError("DEM must be in a projected CRS; reproject first")
        z = src.read(1, masked=True).astype(np.float64).filled(np.nan)
        cell_area = abs(src.transform.a * src.transform.e)
        profile = src.profile
    return z, ~np.isnan(z), cell_area, profile
