"""LSQR system assembly: parent-side orchestration.

``setup_lsqr`` builds the sparse design matrix + RHS for K offset blocks and
N sky components: it resolves the sky model + column layout, stages shared
memory, dispatches the per-batch row assembly (selfcal.core.assembly) across
a process pool, appends the global constraint blocks
(selfcal.core.constraint_builders), assembles the CSR, and drops
zero-coverage columns (early column compaction). The solver stage that
consumes the result lives in selfcal.core.solve. Also home to the post-solve
coverage/Fisher parsers.
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from concurrent.futures import TimeoutError as _FutTimeout
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.sparse import _sparsetools as _spt
from scipy.sparse import csr_matrix
from tqdm import tqdm

from .. import _state
from ..models.sky_model import SkyModel
from .assembly import _prep_lsqr_batch_worker
from .constraint_builders import (
    grouped_adjacency_block,
    offset_damping_block,
    sky_damping_block,
)
from .layout import SystemLayout
from .shmbuf import SharedBuffer, worker_pool_context
from .spill import PixelSpill, spill_pixel_state

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

__all__ = [
    "setup_lsqr",
    "SetupResult",
    "parse_pixel_counts_sky",
    "parse_pixel_fisher_sky",
    "parse_line_separability",
    "apply_line_fisher_mask",
]


class SetupResult(NamedTuple):
    """What :func:`setup_lsqr` hands back.

    Named fields (rather than a positional tuple) so that optional results
    are simply ``None`` instead of changing the tuple length — callers unpack
    by name and never branch on ``len()``.

    ``pixel_counts`` / ``pixel_fisher`` / ``pixel_cross`` are None exactly
    when ``pixel_spill`` is set: the arrays are parked on scratch disk and the
    caller restores them (once) when it needs them. ``active_mask`` is None
    unless the early zero-coverage-column compaction ran (it does unless a
    constraint row touches an otherwise-uncovered column). ``A`` and ``b`` are
    None when no matrix was built: ``moments_only`` (the pixel state alone) or
    ``reduce`` (``reduced``: each subframe's reduction, in subframe order, None
    for a subframe with no rows; ``constraint_blocks``: the constraint rows). ``offset_counts_solved``: with a
    coverage floor (``min_observations`` or ``offset_min_observations``), the entry counts of the offset columns (the
    full layout's columns from the first offset column on) over the rows the floor leaves in the solve, where
    ``pixel_counts`` counts every row the build made; None without a floor. ``data_rows``: the number of the
    matrix's first rows that are observations (the constraint rows follow them).
    """
    A: object
    b: object
    pixel_counts: object
    pixel_fisher: object
    pixel_cross: object
    active_mask: object = None
    pixel_spill: object = None
    pixel_rhs: object = None
    reduced: object = None
    constraint_blocks: object = None
    offset_counts_solved: object = None
    data_rows: object = None


def _place_rows(rows_local, cols, data, num_rows, n_cols, out_indices, out_data):
    """Lay ``num_rows`` rows out as CSR in ONE C pass (scipy's ``coo_tocsr``).

    Every row receives its entries in their ORIGINAL order — the placement
    the previous Python kernel produced with a stable sort by row plus a
    within-row cumcount, so the bytes written are identical, without the
    sort/cumcount transients (~45 B per entry) and at a fraction of the
    cost. ``out_indices`` / ``out_data`` are the destination spans (views
    into the CSR buffers); the local indptr is returned.
    """
    n = int(rows_local.shape[0])
    idt = np.int64 if (n >= 2**31 or num_rows >= 2**31) else np.int32
    rl = np.ascontiguousarray(rows_local, dtype=idt)
    cl = np.ascontiguousarray(cols, dtype=idt)
    dl = np.ascontiguousarray(data, dtype=out_data.dtype)
    indptr = np.empty(num_rows + 1, dtype=idt)
    if out_indices.dtype == idt:
        _spt.coo_tocsr(int(num_rows), int(n_cols), n, rl, cl, dl,
                       indptr, out_indices, out_data)
    else:                                  # >2**31 entries in one block
        tmp = np.empty(n, dtype=idt)
        _spt.coo_tocsr(int(num_rows), int(n_cols), n, rl, cl, dl,
                       indptr, tmp, out_data)
        out_indices[...] = tmp
        del tmp
    return indptr


def _compact_in_place(indices, e0, e1, col_map, cut=0, chunk=64_000_000):
    """Map ``indices[e0:e1]`` from full column space to compact ids (and,
    for partitioned storage, to ids local to a column range) in place, a
    chunk at a time — no full-span gather temporary."""
    cut = np.int32(cut)
    for c0 in range(e0, e1, chunk):
        v = indices[c0:min(c0 + chunk, e1)]
        if col_map is not None:
            v[...] = col_map[v]
        if cut:
            v -= cut


def _floor_batch(rows_local, cols, data, num_rows, drop_cols, first_offset=None):
    """The coverage floor (``setup_lsqr(min_observations=, offset_min_observations=)``) on one batch: its values with
    every entry of a row that has an entry in a column of ``drop_cols`` (a boolean over the leading columns: the sky's,
    and every column when an offset term has a floor) set to zero, those rows (batch-local, ascending) and, with
    ``first_offset`` (the full layout's first offset column), the entries of those rows per offset column as
    ``(columns, counts)`` (None: no such entry); ``(data, None, None)`` when the batch has none. The rows keep their
    entries, so the row layout and the collated counts stand; the caller zeroes their right-hand side."""
    cols = np.asarray(cols)
    lead = cols < drop_cols.shape[0]
    hit = np.zeros(cols.shape[0], dtype=bool)
    hit[lead] = drop_cols[cols[lead]]
    del lead
    if not hit.any():
        return data, None, None
    rows_local = np.asarray(rows_local)
    flag = np.zeros(int(num_rows), dtype=bool)
    flag[rows_local[hit]] = True
    del hit
    floored = flag[rows_local]
    lost = None
    if first_offset is not None:                  # read at the floored entries alone
        at = cols[np.flatnonzero(floored)]
        at = at[at >= first_offset]
        if at.size:
            lost = np.unique(at, return_counts=True)
        del at
    out = np.array(data, copy=True)
    out[floored] = 0
    return out, np.flatnonzero(flag), lost


def _scatter_one_batch(rows_arr, cols_arr, data_arr, row_offset, num_rows,
                       indptr, col_map, csr_data, csr_indices, n_cols, drop_cols=None, first_offset=None):
    """Place one batch's entries (batch-LOCAL rows, original entry order)
    into the unified CSR buffers.

    A batch owns a contiguous row range, hence a contiguous entry span, and
    writes nothing outside it — so batches can be placed in any order, in
    any process (pure data movement), and re-placing one is idempotent.
    Column ids are compacted in place afterwards. The row layout the kernel
    derives from the batch itself is checked against the global indptr; a
    disagreement raises instead of silently corrupting the matrix. With
    ``drop_cols`` the coverage floor zeroes the rows with an entry in those
    columns (:func:`_floor_batch`); returns ``(rows, lost)``: those rows
    (batch-local) and their entries per offset column (``first_offset``),
    each None when there is none.
    """
    n = int(rows_arr.shape[0])
    e0 = int(indptr[row_offset])
    e1 = int(indptr[row_offset + num_rows])
    if e1 - e0 != n:
        raise RuntimeError(f"batch entry count {n} != indptr span {e1 - e0}")
    if n == 0:
        return None, None
    dropped = lost = None
    if drop_cols is not None:
        data_arr, dropped, lost = _floor_batch(rows_arr, cols_arr, data_arr, num_rows, drop_cols, first_offset)
    local = _place_rows(rows_arr, cols_arr, data_arr, num_rows, n_cols,
                        csr_indices[e0:e1], csr_data[e0:e1])
    for k0 in range(0, num_rows + 1, 16_000_000):      # bounded comparison temp
        k1 = min(k0 + 16_000_000, num_rows + 1)
        if not np.array_equal(local[k0:k1].astype(np.int64) + e0,
                              indptr[row_offset + k0:row_offset + k1]):
            raise RuntimeError("batch row layout disagrees with the global indptr")
    del local
    _compact_in_place(csr_indices, e0, e1, col_map)
    return dropped, lost


def _scatter_batch_worker(task):
    """One batch, in a worker process. Pure data movement — see _scatter_one_batch.

    Everything the worker needs arrives EXPLICITLY in ``task`` (spill file
    paths + SharedBuffer handles); nothing is inherited from the parent, so
    the pool can use the fork-safe forkserver start method. Returns what
    :func:`_scatter_one_batch` returns.
    """
    row_offset, num_rows, files, n_cols, bufs, first_offset = task
    fr, fc, fd = files
    rows_mm = np.memmap(fr, dtype=np.int32, mode='r')
    cols_mm = np.memmap(fc, dtype=np.int32, mode='r')
    data_mm = np.memmap(fd, dtype=np.float32, mode='r')
    col_map = bufs['col_map'].array if bufs['col_map'] is not None else None
    drop = bufs.get('drop_cols')
    out = _scatter_one_batch(rows_mm, cols_mm, data_mm, row_offset, num_rows,
                             bufs['indptr'].array, col_map,
                             bufs['csr_data'].array, bufs['csr_indices'].array, n_cols,
                             drop_cols=drop.array if drop is not None else None, first_offset=first_offset)
    del rows_mm, cols_mm, data_mm, col_map
    for b in bufs.values():
        if b is not None:
            b.close()
    return out


def _range_ids(cols_full, full_cuts):
    """uint8 column-range id of every entry, from FULL-space column ids
    (``T - 1`` vectorised comparisons — much cheaper than a searchsorted)."""
    rid = np.zeros(cols_full.shape[0], dtype=np.uint8)
    for t in range(1, len(full_cuts) - 1):
        rid += (cols_full >= cols_full.dtype.type(full_cuts[t]))
    return rid


def _bincount_pieces(cols, weights=None, edges=None):
    """``np.bincount(cols, weights)`` as pieces ``[(lo, sums)]``: one per segment ``[edges[k], edges[k + 1])`` of the
    column space that holds entries (``edges`` None: one segment), each over its entries' columns from the smallest to
    the largest, ``sums[i]`` the sum at column ``lo + i``.

    Added into an accumulator at their ``lo`` (:func:`_add_pieces`), the pieces leave in it the bytes that adding the
    full-length ``np.bincount(cols, weights, minlength=len(accumulator))`` would: each column's sum is over the same
    entries in the same order, and a column no piece reaches would have received an exact zero, which changes no sum
    (a bincount's sums start at ``+0.0``, so no accumulated value is ``-0.0``). The pieces cost the span of the
    columns the entries touch, where the full-length bincount allocates, zeroes and adds the whole column space."""
    pieces = []
    for a, b in ([(None, None)] if edges is None else zip(edges[:-1], edges[1:])):
        if a is None:
            c, w = cols, weights
        else:
            m = (cols >= a) & (cols < b)
            c = cols[m]
            w = None if weights is None else weights[m]
        if c.size == 0:
            continue
        lo = int(c.min())
        pieces.append((lo, np.bincount(c - lo, weights=w, minlength=int(c.max()) - lo + 1)))
    return pieces


def _add_pieces(target, pieces):
    """Adds :func:`_bincount_pieces`' pieces into ``target`` in place, in their order."""
    for lo, sums in pieces:
        part = target[lo:lo + sums.size]
        np.add(part, sums, out=part)


def _scatter_block_split(rows_local, cols_arr, data_arr, num_rows, layout,
                         col_map, csr_data, csr_indices, ip_all, n_cols, drop_cols=None, first_offset=None):
    """Place one STORAGE BLOCK (a spill batch, or one constraint block) into
    the column-partitioned layout. With ``drop_cols`` the coverage floor
    zeroes the rows with an entry in those columns (:func:`_floor_batch`);
    returns ``(rows, lost)`` as :func:`_scatter_one_batch` does (block-local rows).

    The buffers are (block, range)-major: block b's entries are contiguous,
    and inside them range 0's rows come first, then range 1's, ... so every
    (block, range) piece is itself a contiguous CSR with its own int32
    indptr (the indptrs live back-to-back in ``ip_all``). Handing
    ``coo_tocsr`` the VIRTUAL row ``range_id * num_rows + row`` produces
    exactly that layout in one C pass: each piece's rows keep their original
    entry order — the unified placement restricted to the range — and the
    virtual indptr carries every piece's indptr. Column ids are compacted
    and made range-local afterwards, in place.

    ``layout`` = (T, full_cuts, cuts_c, blk_start, blk_nnz, ip_off,
    expected_range_nnz); the placed per-range entry counts must match the
    per-range totals counted while collating the workers' results, else this raises.
    """
    T, full_cuts, cuts_c, blk_start, blk_nnz, ip_off, expected = layout
    n = int(rows_local.shape[0])
    if n != int(blk_nnz):
        raise RuntimeError(f"storage block entry count {n} != layout nnz {blk_nnz}")
    ip_view = ip_all[ip_off:ip_off + T * (num_rows + 1)]
    if n == 0:
        ip_view[:] = 0
        return None, None
    dropped = lost = None
    if drop_cols is not None:
        data_arr, dropped, lost = _floor_batch(rows_local, cols_arr, data_arr, num_rows, drop_cols, first_offset)
    vdt = np.int64 if (T * num_rows >= 2**31 or n >= 2**31) else np.int32
    key = _range_ids(cols_arr, full_cuts).astype(vdt)
    key *= vdt(num_rows)
    np.add(key, rows_local, out=key, casting='unsafe')
    vip = _place_rows(key, cols_arr, data_arr, T * num_rows, n_cols,
                      csr_indices[blk_start:blk_start + n],
                      csr_data[blk_start:blk_start + n])
    del key
    for t in range(T):
        seg = vip[t * num_rows:(t + 1) * num_rows + 1]
        s0, s1 = int(seg[0]), int(seg[-1])
        if s1 - s0 != int(expected[t]):
            raise RuntimeError(f"column range {t}: {s1 - s0} entries placed, "
                               f"{int(expected[t])} expected from the collated counts")
        o = t * (num_rows + 1)
        np.subtract(seg, seg[0], out=ip_view[o:o + num_rows + 1], casting='unsafe')
        _compact_in_place(csr_indices, blk_start + s0, blk_start + s1,
                          col_map, cut=int(cuts_c[t]))
    return dropped, lost


def _scatter_block_worker_split(task):
    """Partitioned-layout placement of one spill batch in a worker process. Returns what
    :func:`_scatter_block_split` returns."""
    num_rows, files, layout, n_cols, bufs, first_offset = task
    fr, fc, fd = files
    rows_mm = np.memmap(fr, dtype=np.int32, mode='r')
    cols_mm = np.memmap(fc, dtype=np.int32, mode='r')
    data_mm = np.memmap(fd, dtype=np.float32, mode='r')
    col_map = bufs['col_map'].array if bufs['col_map'] is not None else None
    drop = bufs.get('drop_cols')
    out = _scatter_block_split(rows_mm, cols_mm, data_mm, num_rows, layout, col_map,
                               bufs['csr_data'].array, bufs['csr_indices'].array,
                               bufs['ip_all'].array, n_cols,
                               drop_cols=drop.array if drop is not None else None, first_offset=first_offset)
    del rows_mm, cols_mm, data_mm, col_map
    for b in bufs.values():
        if b is not None:
            b.close()
    return out


def _setup_reduced(batched_tasks, *, max_workers, total_cols, num_frames, shm_objects, constraint_blocks):
    """``setup_lsqr(reduce=...)``: the subframes' reductions from the workers (no matrix), the entry
    counts per column (as the matrix build's collation accumulates them), then the constraint rows
    (``constraint_blocks(pixel_counts)``). Returns the :class:`SetupResult`, or None when no
    subframe has data."""
    pixel_counts = np.zeros(total_cols, dtype=np.int64)
    reduced = [None] * num_frames
    try:
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=worker_pool_context()) as executor:
            futures = [executor.submit(_prep_lsqr_batch_worker, batch) for batch in batched_tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Reducing subframes",
                               disable=not _state.progress_enabled):
                for index, value, (ids, counts) in future.result():
                    reduced[index] = value
                    pixel_counts[ids] += counts            # integers: exact in any order
    finally:
        for shm in shm_objects:
            shm.close()
            shm.unlink()
    if all(v is None for v in reduced):
        logger.warning("No valid data found in any subframe.")
        return None
    return SetupResult(A=None, b=None, pixel_counts=pixel_counts, pixel_fisher=None, pixel_cross=None,
                       reduced=reduced, constraint_blocks=constraint_blocks(pixel_counts))


def _read_shm(info):
    """Read an array from shared memory and clean up the segment."""
    name, shape, dtype = info
    shm = SharedMemory(name=name)
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf).copy()
    shm.close()
    shm.unlink()
    return arr


def _floor_columns(pixel_counts, pixel_fisher, pixel_rhs, pixel_cross, *, num_sky, num_sky_blocks, col_bases,
                   total_cols, min_observations, offset_min_observations):
    """The coverage floor's columns (``setup_lsqr(min_observations=, offset_min_observations=)``): the sky pixels
    the collated counts show observed fewer times than the floor (every sky term's column of them), and the offsets
    of a map with a floor observed fewer times than it. Their pixel state is zeroed here (counts, Fisher, cross and
    right-hand-side moments: they read as uncovered from here on). Returns a boolean over the leading columns of the
    layout, or None when nothing is floored."""
    drop_cols = None
    if min_observations is not None:
        obs = pixel_counts[:num_sky]              # the first sky term's observations of each grid pixel
        drop_px = (obs > 0) & (obs < int(min_observations))
        n_drop_px = int(np.count_nonzero(drop_px))
        if n_drop_px:
            drop_cols = np.tile(drop_px, num_sky_blocks)          # every sky term's column of those pixels
            pixel_counts[:drop_cols.size][drop_cols] = 0
            pixel_fisher[:drop_cols.size][drop_cols] = 0.0
            if pixel_rhs is not None:
                pixel_rhs[drop_cols] = 0.0
            if pixel_cross is not None:
                for v in pixel_cross.values():
                    v[drop_px] = 0.0
        logger.info(f"Coverage floor: {n_drop_px} sky pixels observed fewer than {int(min_observations)} times "
                    "leave the solve.")
    if offset_min_observations is not None:
        # The offset maps' floors (Offsets(min_observations=)), judged on the same collated counts: their rows are
        # zeroed in the same pass as the sky floor's, the mask now over every column.
        drop_off = np.zeros(total_cols, dtype=bool)
        for m, n in enumerate(offset_min_observations):
            if n is None:
                continue
            a, c = int(col_bases[m]), int(col_bases[m + 1])
            cnt = pixel_counts[a:c]
            drop_off[a:c] = (cnt > 0) & (cnt < int(n))
            logger.info(f"Coverage floor: {int(np.count_nonzero(drop_off[a:c]))} offsets of map {m} observed "
                        f"fewer than {int(n)} times leave the solve.")
        if drop_off.any():
            pixel_counts[drop_off] = 0
            pixel_fisher[drop_off] = 0.0
            if drop_cols is not None:
                drop_off[:drop_cols.size] |= drop_cols
            drop_cols = drop_off
    return drop_cols


def _offset_counts_solved(counts, lost, first_offset):
    """``SetupResult.offset_counts_solved``: ``counts`` (int64, the offset columns' collated counts from the full
    layout's column ``first_offset`` on, the coverage floor's own columns already zeroed) less ``lost``, the entries of
    the rows the floor zeroed, as ``(columns, counts)`` pairs (full-layout columns, each column once per pair), in
    place. A column the floor itself left without data stays at zero."""
    taken = np.zeros(counts.size, dtype=np.int64)
    for cols, n in lost:
        taken[np.asarray(cols, dtype=np.int64) - first_offset] += n
    np.subtract(counts, taken, out=counts, where=counts > 0)
    return counts


def _compaction(pixel_counts, drop_cols, constraint_blocks, total_cols, alloc):
    """The early column compaction: every column with entries (``pixel_counts > 0``, plus the floor's columns, whose
    zeroed entries keep their slots) is kept and the others dropped, unless a constraint row points at a column
    without entries (the compaction is then left to the solver). Returns ``(active_mask, col_map, n_active)``:
    the kept columns of the full layout and the int32 map from full to compact ids (``alloc(name, n, dtype)`` makes
    it), both None when the compaction does not run."""
    active_mask = pixel_counts > 0
    if drop_cols is not None:        # the floor's columns keep their slots: their zeroed entries need one
        active_mask[:drop_cols.size] |= drop_cols
    for blk in constraint_blocks:
        cols_b = blk['cols']
        if cols_b.size and not active_mask[cols_b].all():
            return None, None, int(total_cols)
    n_active = int(active_mask.sum())
    assert n_active < 2**31, (
        f"n_active={n_active} overflows int32 column ids")
    # int32 halves both the map itself (total_cols entries) and every
    # per-batch col_map[cols_b] gather output of the placement. Values are
    # exact (cumsum <= n_active < 2^31).
    col_map = alloc('col_map', int(active_mask.size), np.int32)
    np.cumsum(active_mask, dtype=np.int32, out=col_map)
    col_map -= 1
    logger.info(f"Compacting zero-coverage columns inline ({n_active}/{total_cols} active).")
    return active_mask, col_map, n_active


#: the most columns a system with 32-bit column ids can have (the batches, their spill files, the stored matrix's
#: indices); a setup that builds no matrix (``moments_only``) takes more, with 64-bit ids (:func:`column_dtype`)
MAX_COLUMNS = 2**31


def column_dtype(total_cols):
    """The integer type of the batches' column ids for a system of ``total_cols`` columns: ``int32`` up to
    :data:`MAX_COLUMNS` columns, ``int64`` beyond."""
    return np.int32 if int(total_cols) <= MAX_COLUMNS else np.int64


def check_columns(total_cols, num_sky_blocks, num_sky, wide=False):
    """Refuse a system whose columns do not fit the matrix build's 32-bit column ids: ``total_cols`` columns
    (``num_sky_blocks`` sky terms of ``num_sky`` reference pixels each, then the offsets) need ids up to
    ``total_cols - 1``. Beyond :data:`MAX_COLUMNS` the ids would wrap and every sum over them would be wrong.
    ``wide``: the setup builds no matrix (``moments_only``); its batches then carry 64-bit column ids
    (:func:`column_dtype`) and any number of columns is accepted."""
    if int(total_cols) > MAX_COLUMNS and not wide:
        sky = int(num_sky_blocks) * int(num_sky)
        raise ValueError(
            f"{int(total_cols):,} columns ({int(num_sky_blocks)} sky terms x {int(num_sky):,} reference pixels, then "
            f"{int(total_cols) - sky:,} offset columns): the matrix build keeps column ids as 32-bit integers, which "
            f"allow at most {MAX_COLUMNS:,} columns. Fit fewer sky terms or use a smaller reference grid (a setup "
            f"that builds no matrix, moments_only, takes more).")


def _float32_exact(p) -> bool:
    """Whether every value of ``p`` is exactly a float32 (the right-hand side is then kept in float32)."""
    return p.dtype == np.float32 or p.size == 0 or np.array_equal(p, p.astype(np.float32).astype(np.float64))


def _setup_table(batched_tasks, *, max_workers, shm_objects, layout, num_sky, num_sky_blocks, sky_rhs_moments,
                 constraint_blocks, min_observations, offset_min_observations, expansion, functions='computed',
                 row_order='frame', rhs_dir=None):
    """``setup_lsqr(matrix='compact')``: the system as an :class:`~selfcal.core.observations.ObservationTable`.

    The workers build each batch's rows as always and ship their observations with the batch's share of the
    per-column moments (:func:`selfcal.core.assembly._table_batch`); the moments are added in batch order, as the
    stored matrix's collation adds them, so the pixel state is the same bytes. The coverage floor, the constraint
    rows (a small stored matrix after the data rows), the column compaction and the right-hand side then follow the
    stored path's rules. ``row_order='sky'``: the data rows and their right-hand side are then regrouped by ranges of
    reference pixels (:func:`selfcal.core.observations.by_sky_range`) before the coverage floor. ``rhs_dir`` (with
    ``row_order='sky'``): the right-hand side is never in memory: each batch's goes to an unnamed file there as it
    arrives (float64, exact), the regrouping places it from that file into another, memory-mapped, in the dtype the
    rule below gives (the same bytes), and that map is the result's ``b``; the files go when they are closed. At most
    ``2 * max_workers`` batches are handed out and not yet folded, so the results waiting for their turn in batch order
    stay bounded when the fold is slower than the workers. Returns the :class:`SetupResult`, or ``(None, None)`` when
    no subframe has data.
    """
    from .observations import ObservationTable, _Block, _Expansion, by_sky_range
    total_cols = layout.total_cols
    num_sky_eff = num_sky_blocks * num_sky
    pixel_counts = np.zeros(total_cols, dtype=np.int64)
    pixel_fisher = np.zeros(total_cols, dtype=np.float64)
    pixel_rhs = np.zeros(num_sky_eff + num_sky, dtype=np.float64) if sky_rhs_moments else None
    pairs = [(i, j) for i in range(num_sky_blocks) for j in range(i + 1, num_sky_blocks)]
    pixel_cross = {p: np.zeros(num_sky, dtype=np.float64) for p in pairs} if num_sky_blocks >= 2 else None
    blocks, b_pieces = [], []
    n_obs = n_entries = 0
    raw, raw_f32 = None, True                     # rhs_dir: the batches' right-hand sides on disk, all float32-exact
    if rhs_dir is not None:
        os.makedirs(rhs_dir, exist_ok=True)
        raw = tempfile.TemporaryFile(dir=rhs_dir)

    def fold(r):
        """One batch, in batch order: its moments added to the pixel state, its observations kept as a block;
        returns its right-hand side."""
        nonlocal n_obs, n_entries
        shm = r['shm']
        sky, x, y, w, b = (_read_shm(shm[k]) for k in ('sky', 'x', 'y', 'w', 'b'))
        ids = _read_shm(shm['ids'])
        pixel_counts[ids] += _read_shm(shm['counts'])
        pixel_fisher[ids] += _read_shm(shm['fisher'])
        if pixel_cross is not None:
            for pair, (u_meta, v_meta) in shm['cross'].items():
                pixel_cross[pair][_read_shm(u_meta)] += _read_shm(v_meta)
        if pixel_rhs is not None:
            u_meta, v_meta = shm['rhs']
            pixel_rhs[_read_shm(u_meta)] += _read_shm(v_meta)
        frames = r['frames']
        frame_rows = np.array([f[1] for f in frames] + [frames[-1][2]], dtype=np.int64)
        blocks.append(_Block([f[0] for f in frames], frame_rows, sky, x, y, w, np.flatnonzero(b == 0),
                             r['n_entries']))
        n_obs += int(r['num_rows'])
        n_entries += int(r['n_entries'])
        return b

    # A finished batch's arrays wait in shared memory until its turn in batch order, so at most twice as many batches
    # as workers are handed out and not yet folded (each worker one running, one finished and waiting); the next goes
    # out as one is folded. When the fold is slower than the workers, the waiting results stay bounded.
    in_flight = 2 * max_workers
    queue = iter(enumerate(batched_tasks))
    try:
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=worker_pool_context()) as executor:
            futures, pending, next_id = {}, {}, 0

            def submit():
                for i, batch in queue:
                    futures[executor.submit(_prep_lsqr_batch_worker, batch)] = i
                    return

            for _ in range(in_flight):
                submit()
            with tqdm(total=len(batched_tasks), desc="Building the observation table",
                      disable=not _state.progress_enabled) as bar:
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending[futures.pop(future)] = future.result()
                        bar.update()
                    while next_id in pending:             # batch-id order: the moments' float64 sums depend on it
                        r = pending.pop(next_id)
                        next_id += 1
                        if r is not None:
                            piece = fold(r)
                            if raw is None:
                                b_pieces.append(piece)
                            else:
                                raw_f32 = raw_f32 and _float32_exact(piece)
                                np.asarray(piece, dtype=np.float64).tofile(raw)
                            del piece
                        submit()
    finally:
        for shm in shm_objects:
            shm.close()
            shm.unlink()
    if not blocks:
        logger.warning("No valid data found in any subframe.")
        return None, None

    drop_cols = _floor_columns(pixel_counts, pixel_fisher, pixel_rhs, pixel_cross, num_sky=num_sky,
                               num_sky_blocks=num_sky_blocks, col_bases=layout.col_bases, total_cols=total_cols,
                               min_observations=min_observations, offset_min_observations=offset_min_observations)
    first_off = int(layout.col_bases[0])
    off_solved = (np.array(pixel_counts[first_off:], dtype=np.int64)       # as the stored path's
                  if min_observations is not None or offset_min_observations is not None else None)
    cblocks = constraint_blocks(pixel_counts)
    active_mask, col_map, n_active = _compaction(pixel_counts, drop_cols, cblocks, total_cols,
                                                 lambda name, n, dtype: np.empty(n, dtype=dtype))
    model = _Expansion(**expansion, col_map=col_map)
    if row_order == 'sky':                        # the column base of every frame of the solve, the rows' own frames
        gbase = model.column_bases(np.arange(1 + max(int(blk.frames.max()) for blk in blocks)))
    else:
        for blk in blocks:
            blk.base = model.column_bases(blk.frames)

    # The constraint rows: a stored matrix after the data rows, in solver columns, each row's entries sorted by
    # column and duplicates summed (scipy's conversion from triplets: the kernels of the stored path's placement).
    tail, tail_b = None, []
    if cblocks:
        rows_l, cols_l, data_l, off = [], [], [], 0
        for blk in cblocks:
            rows_l.append(np.asarray(blk['rows_local'], dtype=np.int64) + off)
            cols_l.append(np.asarray(blk['cols'], dtype=np.int64))
            data_l.append(np.asarray(blk['data'], dtype=np.float32))
            tail_b.append(np.asarray(blk['b']))
            off += int(blk['num_rows'])
        cols = np.concatenate(cols_l)
        if col_map is not None:
            cols = col_map[cols]
        tail = csr_matrix((np.concatenate(data_l), (np.concatenate(rows_l), cols)), shape=(off, n_active))
        tail.sum_duplicates()
        tail.sort_indices()
        tail.indices = tail.indices.astype(np.int32, copy=False)
        tail.indptr = tail.indptr.astype(np.int32, copy=False)

    # The right-hand side: float32 when every value is exactly representable (the stored path's rule), the pieces
    # copied in one at a time and each released once copied (never the pieces and the whole at once).
    pieces = b_pieces + tail_b
    del b_pieces, tail_b
    can_f32 = all(_float32_exact(p) for p in pieces) and raw_f32
    n_b = sum(int(p.shape[0]) for p in pieces) + (n_obs if raw is not None else 0)
    dt = np.float32 if can_f32 else (np.float64 if raw is not None else np.result_type(*[p.dtype for p in pieces]))
    if raw is None:
        full_b = np.empty(n_b, dtype=dt)
        pos = 0
    else:                                         # the data rows' part is placed by the regrouping, from the disk
        raw.flush()
        src = np.memmap(raw, dtype=np.float64, mode='r', shape=(n_obs,))
        mapped = tempfile.TemporaryFile(dir=rhs_dir)
        mapped.truncate(n_b * np.dtype(dt).itemsize)
        full_b = np.memmap(mapped, dtype=dt, mode='r+', shape=(n_b,))
        pos = n_obs
    while pieces:
        p = pieces.pop(0)
        full_b[pos:pos + p.shape[0]] = p
        pos += int(p.shape[0])
        del p

    if row_order == 'sky':
        entries = sum(blk.nnz for blk in blocks)
        if raw is None:
            blocks, b_data = by_sky_range(blocks, full_b[:n_obs], num_sky, gbase, threads=max_workers)
            full_b[:n_obs] = b_data
            del b_data
        else:
            blocks, _ = by_sky_range(blocks, src, num_sky, gbase, threads=max_workers, out=full_b[:n_obs])
            del src
            raw.close()
        del gbase
    table = ObservationTable(blocks, tail, n_active, model, threads=max_workers, functions=functions,
                             row_order=row_order, entries=entries if row_order == 'sky' else None)
    if drop_cols is not None:
        if off_solved is None:
            rows = table.floor(drop_cols)
        else:                                     # the floored rows' entries counted in the same pass
            rows, lost = table.floor(drop_cols, first_column=first_off)
            off_solved = _offset_counts_solved(off_solved, lost, first_off)
        full_b[rows] = 0
        logger.info(f"Coverage floor: {rows.size} observations of those columns set to zero "
                    "(values and right-hand side); the columns stay without data.")
    logger.info(f"Matrix hand-over: observation table of {n_obs} observations in {len(blocks)} blocks "
                f"({table.nbytes / 1e9:.2f} GB"
                + (f", of which {table.values_nbytes / 1e9:.2f} GB the model's stored values" if functions == 'stored'
                   else '')
                + f") standing for {n_entries} entries (stored: {n_entries * 8 / 1e9:.1f} GB)"
                + (f", {tail.shape[0]} constraint rows stored" if tail is not None else '')
                + f"; {n_active} columns.")
    if pixel_cross is not None and num_sky_blocks == 2:
        pixel_cross = pixel_cross[(0, 1)]
    return SetupResult(A=table, b=full_b, pixel_counts=pixel_counts, pixel_fisher=pixel_fisher,
                       pixel_cross=pixel_cross, pixel_rhs=pixel_rhs, active_mask=active_mask,
                       offset_counts_solved=off_solved, data_rows=table.n_data_rows)


def setup_lsqr(file_list: list[str], ref_shape: tuple[int, int],
               chunk_maps: list[np.ndarray] | None = None,
               grid_valid_weight: np.ndarray | None = None,
               apply_mask: bool = True, apply_weight: bool = False,
               valid_threshold: float = 0.99,
               outlier_thresh: float | None = None, outlier_group_edges=None,
               max_workers: int = 20,
               ignore_list: list[int] | None = None, oversample_factor: int = 1,
               batch_size: int = 10, offset_regularization: bool = False,
               reg_weights: list[float] | None = None, adj_infos: list | None = None,
               det_groups_list: list | None = None,
               postprocess_func: Callable | None = None,
               preprocess_func: Callable | None = None,
               weighted_damping: bool = False, damp_weight: float = 0.0,
               damp_offset_maps: list[float] | None = None,
               group_adjacency_maps: list[int] | None = None,
               det_aux: list[np.ndarray] | None = None,
               aux_keys: list[str] | None = None,
               damp_weight_line: float | None = None,
               sky_model: SkyModel | None = None,
               sky_rhs_moments: bool = False,
               batch_spill_dir: str | None = None,
               basis_list: list | None = None,
               variables=None,
               weight_function=None,
               priors: list | None = None,
               outlier_group_variable: str | None = None,
               outlier_chunk_groups=None,
               fixed_sky: bool = False, moments_only: bool = False,
               reduce: Callable | None = None,
               min_observations: int | None = None,
               offset_min_observations: list | None = None,
               matrix: str = 'stored', window_edge: str = 'partial', functions: str = 'computed',
               row_order: str = 'frame', rhs_on_disk: bool = False) -> SetupResult:
    """Prepares the LSQR matrix A and vector b for all subframes in parallel.

    ``matrix``: how the matrix is kept. ``'stored'`` (default): its entries, as a csr matrix or the block storages
    below. ``'compact'``: an :class:`~selfcal.core.observations.ObservationTable`, the observations the rows are
    made from (16 bytes each instead of the row's 8 to 12 entries of 8 bytes), made again with the build's arithmetic
    whenever the solve reads the matrix, so the products are the stored matrix's to the bit; it needs numba, holds
    data rows only (no per-frame adjacency rows) and the model's functions may not read the stored values, flag
    bits, layers or frame functions. ``functions``, with the table: ``'computed'`` (its functions evaluated at every
    pass) or ``'stored'`` (their values evaluated once and kept with the table, 4 bytes per value, a basis that is
    mostly zero packed: faster passes for a larger table, the same values). ``row_order``, with the table:
    ``'frame'`` (each frame's rows together, the stored matrix's order) or ``'sky'`` (the rows regrouped by ranges of
    reference pixels, in their order within each: :func:`selfcal.core.observations.by_sky_range`; the same rows in
    another order, so the sums over rows round differently). ``rhs_on_disk``, with ``row_order='sky'``: the
    right-hand side is parked in ``batch_spill_dir`` while the rows are regrouped and placed back from the copy, so it
    is never in memory twice (``sc.Numerics(row_vectors=False)``; the same bytes, a write and a read of the right-hand
    side more). ``moments_only`` and ``reduce`` build no matrix and ignore these.

    ``fixed_sky``: the sky is known and already subtracted from the data (by a
    frame hook): no sky entries and no sky damping rows are emitted, so the
    system holds the offset terms and their constraint rows alone (the sky columns stay empty and are compacted away) -- the
    offsets given the sky, for any offset model.

    ``moments_only``: build no matrix; the result holds the pixel state alone
    (``pixel_counts``, ``pixel_fisher``, ``pixel_cross`` and, with
    ``sky_rhs_moments``, ``pixel_rhs``: the same arrays the matrix build
    returns), all a closed-form sky solve reads.

    ``reduce``: build no matrix; each subframe's rows (``rows, cols, data, b,
    num_rows``, the triplets the matrix is assembled from) go to
    ``reduce(rows, cols, data, b, num_rows)`` in the workers (a module-level
    function: it is sent to them), and the result holds the reductions
    (``SetupResult.reduced``), ``pixel_counts`` and the constraint rows
    (``SetupResult.constraint_blocks``).

    ``min_observations``: the coverage floor. The sky pixels the collated
    counts show observed fewer times than this (counted over the first sky
    term's entries: after the masks, the clip and the weights) leave the solve:
    at the placement every entry of their rows is set to zero, and so is the
    rows' right-hand side; the rows keep their slots (the layout and the
    collated counts stand) and the pixels' columns stay without data, with
    coverage 0 in ``pixel_counts`` and the other pixel state from the
    constraint builders on. A single observation's row is fitted exactly by
    its pixel's own value and informs no other unknown, so the solution of
    every other unknown is the one without those rows. ``offset_min_observations``: per offset map, a floor or
    None (``Offsets(min_observations=)``): the offsets the collated counts show observed fewer times than their
    map's floor leave the solve the same way (their rows zeroed, their columns without data); an offset observed
    once fits its one row exactly and informs no other unknown either. Matrix builds only
    (not with ``moments_only`` or ``reduce``).

    ``batch_spill_dir``: when set, workers stream each batch's bulk COO
    arrays (rows/cols/data, 12 B per entry — the dominant setup-phase
    resident) to files under this directory instead of SharedMemory, and
    the main process reads them back as read-only memmaps. The bytes and
    every accumulation order are identical (byte-equal outputs); the
    difference is that the ~12 B/nnz batch payload becomes page cache —
    reclaimable under memory pressure — instead of anonymous RAM + tmpfs.
    Files are deleted as each batch is scattered. ``b`` stays on the
    SharedMemory path (its dtype varies per batch and it is ~25x smaller).
    Default None keeps the pure-SharedMemory behavior.

    The model is ``d_i = s(p_i) + Σ_m o^(m)[g_m(k), c_m(i)] + ε`` (``s`` the sky): K
    independent additive offset blocks, each with its own chunk map, frame-to-group
    mapping and smoothness rows. With K=1 the
    multi-map machinery reduces exactly to a plain single-chunk-map solve
    with no extra terms.

    Build phases (the numbered comment sections in the function body):
    1 collate worker batch results; 2a–2e row bookkeeping, constraint blocks,
    b, indptr; 3 allocate the CSR buffers; 4a/4b scatter data + constraint
    rows into them; 5 finalize the CSR / BlockCSR.

    Parameters
    ----------
    file_list : list
        List of paths to the reprojected HDF5 files.
    ref_shape : tuple, list
        Shape of the reference frame (height, width).
    chunk_maps : list of np.ndarray or None
        K chunk maps (each must be 0-indexed and contiguous). All maps must
        share the same shape. ``None`` or an empty list disables the offset
        block entirely.
    grid_valid_weight : np.ndarray, optional
        Weight indicating valid pixels for each grid pixel.
    window_edge : {'partial', 'inside'}, optional
        The observations at the edge of ``grid_valid_weight > 0`` (the job's window).
        ``'partial'`` (default): an observation whose bilinear sampling straddles the
        edge is kept, its weight times its sample of ``grid_valid_weight``.
        ``'inside'``: only the observations whose sampling lies wholly inside are kept
        (:func:`selfcal.core.subframe._inside_row_mask`).
    reg_weights : list of float or None
        Per-map adjacency regularization weights (length K). Defaults to all 0.
    adj_infos : list of tuple or None
        Per-map precomputed adjacency information (length K). Each entry is a
        ``(chunk_i, chunk_j)`` tuple or ``None``.
    det_groups_list : list or None
        Per-map frame→group labels (length K). Each entry is ``None`` (one
        group per frame) or an array of length num_frames.
    sky_rhs_moments : bool, optional
        Also stream the per-pixel RIGHT-HAND-SIDE moments ``Σ (w·G_j)·(w·v)``
        for every sky block j (same per-batch bincount as the Fisher/cross
        moments). Together with ``pixel_fisher`` / ``pixel_cross`` these are the
        complete per-pixel normal equations, which lets a K=0 sky-only solve be
        done in CLOSED FORM per pixel (``selfcal.core.solution.
        solve_sky_closed_form``) — no LSQR, no iteration count, no
        semi-convergence on low-diversity pixels. Returned as
        ``SetupResult.pixel_rhs`` (``((num_sky_blocks + 1) * num_sky,)`` float64: the
        blocks' moments, then ``Σ (w·v)²`` per pixel, over the observations with an entry
        in the first sky block, from which a closed-form solve has its chi-squared per
        pixel) or None. Default False = byte-identical to before.
    apply_mask : bool, optional
        Apply each subframe's data-quality mask when reading it (default True).
    apply_weight : bool, optional
        Weight each pixel's data row by its ``valid_weight`` instead of unit
        weight (default False).
    valid_threshold : float, optional
        Minimum valid fraction for a reprojected pixel to be kept (default 0.99).
    outlier_thresh : float or None, optional
        Sigma threshold for per-subframe outlier rejection; ``None`` (the default) disables it.
    max_workers : int, optional
        Number of worker processes in the row-assembly pool (default 20).
    ignore_list : list of int or None, optional
        Data-quality flag values to treat as invalid; ``None``/empty ignores none.
    oversample_factor : int, optional
        Sub-pixel oversampling factor applied when reading each subframe.
    batch_size : int, optional
        Number of subframes assembled per worker batch (default 10).
    offset_regularization : bool, optional
        Enable the per-map adjacency (smoothness) rows.
    postprocess_func : callable or None, optional
        Optional per-subframe postprocessing hook run inside the worker.
    preprocess_func : callable or None, optional
        Optional per-subframe preprocessing hook run inside the worker.
    weighted_damping : bool, optional
        Enable coverage-weighted Tikhonov damping of the sky blocks.
    damp_weight : float, optional
        Coverage-weighted damping weight for the continuum sky block (default 0: none).
    damp_offset_maps : list of float or None, optional
        Coverage-weighted damping of the offset columns, per map (length K):
        map ``m`` is damped with weight ``damp_offset_maps[m]`` and maps with
        weight 0 stay free. Use it to
        gauge a per-frame map that should absorb only frame-unique artifacts
        while a detector-fixed map stays undamped.
    group_adjacency_maps : list of int or None, optional
        Maps whose adjacency regularization is emitted once per group with
        weight ``reg_weight·√k`` instead of once per frame by the workers.
        Same normal equations; nnz drops from frames×pairs to groups×pairs.
        Only useful for det-grouped maps (a per-frame map has k = 1).
    det_aux : list of np.ndarray or None, optional
        Detector-grid maps sampled at every observation — the *detector* data
        variables (SPHEREx: its band-centre and band-width maps), named by
        ``aux_keys`` (default: the sky model's variables in order).
    aux_keys : list of str or None, optional
        The names of the ``det_aux`` maps.
    damp_weight_line : float or None, optional
        Damping weight of the sky terms after the first that set none of their
        own (default None: none).
    sky_model : SkyModel or None, optional
        The sky terms (each a map times a coefficient of data variables);
        defaults to one constant term.
    batch_spill_dir : str or None, optional
        Directory for streaming each batch's bulk COO arrays to page-cache-backed
        files instead of SharedMemory (see the note above); ``None`` keeps the
        pure-SharedMemory behavior.
    basis_list : list or None, optional
        Per-map :class:`~selfcal.models.offset_model.Basis` (``n`` known
        functions of data variables multiplying the map's offsets; see
        ``OffsetBlock.basis``) or ``None``.
    variables : selfcal.models.variables.VariableSet or None, optional
        Data-variable sources beyond ``det_aux``: per-frame values, reference-
        grid maps, stored layers, derived variables, frame functions (and more
        detector maps). Every function of the model reads variables by name.
    weight_function : object or None, optional
        A function of data variables (``evaluate(obs) -> per-observation
        array``, e.g. a ``Coefficient``) multiplying every observation's
        weight (an inverse-variance weight from a stored variance layer, a
        per-frame quality weight, ...).
    priors : list of callable or None, optional
        User prior rows: each ``prior(info)`` (``info`` a :class:`SystemInfo`:
        the column layout and the per-column coverage) returns a
        ``ConstraintBlock`` (or ``(rows_local, cols, data, b)``) or ``None``;
        appended after the built-in constraint blocks.
    outlier_group_variable : str or None, optional
        The data variable the grouped clip bins with ``outlier_group_edges``.
    outlier_chunk_groups : array of int or None, optional
        A group per chunk of the first chunk map: the clip judges each pixel
        within the group of the chunk that contributes most to it. Exclusive
        with ``outlier_group_edges``.

    Returns
    -------
    result : SetupResult
        Named tuple ``(A, b, pixel_counts, pixel_fisher, pixel_cross,
        active_mask, pixel_spill)``. Returns ``(None, None)`` instead when no
        valid data is found in any subframe.

    Raises
    ------
    ValueError
        When the system has more columns than the 32-bit column ids hold
        (:func:`check_columns`), before any frame is read; with
        ``moments_only`` (no matrix) the batches carry 64-bit column ids
        instead and any number of columns is accepted.
    """
    # Mutable-default normalization: an empty ignore_list means "ignore nothing".
    if ignore_list is None:
        ignore_list = []

    # Entry validation of caller-supplied arguments. These must survive
    # ``python -O`` (asserts do not), so they are explicit raises: pure type
    # checks -> TypeError, value/shape/length/positivity checks -> ValueError.
    if not (isinstance(file_list, (list, np.ndarray)) and file_list):
        raise ValueError("file_list must be a non-empty list")
    if not (isinstance(ref_shape, (list, np.ndarray, tuple)) and len(ref_shape) == 2):
        raise ValueError("ref_shape must be a list of length 2")
    if not (grid_valid_weight is None or isinstance(grid_valid_weight, np.ndarray)):
        raise TypeError("grid_valid_weight must be a numpy array")
    if not isinstance(apply_mask, bool):
        raise TypeError("apply_mask must be a boolean")
    if not isinstance(apply_weight, bool):
        raise TypeError("apply_weight must be a boolean")
    if window_edge not in ('partial', 'inside'):
        raise ValueError(f"window_edge={window_edge!r}: 'partial' or 'inside'")
    if not (isinstance(outlier_thresh, (int, float, type(None))) and (outlier_thresh is None or outlier_thresh > 0)):
        raise ValueError("outlier_thresh must be a positive number or None")
    if not (isinstance(max_workers, int) and max_workers > 0):
        raise ValueError("max_workers must be a positive integer")
    if min_observations is not None:
        if isinstance(min_observations, bool) or not isinstance(min_observations, (int, np.integer)) \
                or min_observations < 2:
            raise ValueError(f"min_observations={min_observations!r}: an integer >= 2 or None")
        if moments_only or reduce is not None:
            raise ValueError("min_observations: the coverage floor applies to the matrix build "
                             "(not moments_only or reduce)")
    if not isinstance(ignore_list, (list, np.ndarray)):
        raise TypeError("ignore_list must be a list or array of data quality flags to ignore")
    if not (isinstance(batch_size, int) and batch_size > 0):
        raise ValueError("batch_size must be a positive integer")
    if moments_only and reduce is not None:
        raise ValueError("give moments_only or reduce, not both")
    if matrix not in ('stored', 'compact'):
        raise ValueError(f"matrix={matrix!r}: 'stored' (the matrix's entries) or 'compact' (an observation table)")
    if functions not in ('computed', 'stored'):
        raise ValueError(f"functions={functions!r}: 'computed' (the model's functions evaluated at every pass) or "
                         "'stored' (their values kept with the observation table)")
    if functions == 'stored' and matrix != 'compact':
        raise ValueError("functions='stored' keeps the model's values with the observation table: it needs "
                         "matrix='compact'")
    if row_order not in ('frame', 'sky'):
        raise ValueError(f"row_order={row_order!r}: 'frame' (each frame's rows together) or 'sky' (the rows grouped by "
                         "ranges of reference pixels)")
    if row_order == 'sky' and matrix != 'compact':
        raise ValueError("row_order='sky' orders the observation table's rows: it needs matrix='compact'")
    if rhs_on_disk and (row_order != 'sky' or batch_spill_dir is None):
        raise ValueError("rhs_on_disk parks the right-hand side while the rows are regrouped: it needs row_order='sky' "
                         "and a batch_spill_dir to park it in")
    compact = matrix == 'compact' and not moments_only and reduce is None
    if compact:
        from .observations import require_numba
        require_numba()
        if oversample_factor != 1:
            raise ValueError("matrix='compact': the observation table keeps the frames' detector coordinates as "
                             "stored (oversample_factor=1); use matrix='stored'")

    # Normalize chunk_maps and per-map arguments to length-K lists.
    if chunk_maps is None:
        chunk_maps = []
    if not isinstance(chunk_maps, list):
        raise TypeError("chunk_maps must be a list")
    for cm in chunk_maps:
        if not isinstance(cm, np.ndarray):
            raise TypeError("every chunk_maps entry must be a numpy array")
    K = len(chunk_maps)
    if offset_min_observations is not None:
        if len(offset_min_observations) != K or any(
                n is not None and (isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2)
                for n in offset_min_observations):
            raise ValueError(f"offset_min_observations={offset_min_observations!r}: one entry per offset map ({K}), "
                             "each an integer >= 2 or None")
        if moments_only or reduce is not None:
            raise ValueError("offset_min_observations: the coverage floor applies to the matrix build "
                             "(not moments_only or reduce)")

    def _default(x, fill):
        return [fill] * K if x is None else x

    reg_weights = _default(reg_weights, 0.0)
    basis_list = _default(basis_list, None)
    adj_infos = _default(adj_infos, None)
    det_groups_list = _default(det_groups_list, None)

    # Adjacency tuples with all-empty arrays (e.g. NumCol=1 from
    # compute_column_adjacency) produce zero adjacency constraints anyway —
    # demote to None so the SHM packing below doesn't try to create a
    # zero-byte segment, which raises ValueError.
    adj_infos = [
        None if (adj is not None and all(np.asarray(a).size == 0 for a in adj)) else adj
        for adj in adj_infos
    ]
    for name, arr in (('reg_weights', reg_weights), ('adj_infos', adj_infos),
                      ('det_groups_list', det_groups_list), ('basis_list', basis_list)):
        if len(arr) != K:
            raise ValueError(f"{name} must have length {K} (got {len(arr)})")
    if damp_offset_maps is not None:
        if len(damp_offset_maps) != K:
            raise ValueError(f"damp_offset_maps must have length {K} "
                             f"(got {len(damp_offset_maps)})")
        if any(w < 0 for w in damp_offset_maps):
            raise ValueError("damp_offset_maps entries must be >= 0")
    group_adjacency_maps = list(group_adjacency_maps or [])
    for m in group_adjacency_maps:
        if not (isinstance(m, (int, np.integer)) and 0 <= m < K):
            raise ValueError(f"group_adjacency_maps entry {m!r} is not a map index in [0, {K})")
    if compact:
        if offset_regularization and any(rw > 0 and adj is not None and m not in group_adjacency_maps
                                         for m, (rw, adj) in enumerate(zip(reg_weights, adj_infos))):
            raise ValueError("matrix='compact': the observation table holds data rows only, not the per-frame "
                             "adjacency rows; use matrix='stored' or weight 0")

    ref_h, ref_w = ref_shape
    num_sky = ref_h * ref_w
    num_frames = len(file_list)

    # --- Sky model ---
    # J sky terms: the sky block is J * num_sky columns, one map per term. The
    # data row of observation i of reference pixel P carries one nnz per term,
    #
    #   data_i = w_i * Σ_j c_j(v_i) * S_j[P] + offsets,
    #
    # with c_j any function of the observation's data variables v_i (detector
    # maps, frame values, sky maps, stored layers, functions of those — see
    # selfcal.models.variables); a constant term has c = 1 (the J=1 identity
    # fast path in the worker).
    if sky_model is None:
        sky_model = SkyModel.continuum_only()
    num_sky_blocks = sky_model.n_blocks
    # --- Data variables ---
    # det_aux is positional; aux_keys names the entries (detector maps sampled
    # at every observation). Unnamed maps take the sky model's variable names
    # in order. `variables` adds every other source (per-frame values, sky
    # maps, stored layers, derived variables, frame functions) and more
    # detector maps, which join det_aux.
    from ..models.variables import BUILTIN_VARIABLES, VariableSet
    if variables is None:
        variables = VariableSet()
    if aux_keys is None:
        if det_aux is not None:
            # Unnamed maps are the sky model's variables in order; any beyond
            # those are unused by the model and get neutral names.
            names = list(sky_model.variables)
            aux_keys = [names[i] if i < len(names) else f'aux{i}' for i in range(len(det_aux))]
        else:
            aux_keys = []
    else:
        aux_keys = list(aux_keys)
        if det_aux is not None and len(aux_keys) != len(det_aux):
            raise ValueError(f"aux_keys {aux_keys} does not match the {len(det_aux)} det_aux maps")
    if variables.detector:
        clash = [k for k in variables.detector if k in aux_keys]
        if clash:
            raise ValueError(f"detector variables {clash} are given both in det_aux and in variables")
        det_aux = list(det_aux or []) + [np.asarray(variables.detector[k]) for k in variables.detector]
        aux_keys = aux_keys + list(variables.detector)
    if outlier_chunk_groups is not None:
        if outlier_group_edges is not None:
            raise ValueError("give outlier_group_edges or outlier_chunk_groups, not both")
        n0 = int(np.max(chunk_maps[0])) + 1
        if np.shape(outlier_chunk_groups) != (n0,):
            raise ValueError(f"outlier_chunk_groups has shape {np.shape(outlier_chunk_groups)}: one group per "
                             f"chunk of the first chunk map ({n0},)")
    if outlier_group_edges is not None and outlier_group_variable is None:
        raise ValueError("outlier_group_edges needs outlier_group_variable: the data variable the "
                         "grouped clip bins")
    available = set(aux_keys) | set(variables.names) | set(BUILTIN_VARIABLES)
    wanted = {'the sky terms': list(sky_model.required_variables)}
    for m, bm in enumerate(basis_list):
        if bm is not None:
            wanted[f'offset map {m}'] = list(bm.main_variables)
    if weight_function is not None:
        wanted['the observation weight'] = list(getattr(weight_function, 'main_variables', ()))
    if outlier_group_edges is not None:
        wanted['the grouped clip'] = [outlier_group_variable]
    for who, names in wanted.items():
        missing = [v for v in names if v not in available]
        if missing:
            raise ValueError(f"{who} read the data variables {missing}, which are not supplied "
                             f"(available: {sorted(available)})")
    for name, d in variables.derived.items():
        missing = [v for v in d.inputs if v not in available]
        if missing:
            raise ValueError(f"derived variable {name!r} reads {missing}, which are not supplied")
    for name, vals in variables.frame.items():
        if np.shape(vals) != (len(file_list),):
            raise ValueError(f"frame variable {name!r} has shape {np.shape(vals)}, expected "
                             f"({len(file_list)},) — one value per frame")
    for name, m_ in variables.sky.items():
        if tuple(np.shape(m_)) != tuple(ref_shape):
            raise ValueError(f"sky variable {name!r} has shape {np.shape(m_)}, expected the "
                             f"reference grid {tuple(ref_shape)}")
    if compact:
        # The table evaluates the model's functions again at every pass, from the observations' positions, the
        # detector maps, the frame values and the sky maps: what is read from the frame files is not available.
        stack = list(sky_model.required_variables) + [v for bm in basis_list if bm is not None for v in bm.variables]
        seen = set()
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            if v in variables.derived:
                stack.extend(variables.derived[v].inputs)
        unavailable = sorted(v for v in seen if v in ('value', 'flags') or v in variables.layers
                             or v in variables.frame_functions)
        if unavailable:
            raise ValueError(f"matrix='compact': the model's functions read {unavailable}, which the observation table "
                             "cannot evaluate again (the stored values, flag bits, layers and frame functions are read "
                             "from the frame files at the build); use matrix='stored'")
    if num_sky_blocks > 1:
        logger.info(f"Sky model: {num_sky_blocks} terms {sky_model.names}, {num_sky_blocks * num_sky} sky cols, "
                    f"damping {sky_model.damp_weights(damp_weight, damp_weight_line)}.")

    # --- Column layout (single source of truth: selfcal.core.layout.SystemLayout) ---
    # SystemLayout computes the per-map group mapping, col_bases, and the total column count. The
    # Calibrator builds the same layout from the same inputs (see
    # pipeline_wrapper.Calibrator.setup_lsqr) so the parent-side and parse-side
    # column arithmetic can never drift.
    any_det_groups = any(g is not None for g in det_groups_list)
    layout = SystemLayout.build(
        ref_shape, chunk_maps, num_sky_blocks=num_sky_blocks, num_frames=num_frames,
        det_groups_list=det_groups_list, basis_list=basis_list)
    frame_to_group_list = layout.frame_to_group_list
    num_offset_groups_list = layout.num_offset_groups_list
    num_chunks_list = layout.num_chunks_list
    col_bases = layout.col_bases
    total_cols = layout.total_cols
    check_columns(total_cols, num_sky_blocks, num_sky, wide=moments_only)
    col_dtype = column_dtype(total_cols)

    if any_det_groups:
        logger.info(f"Grouped offsets: {num_frames} frames -> groups {num_offset_groups_list}")

    common_params = {
        'chunk_maps': chunk_maps,
        'grid_valid_weight': grid_valid_weight,
        'apply_mask': apply_mask,
        'apply_weight': apply_weight,
        'ignore_list': ignore_list,
        'oversample_factor': oversample_factor,
        'valid_threshold': valid_threshold,
        'window_edge': window_edge,
        'outlier_thresh': outlier_thresh,
        'outlier_group_edges': outlier_group_edges,
        'outlier_chunk_groups': None if outlier_chunk_groups is None else np.asarray(outlier_chunk_groups,
                                                                                        dtype=np.int64),
        'num_chunks_list': num_chunks_list,
        'num_frames': num_frames,
        'ref_shape': ref_shape,
        'offset_regularization': offset_regularization,
        # Maps in group_adjacency_maps get their adjacency once per group in
        # the parent (grouped_adjacency_block), so the workers must not also
        # emit the per-frame copies.
        'reg_weight_list': [0.0 if m in group_adjacency_maps else rw
                            for m, rw in enumerate(reg_weights)],
        'adj_info_list': adj_infos,
        'postprocess_func': postprocess_func,
        'preprocess_func': preprocess_func,
        'frame_to_group_list': frame_to_group_list,
        'col_bases': col_bases,
        'num_sky_blocks': num_sky_blocks,
        'sky_components': sky_model.components,
        'fixed_sky': bool(fixed_sky),
        'aux_keys': aux_keys,
        'outlier_group_variable': outlier_group_variable,
        'basis_list': basis_list if any(b is not None for b in basis_list) else None,
        'weight_function': weight_function,
        # the stored values / flag bits are kept per frame only when a function reads them
        'keep_raw': any(v in ('value', 'flags') for names in wanted.values() for v in names)
                    or any(v in ('value', 'flags') for d in variables.derived.values() for v in d.inputs),
        'layer_names': tuple(variables.layers),
        'derived_variables': dict(variables.derived) or None,
        'frame_functions': dict(variables.frame_functions) or None,
        'col_dtype': col_dtype,
    }

    # Move large arrays to shared memory so forked processes can access them
    # without pickling. Each process reconstructs numpy views in the worker.
    shm_objects = []

    if K > 0:
        chunk_maps_meta = []
        for cm in chunk_maps:
            shm_cm = SharedMemory(create=True, size=cm.nbytes)
            np.ndarray(cm.shape, dtype=cm.dtype, buffer=shm_cm.buf)[:] = cm
            shm_objects.append(shm_cm)
            chunk_maps_meta.append((shm_cm.name, cm.shape, cm.dtype))
        common_params['chunk_maps_meta'] = chunk_maps_meta
        common_params['chunk_maps'] = None  # populated by worker from SHM

    if det_aux is not None:
        # Pack each detector-grid array into SHM. Workers reconstruct via
        # det_aux_metas. Mirrors the chunk_maps_meta pattern above. Used by
        # spectral-fit mode to expose BC_map (and optionally BW_map) at row
        # assembly time so the line-amplitude column coefficient can be
        # evaluated per sub-pixel.
        det_aux_metas = []
        for arr in det_aux:
            arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
            shm_da = SharedMemory(create=True, size=arr_f32.nbytes)
            np.ndarray(arr_f32.shape, dtype=arr_f32.dtype, buffer=shm_da.buf)[:] = arr_f32
            shm_objects.append(shm_da)
            det_aux_metas.append((shm_da.name, arr_f32.shape, arr_f32.dtype))
        common_params['det_aux_metas'] = det_aux_metas
        common_params['det_aux'] = None  # populated by worker from SHM

    if variables.sky:
        # Reference-grid variable maps, read at each observation's sky pixel.
        sky_var_metas = {}
        for vname, arr in variables.sky.items():
            arr_f = np.ascontiguousarray(arr, dtype=np.float32)
            shm_sv = SharedMemory(create=True, size=max(arr_f.nbytes, 1))
            np.ndarray(arr_f.shape, dtype=arr_f.dtype, buffer=shm_sv.buf)[:] = arr_f
            shm_objects.append(shm_sv)
            sky_var_metas[vname] = (shm_sv.name, arr_f.shape, arr_f.dtype)
        common_params['sky_var_metas'] = sky_var_metas

    if grid_valid_weight is not None:
        shm_gvw = SharedMemory(create=True, size=grid_valid_weight.nbytes)
        np.ndarray(grid_valid_weight.shape, dtype=grid_valid_weight.dtype, buffer=shm_gvw.buf)[:] = grid_valid_weight
        shm_objects.append(shm_gvw)
        common_params['gvw_shm_name'] = shm_gvw.name
        common_params['gvw_shape'] = grid_valid_weight.shape
        common_params['gvw_dtype'] = grid_valid_weight.dtype
        common_params['grid_valid_weight'] = None

    if any(a is not None for a in adj_infos):
        adj_metas = []
        for adj in adj_infos:
            if adj is None:
                adj_metas.append(None)
                continue
            per_map = []
            for arr in adj:
                shm = SharedMemory(create=True, size=arr.nbytes)
                np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)[:] = arr
                shm_objects.append(shm)
                per_map.append((shm.name, arr.shape, arr.dtype))
            adj_metas.append(per_map)
        common_params['adj_metas'] = adj_metas
        common_params['adj_info_list'] = None  # populated by worker from SHM

    all_individual_tasks = []
    frame_vars = {k: np.asarray(v) for k, v in variables.frame.items()}
    for index, reproj_file in enumerate(file_list):
        task_params = {'index': index, 'reproj_file': reproj_file}
        task_params.update(common_params)
        if frame_vars:
            task_params['frame_values'] = {k: v[index] for k, v in frame_vars.items()}
        all_individual_tasks.append(task_params)

    _spill_run_dir = None
    if batch_spill_dir is not None and reduce is None:       # reduce: no entries leave the workers
        os.makedirs(batch_spill_dir, exist_ok=True)
        _spill_run_dir = tempfile.mkdtemp(prefix='batch_spill_',
                                          dir=batch_spill_dir)
        logger.info(f"Batch COO spill -> {_spill_run_dir} (page-cache backed).")

    batched_tasks = []
    for i in range(0, len(all_individual_tasks), batch_size):
        batch = {'sub_tasks': all_individual_tasks[i : i + batch_size],
                 'batch_id': i // batch_size,
                 'spill_dir': _spill_run_dir}
        if reduce is not None:
            batch['reduce'] = reduce
        if compact:
            batch['observation_table'] = True
            batch['sky_rhs_moments'] = bool(sky_rhs_moments)
        batched_tasks.append(batch)

    logger.info(f"Processing {len(all_individual_tasks)} items in {len(batched_tasks)} batches...")

    def _constraint_blocks(pixel_counts):
        """The global constraint blocks (as dicts, in emission order), given the collated entry
        counts per column (``pixel_counts``). Shared by the matrix build and ``reduce``."""
        num_sky_eff = num_sky_blocks * num_sky
        sky_pixel_counts = pixel_counts[:num_sky]                       # continuum coverage
        offset_pixel_counts = pixel_counts[num_sky_eff:]

        # Global constraint blocks (see selfcal.constraint_builders). Emission order
        # is load-bearing for the CSR scatter: grouped adjacency (group_adjacency_maps)
        # -> sky damping (continuum, then line blocks) -> offset damping.
        constraint_blocks = []

        # --- Grouped adjacency (maps in group_adjacency_maps) ---
        # Same conditions as the worker-side per-frame rows it replaces.
        if offset_regularization:
            for m in group_adjacency_maps:
                if reg_weights[m] <= 0 or adj_infos[m] is None:
                    continue
                blk = grouped_adjacency_block(m, adj_infos[m], reg_weights[m],
                                              num_chunks_list[m], frame_to_group_list[m],
                                              col_bases)
                logger.info(f"Grouped adjacency for map {m}: {blk.num_rows} rows "
                            f"(one copy per group, weight x sqrt(k))")
                constraint_blocks.append(blk.as_dict())

        # --- Coverage-weighted sky damping, one block per sky term ---
        # Each term is damped by its own ``damp_weight`` when it sets one, else by
        # ``damp_weight`` (first term) / ``damp_weight_line`` (the others) — the
        # rule of SkyModel.damp_weights, shared with the closed-form sky solve.
        if weighted_damping and not fixed_sky:          # a fixed sky has no unknowns to damp
            for j, w_j in enumerate(sky_model.damp_weights(damp_weight, damp_weight_line)):
                if w_j <= 0:
                    continue
                comp = sky_model.components[j]
                logger.info(f"Applying Coverage-Weighted Damping ({comp.name}, damp={w_j})...")
                counts_j = sky_pixel_counts if j == 0 else pixel_counts[j * num_sky:(j + 1) * num_sky]
                blk = sky_damping_block(j, w_j, counts_j, num_sky)
                if blk is not None:
                    constraint_blocks.append(blk.as_dict())

        # --- Coverage-weighted offset damping ---
        if damp_offset_maps is not None:
            for m, w_m in enumerate(damp_offset_maps):
                if w_m <= 0:
                    continue
                b0 = col_bases[m] - num_sky_eff
                b1 = col_bases[m + 1] - num_sky_eff
                logger.info(f"Applying Coverage-Weighted Offset Damping to map {m} "
                            f"(weight={w_m}, {b1 - b0} columns)...")
                blk = offset_damping_block(w_m, offset_pixel_counts[b0:b1], col_bases[m])
                if blk is not None:
                    constraint_blocks.append(blk.as_dict())


        # --- User priors (any linear rows on the unknowns), after the built-ins ---
        if priors:
            from .constraint_builders import SystemInfo, as_constraint_block
            info = SystemInfo(layout=layout, pixel_counts=pixel_counts, sky_names=tuple(sky_model.names))
            for i, prior in enumerate(priors):
                blk = as_constraint_block(prior(info), total_cols, name=getattr(prior, 'name', f'prior {i}'))
                if blk is None:
                    continue
                logger.info(f"Applying prior {getattr(prior, 'name', i)}: {blk.num_rows} rows")
                constraint_blocks.append(blk.as_dict())
        return constraint_blocks

    if reduce is not None:
        return _setup_reduced(batched_tasks, max_workers=max_workers, total_cols=total_cols,
                              num_frames=num_frames, shm_objects=shm_objects,
                              constraint_blocks=_constraint_blocks)
    if compact:
        if K:
            det_shape = chunk_maps[0].shape
        elif grid_valid_weight is not None:
            det_shape = grid_valid_weight.shape
        else:
            det_shape = np.shape(det_aux[0]) if det_aux else (0, 0)
        expansion = dict(ref_shape=ref_shape, sky_components=sky_model.components, sky_entries=not fixed_sky,
                         chunk_maps=chunk_maps, det_shape=det_shape, bases=basis_list, aux_keys=aux_keys,
                         aux_maps=[np.ascontiguousarray(a, dtype=np.float32) for a in (det_aux or [])],
                         frame_values=frame_vars, sky_variables=variables.sky, derived=variables.derived,
                         col_bases=col_bases, num_chunks_list=num_chunks_list,
                         frame_to_group_list=frame_to_group_list)
        return _setup_table(batched_tasks, max_workers=max_workers, shm_objects=shm_objects, layout=layout,
                            num_sky=num_sky, num_sky_blocks=num_sky_blocks, sky_rhs_moments=sky_rhs_moments,
                            constraint_blocks=_constraint_blocks, min_observations=min_observations,
                            offset_min_observations=offset_min_observations, expansion=expansion, functions=functions,
                            row_order=row_order, rhs_dir=batch_spill_dir if rhs_on_disk else None)

    # Per-batch streaming accumulators for pixel_counts and pixel_fisher.
    # Allocated up front and accumulated batch-by-batch as worker results
    # arrive, so no full-nnz temporary is ever materialized (a post-loop
    # bincount would need a full-nnz float64 squared-data temp — 8 B per
    # matrix entry, i.e. tens of GB once nnz reaches several 1e9).
    pixel_counts = np.zeros(total_cols, dtype=np.int64)
    pixel_fisher = np.zeros(total_cols, dtype=np.float64)
    pixel_rhs = (np.zeros((num_sky_blocks + 1) * num_sky, dtype=np.float64)
                 if sky_rhs_moments else None)
    # Per-pixel sky-block cross moments Σ a_i·a_j per pair (i, j), i < j
    # (a_0 = w for the continuum, a_j = w·coeff_j for spectral blocks).
    # Together with pixel_fisher's per-block diagonals these give the per-pixel
    # J x J normal-matrix block, whose LAST-block Schur complement is the true
    # line SEPARABILITY I_P — which line-Fisher (a magnitude, not a diversity,
    # metric) cannot measure. Accumulated for multi-block sky models; computed
    # batch-streaming from the A triplets, so it never touches the workers or
    # the A/b bytes. Returned as a bare (num_sky,) array for the 2-block case
    # (pair (0,1)), a {(i,j): array} dict for J >= 3.
    if num_sky_blocks >= 2:
        _cross_pairs = [(i, j) for i in range(num_sky_blocks)
                        for j in range(i + 1, num_sky_blocks)]
        pixel_cross = {p: np.zeros(num_sky, dtype=np.float64) for p in _cross_pairs}
    else:
        pixel_cross = None

    # ----------------------------------------------------------------
    # Collation: the workers' results, batch by batch.
    #
    # We retain each batch's (rows, cols, data, b) so the data-row placement can scatter
    # them directly into the final CSR buffers in batch-id order. Per-batch
    # we also accumulate row_nnz_per_batch[batch_id] = bincount(local_rows)
    # so the CSR indptr can be built without re-touching every batch's row
    # array. pixel_counts / pixel_fisher / pixel_cross are accumulated
    # batch-streaming as each result arrives (allocation and rationale above).
    # ----------------------------------------------------------------
    batch_results = [None] * len(batched_tasks)
    row_nnz_per_batch = [None] * len(batched_tasks)

    # Partitioned storage (ColSplitCSR): when the spill path is active, the
    # placement runs in worker processes and the solve wants T column ranges
    # (SELFCAL_RMATVEC_SPLIT), the CSR is emitted directly as storage
    # blocks x column ranges — the layout the bit-equal parallel SpMV
    # consumes — so no solve-time partition build is needed. T defaults to 1
    # (one range: block-major storage with one int32 indptr per block, the
    # same bytes per row as a BlockCSR); more ranges only serve the
    # byte-exact verification kernel. Ranges are cut in the FULL column
    # space here (compaction is decided only after the collation); the compaction
    # map is monotone, so each full-space range maps onto one contiguous
    # compact range. The collation counts each batch's entries PER RANGE (T
    # integers per batch, order-free) — the per-row layout comes out of the
    # placement kernel itself. The row layout may lower T (memory gate) by merging
    # adjacent ranges, whose cuts are a subset of these.
    try:
        _split_T_req = max(1, int(os.environ.get('SELFCAL_RMATVEC_SPLIT', '1')))
    except ValueError:
        _split_T_req = 1
    _scatter_workers = int(os.environ.get('SELFCAL_SCATTER_WORKERS',
                                          min(8, max_workers)))
    _want_split = _spill_run_dir is not None and _scatter_workers > 1
    _full_cuts = (np.linspace(0, total_cols, _split_T_req + 1, dtype=np.int64)
                  if _want_split else None)
    range_nnz_per_batch = [None] * len(batched_tasks) if _want_split else None

    # ----------------------------------------------------------------
    # Collation families. The per-batch accumulations are the dominant
    # SERIAL cost of assembly (~1000 s at a 1k-frame tile once the workers
    # finish). The accumulator families (counts+row_nnz | fisher | cross |
    # rhs) write DISJOINT accumulators and only read the batch arrays, so
    # each family runs in its own thread consuming an ordered queue fed in
    # as_completed order: every family's f64 `+=` chain sees exactly the
    # batch sequence (the order-sensitive part), families never interact,
    # and np.bincount releases the GIL. Each batch is added over the columns
    # it touches (_bincount_pieces / _add_pieces), not through full-length
    # arrays: per batch the cost follows the batch's span of the field, and
    # the accumulators get the same bytes.
    # ----------------------------------------------------------------
    import queue as _queue

    # counts and fisher: the expensive per-batch part (the bincount, and
    # for fisher the f64 weights) is a pure function, so it runs in a small
    # per-family pool while a fold thread applies '+=' strictly in arrival
    # order through a bounded queue (backpressure caps in-flight partials
    # at 2 batches). The counts fold order is irrelevant anyway (integers,
    # exact); fisher's f64 chain keeps its exact order.
    _counts_ex = ThreadPoolExecutor(max_workers=2)
    _fisher_ex = ThreadPoolExecutor(max_workers=2)
    _counts_fold_q = None   # created with the family threads below
    _fisher_fold_q = None

    # Each batch's sums are added over the columns it touches, one piece per sky block and one for the offsets
    # (_bincount_pieces): the same bytes as a full-length bincount over the column space, at the cost of the batch's
    # own span of it.
    _col_edges = [j * num_sky for j in range(num_sky_blocks + 1)]
    if total_cols > _col_edges[-1]:
        _col_edges.append(total_cols)

    def _counts_work(batch_id, result, _b_rows, _b_cols):
        _cnt = _bincount_pieces(_b_cols, edges=_col_edges)
        if _want_split:
            # Per-range entry totals for the partitioned layout: the number of
            # entries this batch spilled into each range of the cuts.
            range_nnz_per_batch[batch_id] = np.bincount(
                _range_ids(_b_cols, _full_cuts), minlength=len(_full_cuts) - 1).astype(np.int64)
        # Per-batch row nnz over LOCAL row ids (0..num_rows-1). We
        # add the global row offsets later (batch_row_starts, cumulative across
        # batches). Keeping this batch-local is what lets the placement
        # stream-scatter without revisiting all batches twice.
        row_nnz_per_batch[batch_id] = np.bincount(
            _b_rows, minlength=result['num_rows']
        ).astype(np.int32, copy=False)
        return _cnt

    def _acc_counts(batch_id, result, _b_rows, _b_cols, _b_data, _b_b):
        _counts_fold_q.put(_counts_ex.submit(_counts_work, batch_id, result,
                                             _b_rows, _b_cols))

    def _fisher_work(_b_cols, _b_data):
        return _bincount_pieces(_b_cols, _b_data.astype(np.float64) ** 2, _col_edges)

    def _acc_fisher(batch_id, result, _b_rows, _b_cols, _b_data, _b_b):
        _fisher_fold_q.put(_fisher_ex.submit(_fisher_work, _b_cols, _b_data))

    # The cross moments are the collation's critical path (J(J-1)/2 pair
    # chains, ~10 at J=5). The per-batch prep (block masks + row-value
    # scatter) is computed ONCE by a prep stage and fanned out to a few
    # pair-GROUP threads through bounded queues: every pair keeps its own
    # '+=' chain in arrival order (prep preserves it, each group queue
    # preserves it), groups own disjoint pairs, and the shared prep arrays
    # are only read — so the bytes cannot change. Queue bound 2 caps the
    # in-flight masks+rowvals at ~2 batches.
    _cross_group_qs = []
    _cross_groups = []
    if pixel_cross is not None:
        _n_grp = min(5, len(_cross_pairs))
        _cross_groups = [list(_cross_pairs[g::_n_grp]) for g in range(_n_grp)]
        _cross_group_qs = [_queue.Queue(maxsize=2) for _ in _cross_groups]

    _cross_prep_ex = ThreadPoolExecutor(max_workers=max(1, num_sky_blocks))

    def _acc_cross(batch_id, result, _b_rows, _b_cols, _b_data, _b_b):
        # Pair each data row's block-i entry with its block-j entry
        # through the shared local row id -> Σ a_i·a_j per pixel.
        # Every data row has exactly one entry per sky block (the
        # J-interleave in assembly), so a per-row scatter of block
        # i's values indexes cleanly from block j's entries. Each block's
        # mask/rowval is independent -> inner threads (pure per block).
        def _one(jj):
            m = (_b_cols >= jj * num_sky) & (_b_cols < (jj + 1) * num_sky)
            v = np.zeros(result['num_rows'], dtype=np.float64)
            v[_b_rows[m]] = _b_data[m]
            return m, v
        pairs = list(_cross_prep_ex.map(_one, range(num_sky_blocks)))
        _masks = [pr[0] for pr in pairs]
        _rowvals = [pr[1] for pr in pairs]
        for _gq in _cross_group_qs:
            _gq.put((_masks, _rowvals, _b_rows, _b_cols, _b_data))

    def _acc_cross_group(pairs, item):
        _masks, _rowvals, _b_rows, _b_cols, _b_data = item
        for (ii, jj) in pairs:
            _m_j = _masks[jj]
            _add_pieces(pixel_cross[(ii, jj)], _bincount_pieces(
                _b_cols[_m_j] - jj * num_sky,
                weights=_b_data[_m_j].astype(np.float64)
                        * _rowvals[ii][_b_rows[_m_j]],
            ))

    def _acc_rhs(batch_id, result, _b_rows, _b_cols, _b_data, _b_b):
        # RHS moments: pair each sky entry (w*G_j) with its row's
        # b (= w*v) -> Σ w² G_j v per pixel, per block.
        _rowb = np.asarray(_b_b, dtype=np.float64)[_b_rows]
        _sky = _b_cols < num_sky_blocks * num_sky
        _blocks = pixel_rhs[:num_sky_blocks * num_sky]
        _add_pieces(_blocks, _bincount_pieces(
            _b_cols[_sky],
            weights=_b_data[_sky].astype(np.float64) * _rowb[_sky],
            edges=_col_edges[:num_sky_blocks + 1],
        ))
        # Σ (w v)² per pixel, after the blocks: each observation by its entry in the first sky term
        _first = _b_cols < num_sky
        _squares = pixel_rhs[num_sky_blocks * num_sky:]
        _add_pieces(_squares, _bincount_pieces(_b_cols[_first], weights=_rowb[_first] ** 2))

    _families = [_acc_counts, _acc_fisher]
    if pixel_cross is not None:
        _families.append(_acc_cross)
    if pixel_rhs is not None:
        _families.append(_acc_rhs)
    _fam_qs = [_queue.Queue() for _ in _families]
    _fam_err = []

    def _fam_loop(fn, q):
        while True:
            item = q.get()
            if item is None:
                return
            try:
                fn(*item)
            except BaseException as e:   # surfaced after the join
                _fam_err.append(e)
                return

    _counts_fold_q = _queue.Queue(maxsize=2)
    _fisher_fold_q = _queue.Queue(maxsize=2)

    def _fold_loop(q, apply_fn):
        while True:
            fut = q.get()
            if fut is None:
                return
            try:
                apply_fn(fut.result())
            except BaseException as e:   # surfaced after the join
                _fam_err.append(e)
                while q.get() is not None:   # bounded queue: keep draining
                    pass
                return

    _fold_threads = [
        threading.Thread(target=_fold_loop,
                         args=(_counts_fold_q,
                               lambda r: _add_pieces(pixel_counts, r)),
                         name='collate-counts-fold', daemon=True),
        threading.Thread(target=_fold_loop,
                         args=(_fisher_fold_q,
                               lambda r: _add_pieces(pixel_fisher, r)),
                         name='collate-fisher-fold', daemon=True),
    ]

    _fam_threads = [threading.Thread(target=_fam_loop, args=(fn, q),
                                     name=f'collate-{fn.__name__}', daemon=True)
                    for fn, q in zip(_families, _fam_qs)]
    _fam_threads += _fold_threads

    def _cross_group_loop(pairs, q):
        while True:
            item = q.get()
            if item is None:
                return
            try:
                _acc_cross_group(pairs, item)
            except BaseException as e:   # surfaced after the join
                _fam_err.append(e)
                # Keep draining: the queue is BOUNDED, so stopping here
                # would leave the prep stage blocked on a full queue.
                while q.get() is not None:
                    pass
                return

    _cross_threads = [threading.Thread(target=_cross_group_loop, args=(g, q),
                                       name=f'collate-cross-g{i}', daemon=True)
                      for i, (g, q) in enumerate(zip(_cross_groups,
                                                     _cross_group_qs))]
    for _t in _fam_threads + _cross_threads:
        _t.start()

    try:
        with ProcessPoolExecutor(max_workers=max_workers,
                                 mp_context=worker_pool_context()) as executor:
            futures = {executor.submit(_prep_lsqr_batch_worker, batch): i
                       for i, batch in enumerate(batched_tasks)}
            # Batches are handed to the collate threads in BATCH-ID order, not
            # completion order: the per-pixel float64 moment sums (Fisher,
            # cross, RHS) would otherwise round differently whenever the pool
            # finishes batches in a different order -> the coverage / Fisher /
            # separability maps were not byte-reproducible run to run on a
            # busy box. A small reorder buffer parks early finishers until
            # their predecessors arrive (the CSR placement is by batch id and
            # was already order-independent).
            _reorder, _next_id = {}, 0
            for future in tqdm(as_completed(futures), total=len(futures), desc="Building A, b matrix",
                               disable=not _state.progress_enabled):
                batch_id = futures[future]
                result = future.result()
                if result is None:
                    _reorder[batch_id] = None
                    while _next_id in _reorder:
                        _item = _reorder.pop(_next_id)
                        _next_id += 1
                        if _item is not None:
                            for _q in _fam_qs:
                                _q.put(_item)
                    continue
                shm_infos = result['shm']
                if 'files' in result:
                    # Spill path: bulk arrays live in files; read-only
                    # memmaps expose identical bytes through page cache.
                    fr, fc, fd = result['files']
                    batch_results[batch_id] = {
                        'rows': np.memmap(fr, dtype=np.int32, mode='r'),
                        'cols': np.memmap(fc, dtype=col_dtype, mode='r'),
                        'data': np.memmap(fd, dtype=np.float32, mode='r'),
                        'b':    _read_shm(shm_infos[0]),
                        'num_rows': result['num_rows'],
                        'files': result['files'],
                    }
                else:
                    batch_results[batch_id] = {
                        'rows': _read_shm(shm_infos[0]),     # local int32 row ids
                        'cols': _read_shm(shm_infos[1]),
                        'data': _read_shm(shm_infos[2]),
                        'b':    _read_shm(shm_infos[3]),
                        'num_rows': result['num_rows'],
                    }
                _br = batch_results[batch_id]
                _reorder[batch_id] = (batch_id, result, _br['rows'], _br['cols'],
                                      _br['data'], _br['b'])
                while _next_id in _reorder:
                    _item = _reorder.pop(_next_id)
                    _next_id += 1
                    if _item is not None:
                        for _q in _fam_qs:
                            _q.put(_item)
        assert not _reorder, "assembly reorder buffer not drained"
        for _q in _fam_qs:
            _q.put(None)
        for _t in _fam_threads:
            if not _t.name.endswith('-fold'):
                _t.join()
        # enqueuer families are done -> close the downstream stages
        _counts_fold_q.put(None)
        _fisher_fold_q.put(None)
        for _q in _cross_group_qs:
            _q.put(None)
        for _t in _fam_threads:
            if _t.name.endswith('-fold'):
                _t.join()
        for _t in _cross_threads:
            _t.join()
        _counts_ex.shutdown(wait=False)
        _fisher_ex.shutdown(wait=False)
        _cross_prep_ex.shutdown(wait=False)
        if _fam_err:
            raise _fam_err[0]
    finally:
        for shm in shm_objects:
            shm.close()
            shm.unlink()
    # Release the collate loop's leftovers: the last batch's per-block masks
    # (~5 bytes per entry), row-value scratch and the memmap names that would
    # otherwise pin the last spill files, all the way through the CSR build.
    _b_cols = _b_data = _b_rows = None
    _masks = _rowvals = _rowb = _v = _m_j = _sky = result = None

    # ----------------------------------------------------------------
    # Coverage floor (min_observations, offset_min_observations): the sky
    # pixels, and the offsets of a map with a floor, that the collated counts
    # show observed fewer times than their floor leave the solve. Their rows
    # are zeroed at the data-row placement below (values; the right-hand side
    # after it); their columns keep their slots without data and read as
    # uncovered from here on (the constraint builders, the outputs).
    # ----------------------------------------------------------------
    drop_cols = _floor_columns(pixel_counts, pixel_fisher, pixel_rhs, pixel_cross, num_sky=num_sky,
                               num_sky_blocks=num_sky_blocks, col_bases=col_bases, total_cols=total_cols,
                               min_observations=min_observations, offset_min_observations=offset_min_observations)
    # With a floor, the offsets' entry counts over the rows the solve keeps (SetupResult.offset_counts_solved): the
    # collated counts, those of the floor's own offset columns zeroed above, less the entries of the rows the
    # data-row placement zeroes (_floor_batch counts them per offset column from the first offset column on).
    _first_off = int(col_bases[0])
    _off_solved = (np.array(pixel_counts[_first_off:], dtype=np.int64)
                   if min_observations is not None or offset_min_observations is not None else None)
    _first_off_floor = _first_off if (_off_solved is not None and drop_cols is not None) else None

    if moments_only:
        # The pixel state, accumulated by the collation, is all the caller reads: no matrix is
        # built and the batches' entries are dropped.
        any_kept = False
        for r in batch_results:
            if r is None:
                continue
            any_kept = True
            for _p in r.get('files', ()):
                try:
                    os.remove(_p)
                except OSError:
                    pass
        batch_results = None
        if _spill_run_dir is not None:
            shutil.rmtree(_spill_run_dir, ignore_errors=True)
        if not any_kept:
            logger.warning("No valid data found in any subframe.")
            return None, None
        if pixel_cross is not None and num_sky_blocks == 2:
            pixel_cross = pixel_cross[(0, 1)]
        return SetupResult(A=None, b=None, pixel_counts=pixel_counts, pixel_fisher=pixel_fisher,
                           pixel_cross=pixel_cross, pixel_rhs=pixel_rhs)

    # ----------------------------------------------------------------
    # Row offsets: per-batch row offsets, total_rows_data, and the
    # data-row half of row_nnz.
    # ----------------------------------------------------------------
    batch_row_starts = [0] * len(batched_tasks)
    total_rows_data = 0
    any_kept = False
    for batch_id in range(len(batched_tasks)):
        batch_row_starts[batch_id] = total_rows_data
        r = batch_results[batch_id]
        if r is None:
            continue
        any_kept = True
        total_rows_data += r['num_rows']

    if not any_kept:
        logger.warning("No valid data found in any subframe.")
        return None, None

    # Ensure Python int to avoid numpy int32 overflow on big runs.
    total_rows_data = int(total_rows_data)

    # ----------------------------------------------------------------
    # Constraint blocks: build them (rows-local-to-block, cols, data,
    # b). We assemble them up front so we can pre-count their per-row nnz,
    # finalize total_rows, and allocate the CSR buffers once.
    # ----------------------------------------------------------------
    constraint_blocks = _constraint_blocks(pixel_counts)

    # ----------------------------------------------------------------
    # Row totals: finalize total_rows + build row_nnz over the entire row
    # space (data rows first, then each constraint block).
    # ----------------------------------------------------------------
    constraint_row_total = sum(blk['num_rows'] for blk in constraint_blocks)
    total_rows = total_rows_data + constraint_row_total

    row_nnz = np.empty(total_rows, dtype=np.int32)
    # Data-row half: concat per-batch row_nnz in batch-id order. None entries
    # contribute zero rows so they simply don't appear.
    cursor = 0
    for batch_id in range(len(batched_tasks)):
        rn = row_nnz_per_batch[batch_id]
        if rn is None:
            continue
        row_nnz[cursor:cursor + rn.size] = rn
        cursor += rn.size
    assert cursor == total_rows_data, (cursor, total_rows_data)
    # Constraint-row half: each block's nnz_per_row (one value, or one per row).
    for blk in constraint_blocks:
        row_nnz[cursor:cursor + blk['num_rows']] = blk['nnz_per_row']
        cursor += blk['num_rows']
    assert cursor == total_rows
    # Free per-batch row_nnz; no longer needed.
    row_nnz_per_batch = None

    # Per-range entry totals of the constraint blocks (partitioned storage
    # only), from their full-space column ids — same shape as the per-batch
    # totals the collation accumulated.
    range_nnz_per_cblock = None
    if _want_split:
        range_nnz_per_cblock = [
            np.bincount(_range_ids(np.asarray(blk['cols']), _full_cuts),
                        minlength=_split_T_req).astype(np.int64)
            for blk in constraint_blocks]

    # ----------------------------------------------------------------
    # Right-hand side: build full_b (vector of right-hand-sides). Concatenated in
    # the same order as the row scatter: per-batch b in batch-id order,
    # then each constraint block's b.
    # ----------------------------------------------------------------
    b_pieces = []
    for batch_id in range(len(batched_tasks)):
        r = batch_results[batch_id]
        if r is None:
            continue
        b_pieces.append(r['b'])
    for blk in constraint_blocks:
        b_pieces.append(blk['b'])
    # Emit float32 b when EVERY value is exactly float32-representable
    # (data-row b is a product of f32s; f64-ness normally enters only via
    # constraint-block zeros / mean-offset targets). Consumers restore the
    # old bit-exact arithmetic by upcasting where f64 mattered:
    # compute_x0_* upcast b before their products, and apply_lsqr upcasts
    # back to f64 for use_float32=False solves. Any non-representable
    # value (e.g. arbitrary mean-offset targets) falls back to f64.
    _can_f32 = all(
        (p.dtype == np.float32
         or p.size == 0
         or np.array_equal(p, p.astype(np.float32).astype(np.float64)))
        for p in b_pieces)
    if b_pieces and _can_f32:
        full_b = np.concatenate(
            [p.astype(np.float32, copy=False) for p in b_pieces])
    elif b_pieces:
        full_b = np.concatenate(b_pieces)
    else:
        full_b = np.zeros(0, dtype=np.float64)
    # Drop per-batch b refs so the streaming scatter loop holds the
    # smallest possible footprint.
    for batch_id in range(len(batched_tasks)):
        r = batch_results[batch_id]
        if r is not None:
            r['b'] = None
    del b_pieces
    for blk in constraint_blocks:
        blk['b'] = None

    # ----------------------------------------------------------------
    # Parallel-placement decision (data-row placement): spill batches are placed by
    # worker processes into disjoint entry spans; the arrays they need
    # (csr_data/csr_indices and, for partitioned storage, ip_all to write;
    # indptr/col_map to read) live in memfd-backed SharedBuffers handed to
    # them explicitly — nothing is inherited by fork, so the pool can use
    # the fork-safe forkserver context (see selfcal.core.shmbuf).
    # SELFCAL_SCATTER_WORKERS=0|1 forces the serial path (plain arrays,
    # byte-identical: placement is pure data movement).
    # ----------------------------------------------------------------
    _file_batches = [(batch_row_starts[i], r['num_rows'], r['files'])
                     for i, r in enumerate(batch_results)
                     if r is not None and 'files' in r]
    _par_scatter = _scatter_workers > 1 and len(_file_batches) > 1
    _shared = {}          # name -> SharedBuffer (parallel scatter only)

    def _shared_alloc(name, n, dtype, zero=False):
        if _par_scatter:
            _shared[name] = SharedBuffer(n, dtype, name)
            arr = _shared[name].array      # memfd pages start zeroed
            return arr
        return np.zeros(n, dtype=dtype) if zero else np.empty(n, dtype=dtype)

    # ----------------------------------------------------------------
    # Row layout: total_nnz, then the CSR row layout. The unified path builds
    # the int64 global indptr; the partitioned path builds a storage-block
    # table instead (one block per spill batch, then one per constraint
    # block) and never materialises a global indptr at all.
    # ----------------------------------------------------------------
    total_nnz = int(row_nnz.sum(dtype=np.int64))
    _block_thr = int(os.environ.get('SELFCAL_BLOCK_NNZ', 2**31))
    # Partitioned storage engages in the BlockCSR regime only (smaller runs
    # keep the unified csr_matrix path byte-for-byte).
    _partitioned = bool(_par_scatter and _want_split and total_nnz >= _block_thr
                        and all(r is None or r['num_rows'] == 0 or 'files' in r
                                for r in batch_results))
    if _partitioned:
        # T column ranges hold one int32 indptr per range instead of one per
        # block: (T - 1) x 4 B/row of extra permanent storage. The gate
        # halves T — merging adjacent ranges, whose cuts are a subset of the
        # finer ones — until that extra fits SELFCAL_SPLIT_EXTRA_GB, so a
        # big tile trades ranges for memory instead of raising its peak.
        _split_T = _split_T_req
        _extra_gate = float(os.environ.get('SELFCAL_SPLIT_EXTRA_GB', '24')) * 1e9
        while _split_T > 1 and (_split_T - 1) * 4.0 * total_rows > _extra_gate:
            _split_T = _split_T // 2 if _split_T % 2 == 0 else 1
        if _split_T < _split_T_req:
            logger.info(
                f"Partitioned storage: {_split_T_req} column ranges would add "
                f"{(_split_T_req - 1) * 4.0 * total_rows / 1e9:.1f} GB of per-range "
                f"indptr (gate {_extra_gate / 1e9:.0f} GB, SELFCAL_SPLIT_EXTRA_GB); "
                f"using {_split_T}.")
    if _partitioned:
        _step = _split_T_req // _split_T
        _full_cuts_T = np.ascontiguousarray(_full_cuts[::_step])
        assert _full_cuts_T.size == _split_T + 1 and _full_cuts_T[-1] == total_cols

        def _merge_ranges(tot):
            return tot.reshape(_split_T, _step).sum(axis=1)

        # Storage-block table: one block per spill batch (batch-id order,
        # i.e. the data-row order), then one per constraint block. Each
        # block's pieces carry int32 indptrs, so a block must stay under
        # 2**31 entries.
        _blk_rows, _blk_rnnz, _blk_src = [], [], []
        for _bi, _r in enumerate(batch_results):
            if _r is None or _r['num_rows'] == 0:
                continue
            _blk_rows.append(int(_r['num_rows']))
            _blk_rnnz.append(_merge_ranges(range_nnz_per_batch[_bi]))
            _blk_src.append(_bi)
        for _ci, blk in enumerate(constraint_blocks):
            _blk_rows.append(int(blk['num_rows']))
            _blk_rnnz.append(_merge_ranges(range_nnz_per_cblock[_ci]))
            _blk_src.append(None)
        _blk_nnz = [int(rn.sum()) for rn in _blk_rnnz]
        if _blk_nnz and max(_blk_nnz) >= 2**31:
            logger.warning("Partitioned storage disabled: a storage block holds "
                           f"{max(_blk_nnz)} entries (int32 piece-indptr limit).")
            _partitioned = False
    range_nnz_per_batch = None
    range_nnz_per_cblock = None
    if _partitioned:
        _nb = len(_blk_rows)
        _row_bounds = np.zeros(_nb + 1, dtype=np.int64)
        np.cumsum(_blk_rows, out=_row_bounds[1:])
        assert int(_row_bounds[-1]) == total_rows, (int(_row_bounds[-1]), total_rows)
        assert sum(_blk_nnz) == total_nnz, (sum(_blk_nnz), total_nnz)
        _blk_start = np.zeros(_nb + 1, dtype=np.int64)
        np.cumsum(_blk_nnz, out=_blk_start[1:])
        _base = np.zeros((_nb, _split_T + 1), dtype=np.int64)   # entry offset of piece (b, t)
        for _b in range(_nb):
            np.cumsum(_blk_rnnz[_b], out=_base[_b, 1:])
            _base[_b, :] += _blk_start[_b]
        _ip_off = np.zeros(_nb + 1, dtype=np.int64)             # piece-indptr offsets
        np.cumsum([_split_T * (r + 1) for r in _blk_rows], out=_ip_off[1:])
        indptr = None
    else:
        indptr = _shared_alloc('indptr', total_rows + 1, np.int64, zero=True)
        np.cumsum(row_nnz, out=indptr[1:])
        assert int(indptr[-1]) == total_nnz
    # row_nnz is not needed past here: the unified path scatters through
    # indptr, the partitioned one through the per-block layout above.
    del row_nnz

    # ----------------------------------------------------------------
    # Early column compaction: every "active" column (pixel_counts > 0) is
    # compacted now, so the solve runs in the active column space and
    # apply_lsqr skips its full-nnz col_map gather: at a 1k-frame tile that is
    # 38 M columns instead of 803 M, which removes ~17 GB of n-space vectors
    # and is what makes the row-split transpose product's private buffers
    # affordable. The compact solve is not byte-identical to the uncompacted
    # one (n-space reductions regroup; ~5e-6 relative in the maps).
    # ----------------------------------------------------------------
    # Some runs still need the uncompacted path: constraint rows (damping,
    # priors) register coverage via the data rows, so columns they touch
    # normally have pixel_counts > 0, but a constraint row pointing at an
    # otherwise-uncovered column would still need its slot: when one does,
    # the compaction is left to apply_lsqr.
    active_mask, col_map, n_active = _compaction(pixel_counts, drop_cols, constraint_blocks, total_cols,
                                                 _shared_alloc)
    compaction_active = active_mask is not None

    if _partitioned:
        # Compact-space cuts: the compaction map is monotone, so the number of
        # active columns below each full-space cut is the compact cut.
        if compaction_active:
            _cuts_c = np.array([int(np.count_nonzero(active_mask[:int(c)]))
                                for c in _full_cuts_T], dtype=np.int64)
        else:
            _cuts_c = _full_cuts_T.copy()

    # ----------------------------------------------------------------
    # Park the pixel state for the CSR build. pixel_counts/fisher/cross were
    # last read by the constraint builders and the column compaction
    # just above; nothing between here and the return touches them, yet they
    # are large — 16 B per column (counts + fisher) plus 8 B x num_sky per
    # cross pair, e.g. ~17 GB for a 4-sky-block model on a ~1.5e8-pixel
    # grid — and they would otherwise sit on top of the process-lifetime
    # memory peak (the matrix hand-over's CSR/BlockCSR build below). A round trip
    # through scratch disk removes them from that peak; the arrays come
    # back bit-identical (np.save/np.load of int64/float64), and
    # Calibrator.apply_lsqr spills them again for the solve.
    # ----------------------------------------------------------------
    _pix_spill_dir, _ = spill_pixel_state(pixel_counts, pixel_fisher,
                                          pixel_cross,
                                          label='for the CSR build')
    if _pix_spill_dir is not None:
        pixel_counts = pixel_fisher = pixel_cross = None

    # ----------------------------------------------------------------
    # Buffer allocation: the entry buffers (plus, for partitioned storage,
    # the back-to-back per-(block, range) indptrs). With the spill path
    # active they are memfd-backed shared mappings the worker processes
    # write into; otherwise plain arrays written in this process —
    # byte-identical either way, since placement is pure data movement.
    # ----------------------------------------------------------------
    csr_data = _shared_alloc('csr_data', total_nnz, np.float32)
    csr_indices = _shared_alloc('csr_indices', total_nnz, np.int32)
    _ip_all = (_shared_alloc('ip_all', int(_ip_off[-1]), np.int32)
               if _partitioned else None)
    if drop_cols is not None and _par_scatter:    # the floor's columns, readable by the placement workers
        _drop_shared = _shared_alloc('drop_cols', drop_cols.size, np.bool_)
        _drop_shared[...] = drop_cols
        drop_cols = _drop_shared
        del _drop_shared

    # ----------------------------------------------------------------
    # Data-row placement. Every spill batch owns a contiguous row
    # range — hence a contiguous entry span of the CSR buffers (unified), or
    # one whole storage block (partitioned) — so worker processes can place
    # batches in any order without a byte of overlap, and a batch that has
    # to be redone is simply re-placed over its own span. The kernel
    # (scipy's coo_tocsr, see _place_rows) reproduces the stable
    # sort-by-row / within-row-cumcount placement the previous Python kernel
    # produced, in one C pass; the layout it derives is checked against the
    # collated counts, so a disagreement raises rather than corrupts.
    #
    # Safety net: a batch that does not finish within
    # SELFCAL_SCATTER_TIMEOUT_S (or a broken pool) is redone serially below,
    # so an unattended run degrades to slow, never to a hang.
    # ----------------------------------------------------------------
    _done_par = set()
    _floored = {}           # batch id -> the batch-local rows the coverage floor zeroed
    _lost = {}              # batch id -> (offset columns, entries of those rows there)
    _timeout = float(os.environ.get('SELFCAL_SCATTER_TIMEOUT_S', 1800))
    _batch_block = {src: _b for _b, src in enumerate(_blk_src)
                    if src is not None} if _partitioned else {}

    def _layout_of(_b):
        return (_split_T, _full_cuts_T, _cuts_c, int(_blk_start[_b]),
                int(_blk_nnz[_b]), int(_ip_off[_b]), _blk_rnnz[_b])

    if _partitioned:
        logger.info(f"Data-row placement: parallel, into partitioned storage "
                    f"({_nb} storage blocks x {_split_T} column ranges), "
                    f"{len(_file_batches)} batches over {_scatter_workers} "
                    "workers (forkserver).")
    elif _par_scatter:
        logger.info(f"Data-row placement: parallel, {len(_file_batches)} batches "
                    f"over {_scatter_workers} workers (forkserver).")
    else:
        logger.info("Data-row placement: serial.")
    if _par_scatter:
        if _partitioned:
            _bufs = {'csr_data': _shared['csr_data'],
                     'csr_indices': _shared['csr_indices'],
                     'ip_all': _shared['ip_all'], 'col_map': _shared.get('col_map'),
                     'drop_cols': _shared.get('drop_cols')}
            _worker = _scatter_block_worker_split
            _tasks = [(_bi, (_blk_rows[_b], batch_results[_bi]['files'],
                             _layout_of(_b), total_cols, _bufs, _first_off_floor))
                      for _bi, _b in _batch_block.items()]
        else:
            _bufs = {'csr_data': _shared['csr_data'],
                     'csr_indices': _shared['csr_indices'],
                     'indptr': _shared['indptr'], 'col_map': _shared.get('col_map'),
                     'drop_cols': _shared.get('drop_cols')}
            _worker = _scatter_batch_worker
            _tasks = [(_bi, (batch_row_starts[_bi], _r['num_rows'], _r['files'],
                             total_cols, _bufs, _first_off_floor))
                      for _bi, _r in enumerate(batch_results)
                      if _r is not None and 'files' in _r]
        _ex = ProcessPoolExecutor(max_workers=_scatter_workers,
                                  mp_context=worker_pool_context())
        try:
            _futs = {_ex.submit(_worker, _task): _key for _key, _task in _tasks}
            for _f in as_completed(_futs, timeout=_timeout * max(1, len(_futs))):
                _rows_floored, _lost_b = _f.result(timeout=_timeout)     # re-raises a worker exception
                _done_par.add(_futs[_f])
                if _rows_floored is not None:
                    _floored[_futs[_f]] = _rows_floored
                if _lost_b is not None:
                    _lost[_futs[_f]] = _lost_b
        except (_FutTimeout, BrokenProcessPool) as _e:
            logger.warning(f"Data-row placement: the parallel placement aborted "
                           f"({type(_e).__name__}: {_e}); {len(_futs) - len(_done_par)} batch(es) "
                           "will be placed serially.")
            for _p in list(getattr(_ex, '_processes', {}).values()):
                try:
                    _p.kill()
                except Exception:
                    pass
            _ex.shutdown(wait=False, cancel_futures=True)
        else:
            _ex.shutdown(wait=True)
        del _bufs, _tasks
    for batch_id in range(len(batched_tasks)):
        batch = batch_results[batch_id]
        if batch is None:
            continue
        if _partitioned:
            if batch_id not in _done_par and batch['num_rows']:
                _b = _batch_block[batch_id]
                _rows_floored, _lost_b = _scatter_block_split(
                    batch['rows'], batch['cols'], batch['data'], _blk_rows[_b], _layout_of(_b), col_map,
                    csr_data, csr_indices, _ip_all, total_cols, drop_cols=drop_cols, first_offset=_first_off_floor)
                if _rows_floored is not None:
                    _floored[batch_id] = _rows_floored
                if _lost_b is not None:
                    _lost[batch_id] = _lost_b
        elif batch_id not in _done_par:
            _rows_floored, _lost_b = _scatter_one_batch(
                batch['rows'], batch['cols'], batch['data'], batch_row_starts[batch_id], batch['num_rows'],
                indptr, col_map, csr_data, csr_indices, total_cols, drop_cols=drop_cols,
                first_offset=_first_off_floor)
            if _rows_floored is not None:
                _floored[batch_id] = _rows_floored
            if _lost_b is not None:
                _lost[batch_id] = _lost_b
        # Free the batch refs (and its spill files, if any).
        _files = batch.get('files')
        batch_results[batch_id] = None
        del batch
        if _files:
            for _p in _files:
                try:
                    os.remove(_p)
                except OSError:
                    pass
    batch_results = None
    if _spill_run_dir is not None:
        shutil.rmtree(_spill_run_dir, ignore_errors=True)
    if drop_cols is not None:
        # The coverage floor's rows: their right-hand side, as their values above.
        _n_floored = 0
        for _bi, _rows_floored in _floored.items():
            full_b[batch_row_starts[_bi] + _rows_floored] = 0
            _n_floored += int(_rows_floored.size)
        logger.info(f"Coverage floor: {_n_floored} observations of those columns set to zero "
                    "(values and right-hand side); the columns stay without data.")
        _floored = drop_cols = None
    if _off_solved is not None:
        _off_solved = _offset_counts_solved(_off_solved, _lost.values(), _first_off)
    _lost = None

    # ----------------------------------------------------------------
    # Constraint placement: scatter the constraint blocks at their reserved row ranges.
    #
    # Each constraint block is a contiguous row range as well (unified: its
    # own entry span; partitioned: its own storage block), so the same
    # placement kernel handles it.
    # ----------------------------------------------------------------
    cb_cursor = total_rows_data
    for _ci, blk in enumerate(constraint_blocks):
        nrows = int(blk['num_rows'])
        _rows_l = np.asarray(blk['rows_local'])
        _cols_b = np.asarray(blk['cols'])
        _data_b = np.asarray(blk['data'])
        if _partitioned:
            _b = _nb - len(constraint_blocks) + _ci
            _scatter_block_split(_rows_l, _cols_b, _data_b, nrows, _layout_of(_b),
                                 col_map, csr_data, csr_indices, _ip_all, total_cols)
        else:
            _scatter_one_batch(_rows_l, _cols_b, _data_b, cb_cursor, nrows,
                               indptr, col_map, csr_data, csr_indices, total_cols)
        cb_cursor += nrows
        del _rows_l, _cols_b, _data_b
    _shared.clear()          # fds closed; the arrays keep their mappings

    # ----------------------------------------------------------------
    # Matrix hand-over: the placed entries become the matrix.
    #
    # Partitioned storage is already in its final layout: each
    # (block, range) piece is a contiguous CSR, so all that remains is the
    # per-row column sort (row-local, hence bit-identical to sorting the
    # unified matrix, and thread-safe across pieces).
    #
    # On the unified path, indices are row-grouped but NOT col-sorted within
    # row (sufficient for LSQR/LSMR matvec/rmatvec — convergence depends
    # only on A as a linear map). We mark has_sorted_indices=False so
    # scipy callers that depend on it (e.g. .T → CSC view) can either
    # tolerate or trigger sort themselves.
    #
    # Once total nnz reaches 2**31, the unified csr_matrix constructor would
    # upcast-COPY the int32 csr_indices to int64 (indptr's dtype wins) —
    # +nnz*8 alloc at handoff and +nnz*4 held permanently, plus 50% more
    # index bytes streamed per SpMV. In that regime we emit a BlockCSR
    # instead: int32 index VIEWS sliced per row-block, each block's nnz kept
    # below 2**31. Per-row index sorting is row-local, so sorting each block
    # is bit-identical to sorting the unified matrix. The global int64
    # indptr is released (blocks carry shifted int32 copies).
    # SELFCAL_BLOCK_NNZ overrides the activation threshold AND per-block
    # target (tests force small blocks with it); production default splits
    # only when int64 would otherwise be forced.
    # ----------------------------------------------------------------
    if _partitioned:
        from .blockcsr import ColSplitCSR
        _sub = [[None] * _split_T for _ in range(_nb)]
        _pieces = []
        for _b in range(_nb):
            _nr = _blk_rows[_b]
            for _t in range(_split_T):
                e0, e1 = int(_base[_b, _t]), int(_base[_b, _t + 1])
                o = int(_ip_off[_b]) + _t * (_nr + 1)
                ip = _ip_all[o:o + _nr + 1]
                assert int(ip[0]) == 0 and int(ip[-1]) == e1 - e0, (
                    "piece indptr disagrees with the layout")
                _sub[_b][_t] = (csr_data[e0:e1], csr_indices[e0:e1], ip)
                _pieces.append(_sub[_b][_t])

        # Sort each piece's rows by column. Sorting is row-local, so doing
        # it per piece is bit-identical to sorting the unified matrix (each
        # row's range-t entries are exactly its unified entries in that
        # column window). Pieces are disjoint and the scipy kernel releases
        # the GIL, so this runs in threads. Duplicates cannot survive (the
        # assembly workers merge them per row), which the canonical-format
        # check confirms — the alternative would silently change values.
        def _canonicalise(piece):
            d, i, ip = piece
            nr = ip.shape[0] - 1
            if not _spt.csr_has_sorted_indices(nr, ip, i):
                _spt.csr_sort_indices(nr, ip, i, d)
            return bool(_spt.csr_has_canonical_format(nr, ip, i))

        with ThreadPoolExecutor(max_workers=min(16, max(1, max_workers))) as _sx:
            _canon = list(_sx.map(_canonicalise, _pieces))
        if not all(_canon):
            raise RuntimeError("duplicate (row, col) entries in partitioned storage")
        del _pieces, _canon
        full_A = ColSplitCSR(_sub, _row_bounds, _cuts_c, (total_rows, n_active))
        del _sub, _ip_all, csr_data, csr_indices
        logger.info(f"Matrix hand-over: ColSplitCSR with {_nb} int32 storage blocks x "
                    f"{_split_T} column ranges (nnz={total_nnz}).")
    elif total_nnz >= _block_thr:
        from .blockcsr import build_block_csr
        target = max(1, min(2**30, _block_thr))
        full_A = build_block_csr(csr_data, csr_indices, indptr,
                                 (total_rows, n_active), target)
        _blk_starts = [int(indptr[r0]) for r0 in full_A.row_bounds[:-1]]
        del indptr
        logger.info(f"Matrix hand-over: BlockCSR with {len(full_A.blocks)} int32 row-blocks "
                    f"(nnz={total_nnz}).")
        _blocks = full_A.blocks
    else:
        full_A = csr_matrix(
            (csr_data, csr_indices, indptr),
            shape=(total_rows, n_active),
            copy=False,
        )
        # The constructor downcasts indptr to a private int32 copy and keeps
        # data/indices as (full-length) views of our buffers.
        del indptr
        _blocks = [full_A]
        _blk_starts = [0]
    # Sort indices within each row (and merge duplicate (row, col) entries,
    # of which the assembly emits none) — per-row operations, so doing them
    # block-wise is bit-identical to the unified matrix. Done by
    # merge_duplicates_inplace rather than scipy's sort_indices()/
    # sum_duplicates(): scipy's version ends in prune(), which COPIES every
    # block's data/indices (a view smaller than half its base) while the
    # buffers stay pinned. The helper works in place and needs sole ownership
    # of the buffers (resize refuses otherwise), so our names are handed over
    # through a list and dropped.
    if not _partitioned:
        from .blockcsr import merge_duplicates_inplace
        _buf = [csr_data, csr_indices]
        del csr_data, csr_indices
        _, _, _nnz_pre, _nnz_post = merge_duplicates_inplace(_blocks, _buf, _blk_starts)
        del _buf, _blocks, _blk_starts
        if _nnz_post != _nnz_pre:
            logger.info(f"Matrix hand-over: merged {_nnz_pre - _nnz_post} duplicate (row, col) "
                        f"entries in place (nnz {_nnz_pre} -> {_nnz_post}).")

    # NOTE: the pixel state is deliberately NOT restored here. Restoring it
    # before returning would re-inflate it right alongside the finished CSR —
    # i.e. exactly at the peak the spill exists to avoid — and
    # Calibrator.apply_lsqr would immediately write it back out again.
    # Instead the spill directory travels to the caller, which keeps the
    # arrays parked until save_calibration actually needs them.
    #
    # J == 2 keeps the bare (num_sky,) pair-(0,1) array return for downstream
    # compatibility; J >= 3 returns the {(i, j): array} dict. When spilled,
    # that reshaping happens on restore instead (see PixelSpill.restore).
    if pixel_cross is not None and num_sky_blocks == 2:
        pixel_cross = pixel_cross[(0, 1)]
    return SetupResult(A=full_A, b=full_b,
                       pixel_counts=pixel_counts, pixel_fisher=pixel_fisher,
                       pixel_cross=pixel_cross, pixel_rhs=pixel_rhs,
                       active_mask=active_mask if compaction_active else None,
                       pixel_spill=(PixelSpill(_pix_spill_dir, num_sky_blocks)
                                    if _pix_spill_dir is not None else None),
                       offset_counts_solved=_off_solved, data_rows=total_rows_data)


def parse_pixel_counts_sky(pixel_counts: np.ndarray, ref_shape: tuple[int, int],
                           num_offset_groups_list: list[int],
                           chunk_maps: list[np.ndarray],
                           num_sky_blocks: int = 1,
                           num_chunks_list: list[int] | None = None,
                           window: np.ndarray | None = None
                           ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Generic coverage slicing for any number of sky blocks.

    Returns ``(sky_coverages, offset_coverages, offset_valid_fracs)`` where
    ``sky_coverages`` is a length-``num_sky_blocks`` list of ``ref_shape`` arrays
    (block 0 = continuum, 1.. = line blocks). :func:`parse_pixel_counts` is the
    back-compat fixed-tuple wrapper for <=2 blocks.

    ``num_chunks_list`` (optional) is the *layout* column count per map — the
    number of offset columns actually allocated in ``pixel_counts``. For an
    ordinary per-chunk map this equals ``cm.max()+1`` (default when ``None``), so
    behavior is byte-identical. For a map whose offsets multiply a basis of
    several functions the columns are one per chunk and function, NOT one per
    chunk, so the layout count must be used to slice + advance the cursor
    correctly; its coverage fraction is then the count itself, as a float
    (no per-chunk division).

    ``window`` (a boolean map on the chunk maps' grid, or None): the detector
    pixels the solve can observe. A chunk's coverage fraction is then its count
    over the chunk's pixels inside the window (None: all its pixels), so a chunk
    larger than the window, such as the one chunk of a per-frame scalar, is
    measured against what the job could see of it; a chunk with no pixel inside
    the window has the fraction 0 (its count holds only the rows that touch
    every chunk, such as smoothness rows).
    """
    num_sky = ref_shape[0] * ref_shape[1]
    sky_coverages = [pixel_counts[j * num_sky:(j + 1) * num_sky].reshape(ref_shape)
                     for j in range(num_sky_blocks)]
    cursor = num_sky_blocks * num_sky

    offset_coverages = []
    offset_valid_fracs = []
    for m, (ng, cm) in enumerate(zip(num_offset_groups_list, chunk_maps)):
        real_chunks = int(np.max(cm)) + 1
        nchk = real_chunks if num_chunks_list is None else int(num_chunks_list[m])
        block = ng * nchk
        offset_coverage = pixel_counts[cursor:cursor + block].reshape(ng, nchk)
        if nchk == real_chunks:
            inside = cm >= 0
            if window is not None:
                if np.shape(window) != np.shape(cm):
                    raise ValueError(f"the window {np.shape(window)} and chunk map {m} {np.shape(cm)} differ in shape")
                inside &= np.asarray(window, dtype=bool)
            chunk_sizes = np.bincount(cm[inside].ravel(), minlength=real_chunks)
            offset_valid_frac = np.where(chunk_sizes > 0, offset_coverage / np.maximum(chunk_sizes, 1), 0.0)
        else:
            # Layout columns are one per chunk and basis function, not one per
            # chunk: the count itself, as a float (no per-chunk division).
            offset_valid_frac = offset_coverage.astype(np.float64)
        offset_coverages.append(offset_coverage)
        offset_valid_fracs.append(offset_valid_frac)
        cursor += block
    return sky_coverages, offset_coverages, offset_valid_fracs


def parse_offset_counts(offset_counts, num_offset_groups_list, chunk_maps, num_chunks_list=None):
    """The per-map ``(groups, layout columns)`` tables of offset-column counts that start at the first offset column
    (:attr:`SetupResult.offset_counts_solved`), sliced as :func:`parse_pixel_counts_sky` slices the offsets' part of
    ``pixel_counts``."""
    out, cursor = [], 0
    for m, (ng, cm) in enumerate(zip(num_offset_groups_list, chunk_maps)):
        nchk = int(np.max(cm)) + 1 if num_chunks_list is None else int(num_chunks_list[m])
        block = ng * nchk
        out.append(np.asarray(offset_counts[cursor:cursor + block]).reshape(ng, nchk))
        cursor += block
    return out


def parse_pixel_counts(pixel_counts, ref_shape, num_offset_groups_list, chunk_maps,
                       num_sky_blocks=1):
    """Back-compat fixed-tuple coverage slicing for <=2 sky blocks.

    Returns ``(skymap_coverage, offset_coverages, offset_valid_fracs)`` for 1
    block and ``(skymap_coverage, line_coverage, offset_coverages,
    offset_valid_fracs)`` for 2. Use :func:`parse_pixel_counts_sky` for N>2.
    """
    sky_coverages, offset_coverages, offset_valid_fracs = parse_pixel_counts_sky(
        pixel_counts, ref_shape, num_offset_groups_list, chunk_maps,
        num_sky_blocks=num_sky_blocks)
    if num_sky_blocks == 2:
        return sky_coverages[0], sky_coverages[1], offset_coverages, offset_valid_fracs
    return sky_coverages[0], offset_coverages, offset_valid_fracs


def parse_pixel_fisher_sky(pixel_fisher: np.ndarray, ref_shape: tuple[int, int],
                           num_sky_blocks: int = 1) -> list[np.ndarray]:
    """Generic Fisher slicing: returns a length-``num_sky_blocks`` list of
    ``ref_shape`` arrays (block 0 = continuum). See :func:`parse_pixel_counts_sky`.
    """
    num_sky = ref_shape[0] * ref_shape[1]
    return [pixel_fisher[j * num_sky:(j + 1) * num_sky].reshape(ref_shape)
            for j in range(num_sky_blocks)]


def parse_pixel_fisher(pixel_fisher, ref_shape, num_sky_blocks=1):
    """Back-compat fixed-tuple Fisher slicing for <=2 sky blocks.

    Returns ``(skymap_fisher, line_fisher)`` where ``line_fisher`` is None for
    1 block. Use :func:`parse_pixel_fisher_sky` for N>2.
    """
    sky_fishers = parse_pixel_fisher_sky(pixel_fisher, ref_shape, num_sky_blocks=num_sky_blocks)
    if num_sky_blocks == 2:
        return sky_fishers[0], sky_fishers[1]
    return sky_fishers[0], None


def _separability_from_moments(pixel_fisher, pixel_cross, num_sky, num_sky_blocks,
                               block=None):
    """Per-pixel separability ``I_P`` of one sky block from the streamed moments.

    ``I_P`` is the Schur complement of block ``block`` (default: the last)
    against all other sky blocks in the per-pixel J x J normal-matrix block.
    J == 2 gives the closed form ``Σw²G² − (Σw²G)²/Σw²``; J == 3 (last block)
    uses the 2x2 nuisance inverse (cont + slope) with a tiny ridge for pixels
    where the nuisance pair is collinear (e.g. single-BC pixels: t constant →
    cont/slope degenerate — the ridge slightly *underestimates* I there, i.e.
    errs toward more damping). Any other (J, block) goes through the general
    vectorized (J−1) x (J−1) nuisance solve with the same diagonal-ridge
    convention, evaluated in pixel slabs to bound memory.
    ``pixel_cross`` may be the bare pair-(0,1) array (J == 2) or the pair dict.
    """
    L = num_sky_blocks - 1
    if block is None:
        block = L
    F = [pixel_fisher[j * num_sky:(j + 1) * num_sky] for j in range(num_sky_blocks)]
    if not isinstance(pixel_cross, dict):
        pixel_cross = {(0, 1): np.asarray(pixel_cross)}
    if num_sky_blocks == 2 and block == 1:
        c = pixel_cross[(0, 1)]
        I_P = F[1] - np.where(F[0] > 0, c ** 2 / np.maximum(F[0], 1e-300), 0.0)
        return np.maximum(I_P, 0.0)
    if num_sky_blocks == 3 and block == 2:
        c01 = pixel_cross[(0, 1)]
        s0, s1 = pixel_cross[(0, 2)], pixel_cross[(1, 2)]
        # Diagonal ridge (not a det ridge): keeps the rank-deficient case
        # (e.g. single-BC pixels, where cont/slope are exactly collinear)
        # numerically stable — det >= r*(F0+F1) so the 0/0 cancellation never
        # happens, and the O(r) bias shrinks I (more damping = safe direction).
        r = 1e-8 * (F[0] + F[1] + 1.0)
        F0r, F1r = F[0] + r, F[1] + r
        det = np.maximum(F0r * F1r - c01 ** 2, 1e-300)
        # s^T M'^{-1} s with M' = [[F0+r, c01], [c01, F1+r]]
        quad = (F1r * s0 ** 2 - 2.0 * c01 * s0 * s1 + F0r * s1 ** 2) / det
        return np.maximum(F[2] - quad, 0.0)

    # --- General path: arbitrary J and target block. Per pixel, solve the
    # (J-1)x(J-1) nuisance normal block M (Gram of all non-target coefficient
    # vectors, PSD) with the same relative diagonal ridge as the J=3 closed
    # form, then I_P = F_k − s^T (M + rI)^{-1} s. Batched over pixel slabs.
    def _c(i, j):
        return F[i] if i == j else pixel_cross[(min(i, j), max(i, j))]

    nuis = [j for j in range(num_sky_blocks) if j != block]
    out = np.empty(num_sky, dtype=np.float64)
    slab = max(1, 8_000_000 // max(L * L, 1))          # ~500 MB of M per slab
    for p0 in range(0, num_sky, slab):
        sl = slice(p0, min(p0 + slab, num_sky))
        n = sl.stop - sl.start
        M = np.empty((n, L, L), dtype=np.float64)
        for a in range(L):
            for b in range(a, L):
                v = _c(nuis[a], nuis[b])[sl]
                M[:, a, b] = v
                if b != a:
                    M[:, b, a] = v
        s = np.stack([_c(nuis[a], block)[sl] for a in range(L)], axis=1)  # (n, L)
        r = 1e-8 * (M.trace(axis1=1, axis2=2) + 1.0)
        M[:, np.arange(L), np.arange(L)] += r[:, None]
        x = np.linalg.solve(M, s[..., None])[..., 0]
        out[sl] = F[block][sl] - np.einsum('nl,nl->n', s, x)
    return np.maximum(out, 0.0)


def parse_line_separability(pixel_cross: np.ndarray | dict, pixel_fisher: np.ndarray,
                            ref_shape: tuple[int, int], num_sky_blocks: int = 2,
                            block: int | None = None) -> np.ndarray:
    """Per-pixel line separability map ``I_P`` (see
    :func:`_separability_from_moments`) reshaped to ``ref_shape``.

    ``pixel_cross`` is the cross-moment return from ``setup_lsqr`` (bare array
    for 2-block models, pair dict for >=3); ``pixel_fisher`` the full
    accumulator; ``block`` selects which sky block's Schur complement to compute
    (default: the last). Unlike the line Fisher (Σw²G², a magnitude metric),
    I_P measures wavelength DIVERSITY: a pixel observed many times at a single
    BC has large Fisher but I_P = 0 — exactly the degenerate pixels that blow up
    under LSQR semi-convergence. Mask on I_P, not Fisher.
    """
    num_sky = ref_shape[0] * ref_shape[1]
    return _separability_from_moments(
        pixel_fisher, pixel_cross, num_sky, num_sky_blocks,
        block=block).reshape(ref_shape)


def apply_line_fisher_mask(sky_line: np.ndarray, line_fisher: np.ndarray,
                           threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply the line-Fisher mask at read time: zero sky_line where Fisher < threshold.

    Cals saved by Calibrator.save_calibration contain RAW sky_line (no
    destructive mask) plus the per-pixel line Fisher info. The
    line_fisher_threshold attribute (if present) is the recommended
    threshold, but the analyst is free to pick their own.

    Parameters
    ----------
    sky_line : np.ndarray
        Raw skymap_line as saved (ref grid).
    line_fisher : np.ndarray
        Raw skymap_line_fisher as saved (same shape).
    threshold : float
        Fisher threshold; pixels with line_fisher < threshold are zeroed.

    Returns
    -------
    sky_line_masked : np.ndarray
        Copy of sky_line with low-Fisher pixels set to 0.
    mask : np.ndarray of bool
        Boolean mask (True where masked-out).
    """
    mask = line_fisher < float(threshold)
    out = sky_line.copy()
    out[mask] = 0.0
    return out, mask


