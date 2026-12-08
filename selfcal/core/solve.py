"""LSQR solve: preconditioning, parallel SpMV operator, and the solver call.

The solver stage of ``selfcal.core``: matrix/RHS assembly lives in
``assembly.py`` and ``system.py``; this module only consumes the returned
(A, b). ``apply_lsqr`` runs LSQR (:mod:`~selfcal.core.lsqr_inplace`) or LSMR
(:mod:`~selfcal.core.lsmr`) against a thread-parallel SpMV ``LinearOperator``,
with Jacobi column-norm preconditioning and — when ``setup_lsqr`` has already
dropped all-zero columns and passes an ``active_mask`` — expansion of the
compact solution back to the full column layout. Every solve is recorded
(:class:`~selfcal.core.solve_record.SolveRecord`): how it stopped, its final
estimates, its history per iteration and the true residual ``|b - A x|``.
A ``snapshot`` callback sees the iterate every ``snapshot_every`` iterations, in
the solution's physical units and full layout
(:class:`~selfcal.core.snapshots.Iterate`; :mod:`selfcal.core.snapshots`).
Monitors (``monitor``: the true residual and gradient, the large-scale content of
the sky terms, at a cadence) and opt-in stop rules (``stop``) watch the solve
from the solver's thread (:class:`~selfcal.core.monitor.Watch`;
:mod:`selfcal.core.monitor`).
"""
from __future__ import annotations

import logging
import math
import mmap as _mmap
import os
import threading
import time
from functools import partial
from math import sqrt

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse import coo_matrix, csr_matrix
try:
    # Private scipy kernel: ``_sparsetools.csc_matvec`` drives the bit-exact
    # BlockCSR transpose product (a CSR row-block reinterpreted as CSC).
    # This is scipy-private API and can move between releases; it is present
    # and verified through scipy 1.16.
    from scipy.sparse import _sparsetools
except ImportError as e:  # pragma: no cover - depends on scipy internals
    raise ImportError(
        "selfcal.core.solve couples to scipy's private sparse kernels "
        "(scipy.sparse._sparsetools.csc_matvec) for the bit-exact BlockCSR "
        "transpose product; that private module is present and verified "
        "through scipy 1.16. Pin a compatible scipy version or upgrade selfcal."
    ) from e
from scipy.sparse.linalg import lsqr, LinearOperator, aslinearoperator
from threadpoolctl import threadpool_limits

from .blockcsr import BlockCSR, ColSplitCSR, _csr_shell
from .cgls import REFRESH, cgls
from .deflation import Deflation, storage_of
from .projector import ColumnProjector
from .lsmr import lsmr
from .lsqr_inplace import lsqr_inplace
from .monitor import Watch
from .observations import ObservationTable
from .snapshots import ActiveColumns, Iterate
from .solve_record import SolveHistory, SolveRecord
from .spill import ParkedVector, release_free_memory

logger = logging.getLogger(__name__)

__all__ = ["apply_lsqr"]


def _out_buffer(holder, m, dtype):
    """The product's output vector, kept between calls (one per dtype): a fresh ``np.empty`` of 1e9 elements
    is faulted in page by page on every product, which costs more than the product itself; every consumer
    of a product in this module has finished with it before it asks for the next."""
    out = holder.get(dtype)
    if out is None:
        out = holder[dtype] = np.empty(m, dtype=dtype)
    return out


def _partition_csr(A, n_blocks):
    """Split CSR matrix into row-blocks sharing data/indices arrays (zero-copy).

    The blocks are assembled by direct attribute assignment rather than the
    ``csr_matrix((data, indices, indptr), ...)`` constructor: that constructor
    runs scipy's index-dtype unification with ``check_contents=True``, and when
    the parent has int64 indices (forced whenever total nnz > 2^31) every
    block's contents fit int32, so it silently downcast-COPIES all indices —
    ~nnz*4 bytes of duplicates held for the whole solve (e.g. ~89 GiB at
    nnz ~2.4e10, one production-size tile; this is scipy's csr_matrix
    constructor behavior at least through scipy 1.16). Attribute assignment keeps true
    views of the parent's data/indices; only the per-block shifted indptr is a
    fresh (small) array. Index dtype does not enter the float arithmetic, so
    matvec results are bit-identical either way.
    """
    n_rows = A.shape[0]
    boundaries = np.linspace(0, n_rows, n_blocks + 1, dtype=int)
    blocks = []
    for i in range(n_blocks):
        sr, er = int(boundaries[i]), int(boundaries[i + 1])
        nnz_s = A.indptr[sr]
        blk = csr_matrix.__new__(csr_matrix)
        blk._shape = (er - sr, int(A.shape[1]))
        blk.data = A.data[A.indptr[sr]:A.indptr[er]]
        blk.indices = A.indices[A.indptr[sr]:A.indptr[er]]
        blk.indptr = A.indptr[sr:er + 1] - nnz_s
        blocks.append(blk)
    return blocks, boundaries

def _make_parallel_operator(A_csr, n_threads, promote=False):
    """Build a LinearOperator with thread-parallel matvec, scipy-native rmatvec.

    ``promote``: the product of a wider vector is returned in the promoted dtype (float64 vectors on a
    float32 matrix); otherwise in the matrix's dtype, as the byte-equality goldens fixed it.

    matvec: per-thread row-block partition of A_csr (GIL released during scipy CSR SpMV).
    rmatvec: A_csr.T as a zero-copy CSC view; scipy CSC SpMV handles A.T @ y directly.

    Do NOT replace the view with AT = A_csr.T.tocsr(): that copies all of A's
    storage (data + indices, ~8 bytes per nonzero — e.g. ~88 GB at nnz ~1e10).
    The CSC view shares A_csr's storage and costs O(1) — scipy's CSC @ vec is
    fast and releases the GIL.
    """
    m, n = A_csr.shape

    logger.info(f"Building parallel SpMV operator ({n_threads} threads)...")
    AT_view = A_csr.T  # zero-copy CSC view sharing storage with A_csr

    A_blocks, A_bounds = _partition_csr(A_csr, n_threads)

    executor = ThreadPoolExecutor(max_workers=n_threads)
    dtype = A_csr.dtype

    _outs = {}

    def _matvec(x):
        out = _out_buffer(_outs, m, np.promote_types(dtype, x.dtype) if promote else dtype)
        def _work(i):
            out[A_bounds[i]:A_bounds[i+1]] = A_blocks[i] @ x
        list(executor.map(_work, range(n_threads)))
        return out

    _rmv_threads = rmatvec_threads(n_threads, n, dtype.itemsize)
    _rowsplit, _rex = (None, None)
    if _rmv_threads > 1 and A_csr.indptr.dtype == A_csr.indices.dtype:
        _rowsplit, _rex, _ = _make_rowsplit_rmatvec(
            m, n, dtype, _rmv_threads, np.array([0, m], dtype=np.int64),
            _scatter_block_csr([A_csr], np.array([0, m], dtype=np.int64), n))

    def _rmatvec(y):
        if _rowsplit is not None and np.promote_types(dtype, y.dtype) == dtype:
            return _rowsplit(y)
        # Sequential reference: one scipy CSC SpMV over the zero-copy
        # transpose view (the kernel releases the GIL).
        return AT_view @ y

    op = LinearOperator((m, n), matvec=_matvec, rmatvec=_rmatvec, dtype=A_csr.dtype)
    op._executor = executor
    op._rmatvec_executor = _rex
    op._AT_view = AT_view  # prevent GC
    return op


def _column_squares(A, n_cols, chunk=64_000_000):
    """The sum of the squared entries of each column of ``A`` (a csr_matrix, :class:`BlockCSR` or :class:`ColSplitCSR`),
    float64: zero for a column without data (a coverage floor, ``setup_lsqr(min_observations=)``, keeps its columns in
    the layout with zeroed entries); the columns' information for a constraint measured with it."""
    if isinstance(A, ObservationTable):
        return A.column_squares(chunk)
    sq = np.zeros(int(n_cols), dtype=np.float64)
    if isinstance(A, ColSplitCSR):
        parts = [(int(A.cuts[t]), A.sub[b][t][0], A.sub[b][t][1]) for b in range(A.nblocks) for t in range(A.nranges)]
    else:
        parts = [(0, blk.data, blk.indices) for blk in (A.blocks if isinstance(A, BlockCSR) else (A,))]
    for c0, d, i in parts:
        for s in range(0, d.size, chunk):
            v = d[s:s + chunk].astype(np.float64)
            idx = i[s:s + chunk]
            sq += np.bincount(idx + c0 if c0 else idx, weights=v * v, minlength=sq.size)[:sq.size]
    return sq


def _iter_global_entry_chunks(blocks, chunk_size, join=True):
    """Yield (data, cols) pairs cut at GLOBAL entry-stream boundaries.

    The preconditioner accumulates float32 partial sums per chunk, so the
    chunk CUTS are part of the byte-equal contract: they must fall at the
    same multiples of ``chunk_size`` over the logical concatenation of all
    blocks that the unified-matrix loop would use. A chunk that straddles a
    block boundary is therefore CONCATENATED (small copy, <= chunk_size)
    rather than split — splitting would change the partial-sum tree.
    ``join=False``: each chunk as the list of its per-block ``(data, cols)``
    slices instead, in the stream's order (views, no copy): a fold over them
    one after another is the fold over their concatenation.
    """
    def _out(buf_d, buf_c):
        if not join:
            return list(zip(buf_d, buf_c))
        return ((buf_d[0], buf_c[0]) if len(buf_d) == 1
                else (np.concatenate(buf_d), np.concatenate(buf_c)))

    buf_d, buf_c, buf_n = [], [], 0
    for blk in blocks:
        pos, size = 0, blk.data.size
        while pos < size:
            take = min(size - pos, chunk_size - buf_n)
            buf_d.append(blk.data[pos:pos + take])
            buf_c.append(blk.indices[pos:pos + take])
            buf_n += take
            pos += take
            if buf_n == chunk_size:
                yield _out(buf_d, buf_c)
                buf_d, buf_c, buf_n = [], [], 0
    if buf_n:
        yield _out(buf_d, buf_c)


def _iter_range_pieces_colsplit(A, chunk_size, join=True):
    """Cut a ColSplitCSR at the same GLOBAL entry boundaries as
    :func:`_iter_global_entry_chunks`, and yield each chunk as its PER-RANGE
    slices rather than one merged array. ``join=False``: a range's slices of a
    chunk (one per storage block it spans) are not concatenated either; each
    chunk comes as ``[(col_offset, width, [(data, indices), ...]), ...]``.

    The logical stream is row-major with each row's ranges in order (rows are
    column-sorted), so a global chunk is, per block, one contiguous slice of
    every range's arrays — the boundary rows split at whichever range holds
    the chunk edge. Yielding those slices with their column offset (instead
    of concatenating them under global column ids) keeps the indices as
    int32 VIEWS: no per-chunk int64 copy of the ids, and no per-block
    segment/prefix tables. Each column's entries stay in row order within
    the chunk, and a column belongs to exactly one range, so the caller's
    per-range float32 partial sums are bit-identical to the unified
    matrix's single partial per chunk.

    Yields
    ------
    list of (data, indices, col_offset, width)
        ``indices`` are local to the range; add ``col_offset`` for global.
    """
    T = A.nranges
    cuts = A.cuts
    pend = [[] for _ in range(T)]
    pend_n = 0

    def _emit():
        out = []
        for t in range(T):
            if not pend[t]:
                continue
            if not join:
                out.append((int(cuts[t]), int(cuts[t + 1] - cuts[t]), list(pend[t])))
                pend[t].clear()
                continue
            if len(pend[t]) == 1:
                d, i = pend[t][0]
            else:
                d = np.concatenate([p[0] for p in pend[t]])
                i = np.concatenate([p[1] for p in pend[t]])
            out.append((d, i, int(cuts[t]), int(cuts[t + 1] - cuts[t])))
            pend[t].clear()
        return out

    for b in range(A.nblocks):
        per = A.sub[b]
        ips = [p[2] for p in per]
        n_rows = ips[0].shape[0] - 1

        def _offset(r, ips=ips):
            """Entries of the block before row ``r``, over all ranges."""
            return sum(int(ip[r]) for ip in ips)

        def _row_at(target, lo, hi):
            """Last row whose start offset is <= target (searchsorted 'right'
            minus one, evaluated without materialising the offsets: only the
            few chunk boundaries per block are ever located)."""
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _offset(mid) <= target:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        nnz_b = _offset(n_rows)
        lpos = 0
        row_lo = 0                    # boundaries advance, so the search does
        while lpos < nnz_b:
            take = min(nnz_b - lpos, chunk_size - pend_n)
            l0, l1 = lpos, lpos + take
            r0 = _row_at(l0, row_lo, n_rows)
            q0 = l0 - _offset(r0)
            if l1 == nnz_b:                       # chunk ends at the block end
                r1 = n_rows - 1
                q1 = nnz_b - _offset(r1)
            else:
                r1 = _row_at(l1, r0, n_rows)
                q1 = l1 - _offset(r1)
            row_lo = r0
            acc0 = acc1 = 0                       # entries of the boundary rows
            for t in range(T):                    # in ranges before t
                ip = ips[t]
                w0, w1 = int(ip[r0]), int(ip[r1])
                seg0, seg1 = int(ip[r0 + 1]) - w0, int(ip[r1 + 1]) - w1
                s0 = w0 + min(max(q0 - acc0, 0), seg0)
                s1 = w1 + min(max(q1 - acc1, 0), seg1)
                acc0 += seg0
                acc1 += seg1
                if s1 > s0:
                    d_t, i_t, _ = per[t]
                    pend[t].append((d_t[s0:s1], i_t[s0:s1]))
            pend_n += take
            lpos = l1
            if pend_n == chunk_size:
                yield _emit()
                pend_n = 0
    if pend_n:
        yield _emit()


def rmatvec_threads(n_threads, n_cols, itemsize=4):
    """Threads for the row-split ``A^T @ y`` — the default transpose product.

    ``A^T @ y`` is a scatter (every matrix row adds into scattered output
    columns), so it cannot be threaded without changing the order in which
    each output column's contributions are summed. The row-split kernel gives
    each thread a private output buffer for its own rows and reduces the
    buffers in a fixed order afterwards: race-free, DETERMINISTIC for a given
    thread count, and 5.2x faster than the sequential kernel on the real
    1k-frame matrix once the columns are compacted (2.07 s vs 10.69 s). It is
    NOT bit-identical to the sequential kernel — a column's sum is a fixed
    tree rather than one chain, a float32 reassociation of ~1e-7 per product
    that reaches the converged maps at the ~1e-6 level of their own values
    (integer coverage, Fisher and separability outputs are untouched). The
    solution therefore depends on the thread count at that level; a fixed
    thread count reproduces the same bytes.

    Default: as many threads as the matvec uses, capped so the private
    buffers (``threads x n_cols x itemsize``) stay under
    ``SELFCAL_RMATVEC_BUFFER_GB`` (default 16). ``SELFCAL_PARALLEL_RMATVEC=<n>``
    pins the count; ``1`` (or ``0``) selects the sequential kernel — the
    byte-exact reference the regression goldens were re-baselined against.
    """
    raw = os.environ.get('SELFCAL_PARALLEL_RMATVEC')
    if raw not in (None, '', 'auto'):
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    try:
        budget = float(os.environ.get('SELFCAL_RMATVEC_BUFFER_GB', '16')) * 1e9
    except ValueError:
        budget = 16e9
    per_thread = max(1, int(n_cols)) * int(itemsize)
    return max(1, min(int(n_threads), int(budget // per_thread)))


def _row_spans(row_bounds, m, n_pieces, cuts=None):
    """Cut rows ``0..m`` into ``n_pieces`` contiguous ranges (at ``cuts`` when given) and intersect each
    with the storage blocks: ``[(r0, r1, [(block, lo, hi), ...]), ...]``."""
    if cuts is None:
        cuts = np.linspace(0, m, max(1, n_pieces) + 1, dtype=np.int64)
    pieces = []
    for r0, r1 in zip(cuts[:-1], cuts[1:]):
        r0, r1 = int(r0), int(r1)
        if r1 <= r0:
            continue
        spans = []
        for bi in range(len(row_bounds) - 1):
            lo, hi = max(r0, int(row_bounds[bi])), min(r1, int(row_bounds[bi + 1]))
            if lo < hi:
                spans.append((bi, lo, hi))
        if spans:
            pieces.append((r0, r1, spans))
    return pieces


def _make_rowsplit_rmatvec(m, n, dtype, n_threads, row_bounds, scatter, fused=None):
    """Row-split ``A^T @ y`` over any storage: ``scatter(bi, lo, hi, y_seg, buf)``
    must add rows ``lo:hi`` (global ids, inside storage block ``bi``) into
    ``buf`` (length ``n``) with scipy's ``csc_matvec``.

    Each thread owns a contiguous row range and a private buffer, allocated
    once per operator. The reduction walks the buffers in index order for
    every element, so it is the same left fold whichever thread evaluates a
    column chunk — deterministic, and parallel. Rows within a thread are
    scattered in row order block by block, so for a column the per-thread
    partial is the same sequence whatever the storage layout.

    ``fused(bi, lo, hi, x, out_seg, buf)``, when given, writes ``A[lo:hi] @ x`` into ``out_seg`` and adds
    ``A[lo:hi]^T out_seg`` into ``buf`` (float64) in one pass over those rows; the returned function then carries
    ``normal(x, out) -> A^T (A x)`` in float64 with ``A x`` left in ``out``, over the same pieces and the same fold
    as the transpose product, into float64 buffers of its own.
    """
    pieces = _row_spans(row_bounds, m, n_threads)
    bufs = [np.zeros(n, dtype=dtype) for _ in pieces]
    ex = ThreadPoolExecutor(max_workers=len(pieces))
    logger.info(f"  rmatvec: row-split over {len(pieces)} threads "
                f"(+{len(pieces) * n * np.dtype(dtype).itemsize / 2**30:.2f} GB "
                "of private buffers; deterministic for this thread count, not "
                "bit-identical to the sequential kernel).")
    red_cuts = np.linspace(0, n, len(pieces) + 1, dtype=np.int64)

    def _rmatvec(y):
        y = np.ascontiguousarray(y, dtype=dtype)

        def _scatter_piece(i):
            buf = bufs[i]
            buf[...] = 0
            for bi, lo, hi in pieces[i][2]:
                scatter(bi, lo, hi, y[lo:hi], buf)

        list(ex.map(_scatter_piece, range(len(pieces))))
        out = np.empty(n, dtype=dtype)

        def _reduce_chunk(k):
            c0, c1 = int(red_cuts[k]), int(red_cuts[k + 1])
            out[c0:c1] = bufs[0][c0:c1]
            for b in bufs[1:]:                 # fixed order => same fold everywhere
                out[c0:c1] += b[c0:c1]

        list(ex.map(_reduce_chunk, range(len(pieces))))
        return out

    if fused is not None:
        bufs64 = []                                    # float64 buffers of the same pieces, made on first use

        def _reduce64(t):
            def _reduce_t(k):
                c0, c1 = int(red_cuts[k]), int(red_cuts[k + 1])
                t[c0:c1] = bufs64[0][c0:c1]
                for b in bufs64[1:]:
                    t[c0:c1] += b[c0:c1]
            list(ex.map(_reduce_t, range(len(pieces))))
            return t

        def _normal(x, out):
            if not bufs64:
                bufs64.extend(np.zeros(n, dtype=np.float64) for _ in pieces)

            def _fused_piece(i):
                buf = bufs64[i]
                buf[...] = 0
                for bi, lo, hi in pieces[i][2]:
                    fused(bi, lo, hi, x, out[lo:hi], buf)

            list(ex.map(_fused_piece, range(len(pieces))))
            return _reduce64(np.empty(n, dtype=np.float64))

        def _rmatvec64(y):
            """``A^T y`` in float64 over the same pieces and fold, ``y`` in any dtype (the gradient of a float64
            residual, for CGLS's recurrence)."""
            if not bufs64:
                bufs64.extend(np.zeros(n, dtype=np.float64) for _ in pieces)
            y = np.ascontiguousarray(y, dtype=np.float64)

            def _scatter_piece(i):
                buf = bufs64[i]
                buf[...] = 0
                for bi, lo, hi in pieces[i][2]:
                    scatter(bi, lo, hi, y[lo:hi], buf)

            list(ex.map(_scatter_piece, range(len(pieces))))
            return _reduce64(np.empty(n, dtype=np.float64))
        _rmatvec.normal = _normal
        _rmatvec.promoted = _rmatvec64

    return _rmatvec, ex, len(pieces)


def _scatter_block_csr(blocks, row_bounds, n):
    """``scatter`` for a BlockCSR (or a single unified CSR passed as one block):
    the indptr slice keeps its absolute offsets, so the whole index/data
    arrays are passed and nothing is copied."""
    def scatter(bi, lo, hi, y_seg, buf):
        blk = blocks[bi]
        lr0, lr1 = lo - int(row_bounds[bi]), hi - int(row_bounds[bi])
        _sparsetools.csc_matvec(n, hi - lo, blk.indptr[lr0:lr1 + 1],
                                blk.indices, blk.data, y_seg, buf)
    return scatter



def _rmatvec_split_ranges():
    """Column-range count of the partitioned storage (SELFCAL_RMATVEC_SPLIT,
    default 1). More than one range only matters to the byte-exact
    verification kernel (``SELFCAL_PARALLEL_RMATVEC=1``): each range's columns
    are then folded by one thread in the sequential order. The default
    row-split kernel needs no ranges."""
    try:
        return max(1, int(os.environ.get('SELFCAL_RMATVEC_SPLIT', '1')))
    except ValueError:
        return 1


def _madvise_dontneed(arr, i0, i1):
    """Release the physical pages backing arr[i0:i1] when arr sits in an
    anonymous shared mmap (the parallel-scatter buffers). Page-aligned
    inward; silently a no-op for ordinary arrays."""
    base = arr
    while not isinstance(base, _mmap.mmap):
        if isinstance(base, memoryview):
            base = base.obj              # np.frombuffer's .base is a memoryview
            continue
        nxt = getattr(base, 'base', None)
        if nxt is None:
            return                       # ordinary array — nothing to punch
        base = nxt
    itemsize = arr.dtype.itemsize
    off = arr.ctypes.data - np.frombuffer(base, dtype=np.uint8).ctypes.data
    b0 = off + i0 * itemsize
    b1 = off + i1 * itemsize
    page = _mmap.PAGESIZE
    b0 = (b0 + page - 1) // page * page
    b1 = b1 // page * page
    if b1 > b0:
        # Shared-anonymous (shmem) pages are NOT freed by MADV_DONTNEED —
        # it only drops the mappings while the pages stay charged to the
        # shmem object. MADV_REMOVE hole-punches them (actually frees).
        try:
            base.madvise(getattr(_mmap, 'MADV_REMOVE', _mmap.MADV_DONTNEED),
                         b0, b1 - b0)
        except (ValueError, OSError):
            try:
                base.madvise(_mmap.MADV_DONTNEED, b0, b1 - b0)
            except (ValueError, OSError):
                pass


def _partition_block_columns(blk, cuts, chunk=64_000_000, workers=8,
                             count_chunk_rows=16_000_000):
    """Split one canonical (column-sorted) CSR row-block into per-column-range
    sub-CSRs with LOCAL int32 column ids.

    Entries are taken in storage order and stable-filtered per range, so each
    sub-block's rows keep their original within-row entry order and each
    COLUMN's complete entry sequence lands in exactly one range — the
    property the bit-equal partitioned SpMV rests on. Pure data movement,
    so both stages run in threads: range classification chunk-parallel,
    then one gather thread per range (each writes only its own arrays).
    """
    n_rows = blk.shape[0]
    nranges = len(cuts) - 1
    nnz = blk.indices.shape[0]
    rid = np.empty(nnz, dtype=np.int8)

    def _classify(s0):
        s1 = min(s0 + chunk, nnz)
        rid[s0:s1] = np.searchsorted(cuts[1:-1], blk.indices[s0:s1],
                                     side='right').astype(np.int8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_classify, range(0, nnz, chunk)))

    subs = [None] * nranges
    cr = count_chunk_rows   # bounds the row-id expansion for the per-row
                            # counts at ~128 MB instead of 8 B per entry

    def _gather(t):
        m_t = rid == t
        cnt = np.zeros(n_rows, dtype=np.int64)
        for r0 in range(0, n_rows, cr):
            r1 = min(r0 + cr, n_rows)
            s0, s1 = int(blk.indptr[r0]), int(blk.indptr[r1])
            if s0 == s1:
                continue
            row_local = np.repeat(np.arange(r1 - r0, dtype=np.int64),
                                  np.diff(blk.indptr[r0:r1 + 1]))
            cnt[r0:r1] = np.bincount(row_local[m_t[s0:s1]],
                                     minlength=r1 - r0)
            del row_local
        indptr_t = np.zeros(n_rows + 1, dtype=np.int32)
        np.cumsum(cnt, out=indptr_t[1:])
        data_t = blk.data[m_t]
        # int32 subtrahend: int32 - int64 scalar would promote to an
        # int64 intermediate (8 B x selected) under NEP 50.
        idx_t = blk.indices[m_t]
        np.subtract(idx_t, np.int32(cuts[t]), out=idx_t)
        subs[t] = (data_t, idx_t, indptr_t)
    with ThreadPoolExecutor(max_workers=nranges) as ex:
        list(ex.map(_gather, range(nranges)))
    return subs


class _ColSplit:
    """Column-partitioned copy of a BlockCSR for the bit-equal parallel SpMV.

    ``sub[b][t]`` is the (data, local int32 indices, int32 indptr) of storage
    block ``b`` restricted to columns ``cuts[t]:cuts[t+1]``. Each source
    block's pages are released (madvise) right after its split, so the build
    transient stays around one block; steady overhead is the extra per-range
    indptrs ((T-1) x 4 B/row).
    """

    def __init__(self, bcsr, nranges):
        m, n = bcsr.shape
        self.shape = bcsr.shape
        self.dtype = bcsr.dtype
        self.row_bounds = bcsr.row_bounds.copy()
        self.cuts = np.linspace(0, n, nranges + 1, dtype=np.int64)
        self.sub = []
        for blk in bcsr.blocks:
            self.sub.append(_partition_block_columns(blk, self.cuts))
            d, i = blk.data, blk.indices
            blk.data = blk.indices = blk.indptr = None
            _madvise_dontneed(d, 0, d.shape[0])
            _madvise_dontneed(i, 0, i.shape[0])
        bcsr.blocks = []


def _make_parallel_operator_colsplit(bcsr, n_threads, nranges, promote=False):
    """Bit-equal FULLY-parallel SpMV from a column-partitioned copy.

    rmatvec: thread t owns columns ``cuts[t]:cuts[t+1]`` and walks the row
    pieces IN ORDER with the same raw ``csc_matvec`` kernel the sequential
    path uses — a column's complete fold lives in exactly one thread and
    sees its entries in the identical global row order, so every output
    element is bit-identical to the single-thread scatter.

    matvec: the output starts at zero and the ranges are applied as ORDERED
    continuation passes (``csr_matvec`` resumes each row's sum from
    ``Yx[i]``), each pass row-parallel. Rows are column-sorted (canonical),
    so the concatenation of the per-range segments IS the original storage
    order — the per-row addition sequence is unchanged.

    Consumes ``bcsr`` (its blocks are released as they are split).
    """
    if isinstance(bcsr, ColSplitCSR):
        split = bcsr                     # storage already partitioned by setup
        nranges = split.nranges
        logger.info(f"Building column-partitioned SpMV operator from partitioned "
                    f"storage ({n_threads} matvec threads, {nranges} rmatvec ranges, "
                    f"{split.nblocks} storage blocks)...")
    else:
        logger.info(f"Building column-partitioned SpMV operator ({n_threads} matvec "
                    f"threads, {nranges} rmatvec column ranges, "
                    f"{len(bcsr.blocks)} storage blocks)...")
        split = _ColSplit(bcsr, nranges)
    m, n = split.shape
    dtype = split.dtype
    row_bounds = split.row_bounds.copy()
    thread_cuts = np.linspace(0, m, max(1, n_threads) + 1, dtype=np.int64)
    bounds = np.unique(np.concatenate((row_bounds, thread_cuts)))
    cuts = split.cuts

    # Piece-level views: (r0, r1, per-range (data, idx, indptr)). Every
    # entry here is a VIEW — the indptr slice keeps the stored absolute
    # offsets and the data/index arrays are passed whole, which is what the
    # scipy kernels index with, so the steady indptr overhead stays the
    # nranges x 4 B/row the storage already holds (no per-piece copies).
    pieces = []
    for r0, r1 in zip(bounds[:-1], bounds[1:]):
        bi = int(np.searchsorted(row_bounds, r0, side='right') - 1)
        lr0 = int(r0 - row_bounds[bi])
        lr1 = int(r1 - row_bounds[bi])
        pieces.append((int(r0), int(r1),
                       [(data_t, idx_t, ip_t[lr0:lr1 + 1])
                        for data_t, idx_t, ip_t in split.sub[bi]]))
    split_sub = split.sub  # per-block (data, idx, indptr) views for the row-split scatter
    split.sub = None       # the container's own list dies; the views live on

    executor = ThreadPoolExecutor(max_workers=max(1, n_threads))
    rexecutor = ThreadPoolExecutor(max_workers=nranges)

    _outs = {}

    def _matvec(x):
        od = np.promote_types(dtype, x.dtype) if promote else dtype      # n_threads>1 regime: output in A dtype
        out = _out_buffer(_outs, m, od)
        xs = x if x.dtype == od else np.ascontiguousarray(x, dtype=od)
        for t in range(nranges):        # ordered continuation passes
            c0, c1 = int(cuts[t]), int(cuts[t + 1])
            x_t = np.ascontiguousarray(xs[c0:c1])

            def _work(p, t=t, x_t=x_t, c1c0=c1 - c0):
                r0, r1, per_range = p
                if t == 0:
                    out[r0:r1].fill(0)     # each piece zeroes its own rows (the pieces cover them all)
                data_t, idx_t, ip_t = per_range[t]
                if data_t.dtype == od:
                    _sparsetools.csr_matvec(r1 - r0, c1c0, ip_t, idx_t, data_t,
                                            x_t, out[r0:r1])
                    return
                s0, s1 = int(ip_t[0]), int(ip_t[-1])
                _sparsetools.csr_matvec(r1 - r0, c1c0, ip_t - np.int32(s0),
                                        idx_t[s0:s1], data_t[s0:s1].astype(od),
                                        x_t, out[r0:r1])
            list(executor.map(_work, pieces))
        return out

    # Row-split parallel scatter (the default): a thread owns a row range and
    # scatters each of its storage blocks' T range pieces into its private
    # buffer's column window — a column's entries still arrive in row order.
    _rmv_threads = rmatvec_threads(n_threads, n, np.dtype(dtype).itemsize)
    _rowsplit, _rsex = (None, None)
    if _rmv_threads > 1:
        _sub = split_sub          # captured before split.sub is dropped below

        def _scatter_split(bi, lo, hi, y_seg, buf):
            lr0, lr1 = lo - int(row_bounds[bi]), hi - int(row_bounds[bi])
            for t, (data_t, idx_t, ip_t) in enumerate(_sub[bi]):
                c0, c1 = int(cuts[t]), int(cuts[t + 1])
                _sparsetools.csc_matvec(c1 - c0, hi - lo, ip_t[lr0:lr1 + 1],
                                        idx_t, data_t, y_seg, buf[c0:c1])

        _rowsplit, _rsex, _ = _make_rowsplit_rmatvec(
            m, n, dtype, _rmv_threads, row_bounds, _scatter_split)

    def _rmatvec(y):
        if _rowsplit is not None and np.promote_types(dtype, y.dtype) == dtype:
            return _rowsplit(y)
        # Byte-exact verification kernel: one thread per column range, each
        # folding its columns in the sequential order.
        out_dtype = np.promote_types(dtype, y.dtype)
        out = np.zeros(n, dtype=out_dtype)
        yc = np.ascontiguousarray(y, dtype=out_dtype)

        def _work(t):
            c0, c1 = int(cuts[t]), int(cuts[t + 1])
            out_t = out[c0:c1]
            for r0, r1, per_range in pieces:      # global row order
                data_t, idx_t, ip_t = per_range[t]
                if data_t.dtype == out_dtype:
                    _sparsetools.csc_matvec(c1 - c0, r1 - r0, ip_t, idx_t,
                                            data_t, yc[r0:r1], out_t)
                    continue
                s0, s1 = int(ip_t[0]), int(ip_t[-1])
                _sparsetools.csc_matvec(c1 - c0, r1 - r0, ip_t - np.int32(s0),
                                        idx_t[s0:s1],
                                        data_t[s0:s1].astype(out_dtype),
                                        yc[r0:r1], out_t)
        list(rexecutor.map(_work, range(nranges)))
        return out

    op = LinearOperator((m, n), matvec=_matvec, rmatvec=_rmatvec, dtype=dtype)
    op._executor = executor
    op._rmatvec_executor = rexecutor
    op._rowsplit_executor = _rsex
    op._pieces = pieces
    op._colsplit = split
    op._split_sub = split_sub
    return op


def _make_parallel_operator_blocks(bcsr, n_threads, a_owned=False, promote=False):
    _nranges = _rmatvec_split_ranges()
    # The partition pays a build whose transients must stay NUMA-node-local
    # to be worth it: three M11-scale runs measured the build at 3,000-4,850 s
    # (net loss at iter200) once the copies overflow the 386 GB node, while
    # at <=1k-tile scale it is a clear win (−21..25 %/iteration for a ~170 s
    # build). Auto-enable only when the matrix leaves comfortable node
    # headroom for the build's in-flight copies; SELFCAL_RMATVEC_SPLIT_MAX_GB
    # overrides the threshold (raise it to force the split at large scale).
    try:
        _split_max = float(os.environ.get('SELFCAL_RMATVEC_SPLIT_MAX_GB', '170'))
    except ValueError:
        _split_max = 170.0
    if (a_owned and _nranges > 1 and n_threads > 1
            and rmatvec_threads(n_threads, bcsr.shape[1]) <= 1
            and len(bcsr.blocks) > 0 and bcsr.nnz * 8 <= _split_max * 1e9):
        # Column-partitioned bit-equal parallel SpMV; consumes the blocks,
        # hence only when the caller handed A over (a_owned; Calibrator.apply_lsqr always does).
        return _make_parallel_operator_colsplit(bcsr, n_threads, _nranges, promote=promote)

    m, n = bcsr.shape
    dtype = bcsr.dtype
    logger.info(f"Building parallel SpMV operator ({n_threads} threads, "
                f"{len(bcsr.blocks)} int32 storage blocks)...")
    thread_cuts = np.linspace(0, m, max(1, n_threads) + 1, dtype=np.int64)
    bounds = np.unique(np.concatenate((bcsr.row_bounds, thread_cuts)))
    pieces = []
    for r0, r1 in zip(bounds[:-1], bounds[1:]):
        bi = int(np.searchsorted(bcsr.row_bounds, r0, side='right') - 1)
        blk = bcsr.blocks[bi]
        lr0 = int(r0 - bcsr.row_bounds[bi])
        lr1 = int(r1 - bcsr.row_bounds[bi])
        s0, s1 = int(blk.indptr[lr0]), int(blk.indptr[lr1])
        shell = _csr_shell(blk.data[s0:s1], blk.indices[s0:s1],
                           blk.indptr[lr0:lr1 + 1] - blk.indptr[lr0],
                           (lr1 - lr0, n))
        pieces.append((int(r0), int(r1), shell))

    executor = ThreadPoolExecutor(max_workers=max(1, n_threads))

    # Dtype mimicry of the unified path (bit-equal contract): at n_threads>1
    # the unified custom operator allocates its matvec output in A's dtype
    # (mixed-dtype products get truncated on assignment), while at
    # n_threads<=1 scipy wraps the raw matrix and PROMOTES. Production runs
    # use_float32=True where both agree; we reproduce each regime exactly.
    promote_matvec = n_threads <= 1 or promote

    _outs = {}

    def _matvec(x):
        od = np.promote_types(dtype, x.dtype) if promote_matvec else dtype
        out = _out_buffer(_outs, m, od)
        def _work(i):
            r0, r1, shell = pieces[i]
            out[r0:r1] = shell @ x
        list(executor.map(_work, range(len(pieces))))
        return out

    def _rmatvec_sequential(y):
        # Match scipy's own mixed-dtype coercion (e.g. f32 data x f64 y in
        # non-float32 runs): products and accumulation in the promoted dtype,
        # same as the unified CSC-view path, so bits are unchanged. In
        # production (use_float32=True) everything is f32 and no copy happens.
        out_dtype = np.promote_types(dtype, y.dtype)
        out = np.zeros(n, dtype=out_dtype)
        y = np.ascontiguousarray(y, dtype=out_dtype)
        for bi, blk in enumerate(bcsr.blocks):
            sr = int(bcsr.row_bounds[bi])
            er = int(bcsr.row_bounds[bi + 1])
            bd = (blk.data if blk.data.dtype == out_dtype
                  else blk.data.astype(out_dtype))
            _sparsetools.csc_matvec(n, er - sr, blk.indptr, blk.indices,
                                    bd, y[sr:er], out)
        return out

    # Row-split parallel scatter (the default). Only for the all-one-dtype
    # case: the private buffers are typed at construction, so a y of a
    # different dtype would change the promotion and is left to the
    # sequential kernel.
    _par_threads = rmatvec_threads(n_threads, n, np.dtype(dtype).itemsize)
    _rmatvec_parallel, _par_ex = (None, None)
    if _par_threads > 1:
        _rmatvec_parallel, _par_ex, _ = _make_rowsplit_rmatvec(
            m, n, dtype, _par_threads, bcsr.row_bounds,
            _scatter_block_csr(bcsr.blocks, bcsr.row_bounds, n))

    def _rmatvec(y):
        if (_rmatvec_parallel is not None
                and np.promote_types(dtype, y.dtype) == dtype):
            return _rmatvec_parallel(y)
        return _rmatvec_sequential(y)

    op = LinearOperator((m, n), matvec=_matvec, rmatvec=_rmatvec, dtype=dtype)
    op._executor = executor
    op._rmatvec_executor = _par_ex
    op._pieces = pieces
    op._bcsr = bcsr  # prevent GC of the storage blocks
    return op

def _make_owned_rmatvec(table, n_threads):
    """The transpose products of an :class:`~selfcal.core.observations.ObservationTable` grouped by sky range
    (``table.row_order == 'sky'``): the data rows cut into ``n_threads`` pieces at blocks' first rows
    (:meth:`~selfcal.core.observations.ObservationTable.row_cuts`), so each piece is the only one with rows of its
    pixels and adds their sky columns straight into the output, each column's products in row order from zero; the
    offset columns (from :meth:`~selfcal.core.observations.ObservationTable.first_offset_column` on) go to private
    buffers, one per piece, reduced in piece order; the constraint rows, when present, add after, sequentially.
    Deterministic, and the sky columns' sums do not depend on the thread count. Returns ``(rmatvec, executor,
    pieces)`` as :func:`_make_rowsplit_rmatvec` does, ``rmatvec`` carrying ``normal`` (``A^T (A x)`` in float64 with
    ``A x`` left in ``out``) and ``promoted`` (``A^T y`` in float64)."""
    m_data, n = table.n_data_rows, int(table.shape[1])
    m = int(table.shape[0])
    dtype = table.dtype
    split = table.first_offset_column()
    n_off = n - split
    pieces = _row_spans(table.row_bounds, m_data, n_threads, cuts=table.row_cuts(n_threads))
    np_ = max(1, len(pieces))
    ex = ThreadPoolExecutor(max_workers=np_)
    zero_cuts = np.linspace(0, split, np_ + 1, dtype=np.int64)
    red_cuts = np.linspace(split, n, np_ + 1, dtype=np.int64)
    tail_bi = table.nblocks if table.tail is not None else None
    logger.info(f"  rmatvec: rows by sky range over {len(pieces)} threads, the {split} sky columns summed in place "
                f"(+{len(pieces) * n_off * np.dtype(dtype).itemsize / 2**30:.2f} GB of private buffers for the {n_off} "
                "offset columns; deterministic for this thread count, the sky columns for any).")
    bufs = {}

    def _bufs(dt):
        b = bufs.get(np.dtype(dt))
        if b is None:
            b = bufs[np.dtype(dt)] = [np.zeros(n_off, dtype=dt) for _ in pieces]
        return b

    def _run(out, dt, rows):
        """``rows(bi, lo, hi, obuf)`` over every piece's spans, ``out`` (length n, ``dt``) set from zero."""
        ob = _bufs(dt)

        def _zero(k):
            out[int(zero_cuts[k]):int(zero_cuts[k + 1])] = 0

        list(ex.map(_zero, range(np_)))

        def _work(i):
            buf = ob[i]
            buf[...] = 0
            for bi, lo, hi in pieces[i][2]:
                rows(bi, lo, hi, buf)

        list(ex.map(_work, range(len(pieces))))

        def _reduce(k):
            c0, c1 = int(red_cuts[k]), int(red_cuts[k + 1])
            seg = out[c0:c1]
            if ob:
                seg[...] = ob[0][c0 - split:c1 - split]
                for b in ob[1:]:                   # fixed order => same fold everywhere
                    seg += b[c0 - split:c1 - split]
            else:
                seg[...] = 0

        list(ex.map(_reduce, range(np_)))
        return out

    def _rmatvec(y):
        y = np.ascontiguousarray(y, dtype=dtype)
        out = np.empty(n, dtype=dtype)
        _run(out, dtype, lambda bi, lo, hi, buf: table.rmatvec_rows(bi, lo, hi, y[lo:hi], out, split, buf))
        if tail_bi is not None:
            table.rmatvec_rows(tail_bi, m_data, m, y[m_data:m], out)
        return out

    def _normal(x, out_rows):
        t = np.empty(n, dtype=np.float64)
        _run(t, np.float64, lambda bi, lo, hi, buf: table.normal_rows(bi, lo, hi, x, out_rows[lo:hi], t, split, buf))
        if tail_bi is not None:
            table.normal_rows(tail_bi, m_data, m, x, out_rows[m_data:m], t)
        return t

    def _promoted(y):
        y = np.ascontiguousarray(y, dtype=np.float64)
        t = np.empty(n, dtype=np.float64)
        _run(t, np.float64, lambda bi, lo, hi, buf: table.rmatvec_rows(bi, lo, hi, y[lo:hi], t, split, buf))
        if tail_bi is not None:
            table.rmatvec_rows(tail_bi, m_data, m, y[m_data:m], t)
        return t

    _rmatvec.normal = _normal
    _rmatvec.promoted = _promoted
    _rmatvec.passes = _row_passes(table, pieces, ex, _run, m_data, m, n, split, tail_bi)
    return _rmatvec, ex, len(pieces)


#: Rows per piece of a pass that keeps no row-length vector (:func:`_row_passes`).
_PASS_ROWS = 1 << 22


def _row_passes(table, pieces, ex, run, m_data, m, n, split, tail_bi):
    """The passes over the observation table that keep no row-length vector (``Numerics(row_vectors=False)``), on the
    pieces, threads and reduction of :func:`_make_owned_rmatvec` (``run``). Each makes :data:`_PASS_ROWS` rows at a
    time with the rows' own arithmetic, so its products are those of the vector forms bit for bit; its sums of squares
    are added piece by piece in row order (float64; the same for a thread count, the vector forms' to the rounding):

    - ``normal_norm(x) -> (A^T (A x), |A x|^2)``: the fused product (``normal``) and the squares of its ``A x``;
    - ``residual_gradient(x, b, start) -> (A^T r, |r|^2)``, ``r = b - A x`` in float64 as CGLS forms it (``start``:
      float64 ``b`` minus ``A x``; otherwise, as its refresh, the difference in the products' dtype; ``x`` None:
      ``r = b``), the transpose product in float64 (``promoted``);
    - ``residual_norms(x, b, gradient=False) -> (|b - A x|^2, |b|^2, A^T r or None)``: the monitor's and the solve
      record's residual, and with ``gradient`` the transpose product of ``r`` rounded to the products' dtype (the
      monitor's ``rmatvec``);
    - ``first_block_sums(x, b, n_first, data_rows) -> sums``: the chi-squared per column of the first ``n_first``
      columns, as :func:`_first_block_sums` makes it from the squared residuals of :func:`_true_residual` (the same
      values in the products' dtype, the same transpose product), ``u = A e`` and the residual made a piece at a time;
      the rows from ``data_rows`` on add nothing.

    ``b``: an array or a :class:`~selfcal.core.spill.ParkedVector`, read a piece at a time; ``x`` as the vector forms
    take it. Memory: a few pieces of :data:`_PASS_ROWS` rows per thread."""
    from types import SimpleNamespace
    dtype = table.dtype
    local = threading.local()

    def scratch(name, size, dt):
        buf = getattr(local, name, None)
        if buf is None or buf.shape[0] < size:
            buf = np.empty(max(int(size), min(_PASS_ROWS, m)), dtype=dt)
            setattr(local, name, buf)
        return buf[:size]

    def spans(lo, hi):
        return [(a, min(hi, a + _PASS_ROWS)) for a in range(lo, hi, _PASS_ROWS)]

    def total(sums):
        acc = 0.0
        for a in sorted(sums):
            acc += sums[a]
        return acc

    def square(v, a, sums):
        d = scratch('square', v.shape[0], np.float64)
        np.copyto(d, v, casting='unsafe')
        sums[a] = float(np.dot(d, d))

    def normal_norm(x):
        t = np.empty(n, dtype=np.float64)
        sums = {}

        def rows(bi, lo, hi, buf):
            for a, e in spans(lo, hi):
                q = scratch('q', e - a, dtype)
                table.normal_rows(bi, a, e, x, q, t, split, buf)
                square(q, a, sums)
        run(t, np.float64, rows)
        if tail_bi is not None:
            q = np.empty(m - m_data, dtype=dtype)
            table.normal_rows(tail_bi, m_data, m, x, q, t)
            square(q, m_data, sums)
        return t, total(sums)

    def residual_gradient(x, b, start):
        t = np.empty(n, dtype=np.float64)
        sums = {}

        def piece(bi, a, e, r, ax):
            bp = np.asarray(b[a:e])
            if x is None or start:
                np.copyto(r, bp, casting='unsafe')
            if x is not None:
                table.matvec_rows(bi, a, e, x, ax)
                if start:
                    np.subtract(r, ax, out=r, casting='unsafe')
                else:
                    np.subtract(np.asarray(bp, dtype=dtype), ax, out=r, casting='unsafe')
            sums[a] = float(np.dot(r, r))

        def rows(bi, lo, hi, buf):
            for a, e in spans(lo, hi):
                r = scratch('r', e - a, np.float64)
                piece(bi, a, e, r, scratch('ax', e - a, dtype))
                table.rmatvec_rows(bi, a, e, r, t, split, buf)
        run(t, np.float64, rows)
        if tail_bi is not None:
            r = np.empty(m - m_data, dtype=np.float64)
            piece(tail_bi, m_data, m, r, np.empty(m - m_data, dtype=dtype))
            table.rmatvec_rows(tail_bi, m_data, m, r, t)
        return t, total(sums)

    def residual_norms(x, b, gradient=False):
        g = np.empty(n, dtype=dtype) if gradient else None
        rsums, bsums = {}, {}

        def piece(bi, a, e, ax, buf):
            table.matvec_rows(bi, a, e, x, ax)
            p = np.array(b[a:e], dtype=np.float64)
            bsums[a] = float(np.dot(p, p))
            p -= ax
            rsums[a] = float(np.dot(p, p))
            if gradient:
                r32 = p.astype(dtype)
                if buf is None:
                    table.rmatvec_rows(bi, a, e, r32, g)
                else:
                    table.rmatvec_rows(bi, a, e, r32, g, split, buf)

        def rows(bi, lo, hi, buf):
            for a, e in spans(lo, hi):
                piece(bi, a, e, scratch('ax', e - a, dtype), buf)
        if gradient:
            run(g, dtype, rows)
        else:
            def work(i):
                for bi, lo, hi in pieces[i][2]:
                    rows(bi, lo, hi, None)
            list(ex.map(work, range(len(pieces))))
        if tail_bi is not None:
            piece(tail_bi, m_data, m, np.empty(m - m_data, dtype=dtype), None)
        return total(rsums), total(bsums), g

    def first_block_sums(x, b, n_first, data_rows):
        ones = np.zeros(n, dtype=dtype)
        ones[:n_first] = 1
        out = np.empty(n, dtype=dtype)

        def piece(bi, a, e, buf):
            ax = scratch('ax', e - a, dtype)
            table.matvec_rows(bi, a, e, x, ax)
            p = np.array(b[a:e], dtype=np.float64)
            p -= ax
            np.multiply(p, p, out=p)
            s = scratch('s', e - a, dtype)
            np.copyto(s, p, casting='same_kind')
            u = scratch('u', e - a, dtype)
            table.matvec_rows(bi, a, e, ones, u)
            ok = u != 0
            np.divide(s, u, out=s, where=ok)
            s[~ok] = 0
            if e > data_rows:
                s[max(0, data_rows - a):] = 0
            if buf is None:
                table.rmatvec_rows(bi, a, e, s, out)
            else:
                table.rmatvec_rows(bi, a, e, s, out, split, buf)

        def rows(bi, lo, hi, buf):
            for a, e in spans(lo, hi):
                piece(bi, a, e, buf)
        run(out, dtype, rows)
        if tail_bi is not None and data_rows > m_data:
            piece(tail_bi, m_data, m, None)
        return np.array(out[:n_first])

    return SimpleNamespace(normal_norm=normal_norm, residual_gradient=residual_gradient, residual_norms=residual_norms,
                           first_block_sums=first_block_sums)


def _make_table_operator(table, n_threads, promote=False, row_vectors=True):
    """The SpMV operator of an :class:`~selfcal.core.observations.ObservationTable`.

    ``A @ x``: the row pieces of :func:`_row_spans` in threads, each row's entries made and multiplied by the table's
    loops (the constraint rows by scipy's kernel), the output in the entries' dtype, or the promoted one at one
    thread or with ``promote`` (the block storages' regimes). ``A^T @ y``: the row-split scatter of
    :func:`_make_rowsplit_rmatvec` with the table's rows as the scatter, so the same pieces, private buffers and
    reduction order as the stored storages give the same bytes for the same thread count; a vector wider than the
    entries goes through the sequential scatter in the promoted dtype, as there. A table grouped by sky range has
    the transpose products of :func:`_make_owned_rmatvec` (private buffers for the offset columns only).
    ``row_vectors=False`` (such a table): the operator also carries ``row_passes``, the passes of :func:`_row_passes`
    that keep no row-length vector, which CGLS, the monitor and the solve record then use in place of ``matvec``.
    """
    from .observations import warm_up
    warm_up()
    m, n = table.shape
    dtype = table.dtype
    threads = max(1, int(n_threads))
    table.threads = threads
    row_bounds = table.row_bounds
    logger.info(f"Building SpMV operator over the observation table ({threads} threads, {table.nblocks} blocks)...")
    pieces = _row_spans(row_bounds, m, threads)
    executor = ThreadPoolExecutor(max_workers=threads)
    promote_matvec = n_threads <= 1 or promote
    _outs = {}

    def _matvec(x):
        # the output in the entries' dtype unless promoted (the block storages' regimes); the products in the
        # promoted dtype of the entries and x, as scipy forms them, rounded on the store
        od = np.promote_types(dtype, x.dtype) if promote_matvec else dtype
        out = _out_buffer(_outs, m, od)
        xs = np.ascontiguousarray(x)

        def _work(piece):
            for bi, lo, hi in piece[2]:
                table.matvec_rows(bi, lo, hi, xs, out[lo:hi])
        list(executor.map(_work, pieces))
        return out

    by_sky = table.row_order == 'sky' and table.first_offset_column() > 0      # sky columns to own
    _rmv_threads = rmatvec_threads(n_threads, n - table.first_offset_column() if by_sky else n,
                                   np.dtype(dtype).itemsize)
    _rowsplit, _rex = (None, None)
    if by_sky and _rmv_threads > 1:
        _rowsplit, _rex, _ = _make_owned_rmatvec(table, _rmv_threads)
    elif _rmv_threads > 1:
        _rowsplit, _rex, _ = _make_rowsplit_rmatvec(m, n, dtype, _rmv_threads, row_bounds, table.rmatvec_rows,
                                                   fused=table.normal_rows)

    def _rmatvec(y):
        if _rowsplit is not None and np.promote_types(dtype, y.dtype) == dtype:
            return _rowsplit(y)
        out_dtype = np.promote_types(dtype, y.dtype)
        out = np.zeros(n, dtype=out_dtype)
        yc = np.ascontiguousarray(y, dtype=out_dtype)
        for bi in range(len(row_bounds) - 1):
            lo, hi = int(row_bounds[bi]), int(row_bounds[bi + 1])
            if hi > lo:
                table.rmatvec_rows(bi, lo, hi, yc[lo:hi], out)
        return out

    def _normal_product(x):
        # (A x, A^T A x) from one making of the rows: the matvec's output as _matvec stores it and the transpose
        # product of that stored vector in float64, by the row-split pieces when they serve this dtype, else
        # sequentially
        od = np.promote_types(dtype, x.dtype) if promote_matvec else dtype
        out = _out_buffer(_outs, m, od)
        xs = np.ascontiguousarray(x)
        if _rowsplit is not None and od == dtype:
            return out, _rowsplit.normal(xs, out)
        t = np.zeros(n, dtype=np.float64)
        for bi in range(len(row_bounds) - 1):
            lo, hi = int(row_bounds[bi]), int(row_bounds[bi + 1])
            if hi > lo:
                table.normal_rows(bi, lo, hi, xs, out[lo:hi], t)
        return out, t

    def _rmatvec_promoted(y):
        # A^T y in float64 (the row-split pieces when they exist, else the sequential scatter): the gradient of a
        # float64 residual, for CGLS's recurrence; rmatvec itself keeps the stored storages' regimes
        if _rowsplit is not None:
            return _rowsplit.promoted(y)
        out = np.zeros(n, dtype=np.float64)
        yc = np.ascontiguousarray(y, dtype=np.float64)
        for bi in range(len(row_bounds) - 1):
            lo, hi = int(row_bounds[bi]), int(row_bounds[bi + 1])
            if hi > lo:
                table.rmatvec_rows(bi, lo, hi, yc[lo:hi], out)
        return out

    op = LinearOperator((m, n), matvec=_matvec, rmatvec=_rmatvec, dtype=dtype)
    op.normal_product = _normal_product
    op.rmatvec_promoted = _rmatvec_promoted
    if not row_vectors:
        if _rowsplit is None or not hasattr(_rowsplit, 'passes'):
            raise ValueError("row_vectors=False: the passes that keep no row-length vector need the table grouped by "
                             "sky range (row_order='sky') and more than one thread for its transpose product")
        op.row_passes = _rowsplit.passes
    op._executor = executor
    op._rmatvec_executor = _rex
    op._table = table
    return op


_SOLVERS = ('lsqr', 'lsmr', 'cgls')
# The pieces of b the final residual is accumulated over (float64 temporaries of 64 MB).
_RESIDUAL_BLOCK = 1 << 23


def _run_solver(A, b_owned, x0_owned, solver, *, atol, btol, damp, conlim, iter_lim, history, callback=None,
                callback_every=1, watch=None, constrain=None, refresh=None, vectors=None, gradient='recomputed'):
    """Run LSQR or LSMR on the (scaled) operator ``A``.

    ``b_owned`` / ``x0_owned`` are one-element lists: LSQR (``lsqr_inplace``) takes both over (it
    overwrites ``b`` and uses ``x0``'s buffer as the solution), LSMR (scipy's, recorded) reads them
    in place. ``callback(itn, x)``: called every ``callback_every`` iterations while the solve goes
    on; ``watch``: the monitors and stop rules (:class:`~selfcal.core.monitor.Watch`); ``constrain``:
    applied to each normalised right Lanczos vector (a deflated solve's,
    :meth:`~selfcal.core.deflation.Deflation.constrain`); ``refresh``, ``vectors`` and ``gradient``: CGLS's
    right-hand side for its residual refresh, its vectors' dtype and how it has each iteration's gradient
    (:func:`~selfcal.core.cgls.cgls`). Returns the solver's tuple."""
    hook = {} if callback is None else {'callback': callback, 'callback_every': int(callback_every)}
    if watch is not None:
        hook['watch'] = watch
    if constrain is not None:
        hook['constrain'] = constrain
    if solver == 'lsmr':
        return lsmr(A, b_owned[0], x0=x0_owned[0], show=True, atol=atol, btol=btol, damp=damp, conlim=conlim,
                    maxiter=iter_lim, history=history, **hook)
    if solver == 'lsqr':
        return lsqr_inplace(A, b_owned.pop(), x0=x0_owned.pop(), x0_owned=True, show=True, atol=atol, btol=btol,
                            damp=damp, conlim=conlim, iter_lim=iter_lim, history=history, **hook)
    if solver == 'cgls':
        return cgls(A, b_owned.pop(), x0=x0_owned.pop(), x0_owned=True, show=True, atol=atol, btol=btol, damp=damp,
                    conlim=conlim, iter_lim=iter_lim, history=history, refresh=refresh,
                    vectors=np.float64 if vectors is None else vectors, gradient=gradient, **hook)
    raise ValueError(f"Unknown solver: {solver}. Use 'lsqr' or 'lsmr'.")


def _iteration_limit(solver, iter_lim, shape):
    """The solver's iteration limit: ``iter_lim``, or its own default (LSQR and CGLS ``2 n``, LSMR ``min(m, n)``)."""
    m, n = shape
    return iter_lim if iter_lim is not None else (2 * n if solver in ('lsqr', 'cgls') else min(m, n))


def _true_residual(matvec, x, b, squares=None):
    """``(|b - A x|, |b|)`` from one product ``A x``, accumulated in float64 over pieces of ``b``
    (an array, or a :class:`~selfcal.core.spill.ParkedVector` read a piece at a time); ``(NaN,
    NaN)`` when ``b`` is None (it could not be kept). ``squares``: an array of ``b``'s length that
    receives each element's ``(b - A x)^2``."""
    if b is None:
        return math.nan, math.nan
    from .cgls import _run
    ax = matvec(x)
    # the blocks in the vector threads, their sums added in block order (the same sums as one loop)
    rr = bb = 0.0
    spans = [(s, min(b.shape[0], s + _RESIDUAL_BLOCK)) for s in range(0, b.shape[0], _RESIDUAL_BLOCK)]
    for b2, r2 in _run(partial(_residual_part, b, ax, squares), spans):
        bb += b2
        rr += r2
    del ax
    return sqrt(rr), sqrt(bb)


def _residual_part(b, ax, squares, _key, start, stop):
    """``(|b|^2, |b - A x|^2)`` over the elements ``start:stop``, in float64 (``b`` read, never written); the
    elements' squared residuals into ``squares[start:stop]`` when given."""
    piece = np.array(b[start:stop], dtype=np.float64)
    b2 = float(np.dot(piece, piece))
    piece -= ax[start:stop]
    r2 = float(np.dot(piece, piece))
    if squares is not None:
        np.multiply(piece, piece, out=piece)
        np.copyto(squares[start:stop], piece, casting='same_kind')
    return b2, r2


def _in_float64(op):
    """``op`` (a matrix of float32 entries) as an operator of float64 products: the input taken in float64, ``A x``
    from the operator's promoted product, ``A^T y`` from its float64 transpose product (``rmatvec_promoted``, the
    threaded scatter where the operator has one, else its own in the promoted dtype). Declared float64, so the
    solver's residual and the operators wrapped around it (the column constraints, the deflation) work in float64.
    CGLS's products with ``vectors='float64'``. An operator without a float64 transpose product of its own forms
    ``A^T y`` in its ``rmatvec``, which for the stored block storages is one thread per column range: a warning says
    so, and names the storage that has the threaded one (``sc.Compute(matrix='compact')``)."""
    m, n = op.shape
    transpose = getattr(op, 'rmatvec_promoted', None)
    if transpose is None:
        logger.warning("products in float64: this matrix storage has no threaded float64 transpose product, so A^T y "
                       "runs in its rmatvec (on the stored block storages, one thread per column range); the "
                       "observation table (sc.Compute(matrix='compact')) has a threaded one")
        transpose = op.rmatvec

    def matvec(x):
        return op.matvec(np.asarray(x, dtype=np.float64))

    def rmatvec(y):
        return transpose(np.asarray(y, dtype=np.float64))

    wrapped = LinearOperator((m, n), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
    wrapped.rmatvec_promoted = rmatvec
    normal = getattr(op, 'normal_product', None)
    if normal is not None:
        wrapped.normal_product = lambda x: normal(np.asarray(x, dtype=np.float64))
    return wrapped


def _first_block_sums(op, squares, n_first, data_rows):
    """The rows' squared residuals ``squares`` summed per column of the operator's first ``n_first`` columns: each of
    the first ``data_rows`` rows adds its square to the columns it has entries in, in proportion to those entries (a row
    with one entry there, an observation of one sky pixel, adds it whole; a row with none adds nothing). Two products of
    the operator and no index of the matrix, so it serves every storage: ``u = A e`` with ``e`` one on those columns is
    each row's entry there, and ``A^T (squares / u)`` on those columns the sums, whatever the columns' scales.
    ``squares`` is overwritten. Returns the ``n_first`` sums in the operator's dtype."""
    from .cgls import _run
    m, n = op.shape
    e = np.zeros(n, dtype=op.dtype)
    e[:n_first] = 1
    u = op.matvec(e)
    del e

    def part(_key, start, stop):
        s, w = squares[start:stop], u[start:stop]
        ok = w != 0
        np.divide(s, w, out=s, where=ok)
        s[~ok] = 0
    _run(part, [(s, min(data_rows, s + _RESIDUAL_BLOCK)) for s in range(0, data_rows, _RESIDUAL_BLOCK)])
    squares[data_rows:] = 0
    del u
    return np.array(op.rmatvec(squares)[:n_first])


def _record(solver, result, history, residual, *, atol, btol, damp, conlim, iter_lim, shape, wall_s):
    """The :class:`~selfcal.core.solve_record.SolveRecord` of a finished solve, logged in one line."""
    limit = _iteration_limit(solver, iter_lim, shape)
    rec = SolveRecord.from_result(solver, result, history=history, true_residual=residual[0], bnorm=residual[1],
                                  atol=atol, btol=btol, conlim=conlim, damp=damp, iteration_limit=limit,
                                  shape=shape, wall_s=wall_s)
    logger.info(f"{solver.upper()} stopped after {rec.iterations} iterations (istop {rec.istop}: {rec.stop_reason}) "
                f"in {wall_s:.1f} s; |b - A x| = {rec.true_residual:.6e} (estimate r1norm {rec.r1norm:.6e}), "
                f"|b| = {rec.bnorm:.6e}" + (" (not computed: the right-hand side could not be kept)"
                                            if math.isnan(rec.true_residual) else ''))
    return rec


def apply_lsqr(A: coo_matrix | csr_matrix | BlockCSR, b: np.ndarray,
                ref_shape: tuple[int, int], x0: np.ndarray | None = None,
                atol: float = 1e-05, btol: float = 1e-05, damp: float = 0.0,
                iter_lim: int = 100, precondition: bool = True,
                solver: str = 'lsmr', use_float32: bool = False, n_threads: int = 32,
                active_mask: np.ndarray | None = None,
                num_cols_full: int | None = None,
                a_owned: bool = False, conlim: float = 1e8,
                return_record: bool = False, snapshot=None,
                snapshot_every: int | None = None, stop=None, monitor=None,
                sky_names=None, scratch_dir=None, deflate=None, exclusions=None,
                vectors=None, signatures=None, held=None,
                gradient='recomputed', row_vectors=True,
                chi_squared=None) -> np.ndarray | tuple[np.ndarray, SolveRecord]:
    """Applies LSQR or LSMR to solve for the sky and detector offsets.

    Parameters
    ----------
    A : coo_matrix or csr_matrix
        Sparse system matrix. When ``csr_matrix`` is passed together with an
        ``active_mask``, setup_lsqr is assumed to have already compacted the
        zero columns; ``apply_lsqr`` skips its own column elimination and
        uses ``active_mask`` only to expand the solution back to the full
        column space at the end.
    b : np.ndarray
        Right-hand-side vector (may arrive float32 from ``setup_lsqr``; it is
        upcast to float64 for float64 solves).
    ref_shape : tuple of int
        (height, width) of the reference frame; ``ref_h * ref_w`` sky columns.
    x0 : np.ndarray or None, optional
        Initial guess in the FULL (uncompacted) column layout, or None to
        start from zero. Compacted internally when ``active_mask`` is set.
    atol : float, optional
        Absolute tolerance passed to the solver (default 1e-05).
    btol : float, optional
        Relative tolerance passed to the solver (default 1e-05).
    damp : float, optional
        Tikhonov damping applied by the solver (default 0: none).
    iter_lim : int, optional
        Maximum solver iterations (default 100).
    precondition : bool, optional
        Apply Jacobi column-norm preconditioning before solving (default True).
    solver : str, optional
        Solver to use: 'lsmr' (default), 'lsqr' or 'cgls' (:mod:`~selfcal.core.cgls`: the same
        iterates as LSQR while converging, and an iterate that stays put once converged).
    use_float32 : bool, optional
        If True, cast matrix data and b to float32 before solving.
        Reduces memory bandwidth (~2x faster SpMV) at the cost of precision.
    vectors : {'float32', 'float64'} or None, optional
        The dtype of the solver's vectors (the iterate, the directions, the residual it
        carries). None: CGLS keeps float64 vectors (its design; its carried residual stays in
        the products' precision), LSQR and LSMR the precision of the products (``use_float32``),
        as before. The solution is returned in the products' precision either way. ``'float64'`` with ``use_float32``: LSQR and LSMR keep ``b`` and their
        vectors in float64 and the products are computed in float64 from the float32 matrix
        (upcast piece by piece in each product: slower); CGLS keeps its residual in float64 as well,
        and so its products (and the deflation's stored vectors). ``'float32'`` needs ``use_float32``.
    gradient : {'recomputed', 'recurrence'}, optional
        How CGLS has each iteration's gradient (:func:`~selfcal.core.cgls.cgls`): from the residual
        by a transpose product, or carried along from the transpose product of the matvec's own
        result, which an operator with ``normal_product`` (the observation table) forms in the
        matvec's pass. CGLS only.
    row_vectors : bool, optional
        False: the solve keeps no vector of one value per row (``sc.Numerics(row_vectors=False)``):
        ``b`` is parked on disk in ``scratch_dir`` and dropped from memory, and CGLS, the monitors,
        the final ``|b - A x|`` and the chi-squared per sky pixel run on the table's passes that make
        ``A p`` and the residual a piece of rows at a time (:func:`_row_passes`). The gradient by recurrence as with the vectors, but
        where that form recomputes the gradient from the residual it carries (when the gradient's norm
        grows, about every other iteration on a large solve) this one makes ``b - A x`` from ``b``'s copy,
        so the iterates agree with ``gradient='recurrence'``'s to the rounding, not bit for bit; the
        solver's residual estimate between two refreshes is carried by recurrence. Needs CGLS with ``gradient='recurrence'``, no damping, an
        :class:`~selfcal.core.observations.ObservationTable` grouped by sky range, more than one
        thread, a ``scratch_dir``, and no deflation or ``Deflate(direct=False)``.
    n_threads : int, optional
        Thread count for the parallel SpMV ``LinearOperator``; <=1 uses scipy's
        serial matvec (default 32).
    active_mask : np.ndarray of bool, optional
        When set, marks the columns of the original (uncompacted) layout
        that are present in the supplied compact CSR. Used to expand the
        compact solution back to the full column space on return.
    num_cols_full : int, optional
        Original (uncompacted) column count. Required when ``active_mask``
        is given. Equals ``A.shape[1]`` when no compaction happened upstream.
    a_owned : bool, optional
        The caller handed ``A`` over: its storage may be released during the
        solve (the block-storage operator).
    conlim : float, optional
        The solver's condition-estimate stop (``istop = 3`` once the estimate
        of ``cond(A)`` exceeds it; default 1e8, the solvers' own). ``0`` turns
        it off; with ``atol = btol = 0`` too the solve runs ``iter_lim``
        iterations (unless it reaches machine precision, ``istop`` 4-6, or
        an exact solution).
    return_record : bool, optional
        Also return the solve's
        :class:`~selfcal.core.solve_record.SolveRecord`.
    chi_squared : int or None, optional
        The number of the system's first rows that are observations (the rows after them are
        constraint rows): also return the chi-squared of the solution per sky pixel, the sum of
        ``(b - A x)^2`` over the observations with an entry in the pixel's column of the first sky
        term (every observation of the pixel, for a sky term without a coefficient). It is made from
        the residual the end of the solve forms and two more products of the matrix (about one
        iteration's time, one vector of ``b``'s length; with ``row_vectors=False`` a piece of rows at a
        time, no such vector, one more product of the matrix). Only for a CSR / block system
        (``setup_lsqr``'s), not the COO path, and only when the right-hand side could be kept.
    snapshot : callable or None, optional
        Called as ``snapshot(iterate)`` after every ``snapshot_every``-th
        iteration while the solve goes on (not after the iteration it stops
        at), from the solver's thread: ``iterate`` is an
        :class:`~selfcal.core.snapshots.Iterate`, which reads the iterate in
        the physical units and full column layout of the returned solution,
        block by block (each column exactly as the end of the solve converts
        it; no second copy of ``x``). The solve itself is unchanged. Only for a
        CSR / block system (``setup_lsqr``'s), not the COO path.
    snapshot_every : int or None, optional
        The iterations between two calls of ``snapshot`` (required with it).
    stop : Stop or None, optional
        Opt-in rules that may end the solve before ``iter_lim`` (a
        :class:`~selfcal.run.recipe.Stop`: residual plateau, gradient, large-scale
        stability, the solver's own tests, combined by ``all`` or ``any``, not
        before ``min_iterations``); the solve then ends with ``istop = 8`` and the
        record says which rule fired and what it measured
        (:mod:`selfcal.core.monitor`). None: the solver's own tests, as always.
    monitor : Monitor or None, optional
        Checks every ``monitor.every`` iterations (a
        :class:`~selfcal.run.schedule.Monitor`): the true residual ``|b - A x|``,
        optionally the true gradient, and the large-scale fit of each sky term,
        recorded in the history (``record.watch``). They do not change the solve.
    sky_names : sequence of str or None, optional
        The sky terms, in block order (the first ``len(sky_names) * ref_h * ref_w``
        columns, one ``ref_shape`` grid each), for the large-scale fit (None: one
        term, ``sky``).
    scratch_dir : str or None, optional
        Where an LSQR solve on the CSR / block system parks the copy of ``b``
        it needs after LSQR has overwritten ``b`` (the true residual at the
        end, the monitors' checks): always on disk, never in memory
        (:class:`~selfcal.core.spill.ParkedVector`; the run engine gives the
        run's scratch directory). None, or a directory it cannot be written
        to: no copy, and those residuals are recorded as NaN (a warning says
        why; the solve goes on). LSMR and the COO path keep ``b`` anyway. A
        deflated CGLS solve also parks there the deflated right-hand side its
        residual refresh reads (without it, each refresh makes it again).
    exclusions : list, optional
        Hard constraints on the unknowns, ``[(cols, P), ...]`` in the full column layout: the
        solution has no component along the directions ``P`` (``(n, r)``) over each row of
        ``cols`` (``(G, n)``), by reparametrisation (:class:`~selfcal.core.projector.ColumnProjector`:
        the solver runs on ``A P``); no constraint row, no weight. Applied after compaction and
        scaling; the deflation's offset response honours it.
    signatures : list, optional
        Offset terms that may not carry their response to the sky polynomials of degree 1 to ``k``
        (``'all'``: to every pattern of the deflation but the constant),
        ``[(cols, k, name, chunk), ...]`` with ``cols`` the term's columns in the full layout and
        ``chunk`` each column's place within its group (``Offsets(exclude=SkySignature(k))``;
        :meth:`~selfcal.models.spec.ModelSpec.signature_exclusions`).
        The responses come from the deflation's setup, which also adds the constraint to the column
        constraints (:meth:`~selfcal.core.deflation.Deflation._exclude_signatures`): needs ``deflate``.
        With ``deflate.direct`` False that setup ends there: the constraint is made and the solver runs
        on every unknown, the deflation's patterns included.
    held : array of int, optional
        The offset columns (full layout) of the terms ``Deflate(offsets=)`` leaves out: the deflation holds their
        response to its patterns at zero (:class:`~selfcal.core.deflation.Deflation`).

    Returns
    -------
    x : np.ndarray
        Solution vector in the full (uncompacted) column layout: expanded via
        ``active_mask`` when compaction ran, otherwise the raw solver output.
    record : SolveRecord
        Only with ``return_record``: how the solve stopped, its final
        estimates, its history per iteration (none on the COO path's LSQR,
        scipy's, which has no hook) and the true residual ``|b - A x|``
        (one product with the solution, accumulated in float64; the
        right-hand side LSQR overwrites is parked on disk for it,
        ``scratch_dir``; NaN when it could not be).
    chi2 : np.ndarray or None
        Only with ``chi_squared`` (the return is then ``(x, record, chi2)``): the chi-squared per sky
        pixel, ``(ref_h * ref_w,)`` float32, 0 where a pixel has no observation; None where it was
        not made.
    """
    if not isinstance(A, (coo_matrix, csr_matrix, BlockCSR, ColSplitCSR, ObservationTable)):
        raise TypeError(
            "A must be a scipy.sparse.coo_matrix, csr_matrix, BlockCSR, ColSplitCSR or ObservationTable")
    if not isinstance(b, np.ndarray):
        raise TypeError("b must be a numpy array")
    if not (isinstance(ref_shape, (list, np.ndarray, tuple)) and len(ref_shape) == 2):
        raise ValueError("ref_shape must be a list or tuple of length 2")
    if solver not in _SOLVERS:
        raise ValueError(f"Unknown solver: {solver}. Use 'lsqr' or 'lsmr'.")
    if deflate is not None:
        if isinstance(A, coo_matrix):
            raise ValueError("deflation needs the CSR or block system setup_lsqr builds, not the COO path")
        if damp:
            raise ValueError(f"deflation needs an undamped solve (damp=0, got {damp}): the solver's damping would act on "
                             "the deflated unknowns only")
    if not row_vectors:
        why = ("CGLS with gradient='recurrence'" if solver != 'cgls' or gradient != 'recurrence' else
               'an undamped solve' if damp else
               "the observation table grouped by sky range (matrix='compact', row_order='sky')"
               if not isinstance(A, ObservationTable) or A.row_order != 'sky' else
               'more than one thread' if int(n_threads) <= 1 else
               'a scratch directory to park the right-hand side in' if scratch_dir is None else
               "the products in the matrix's precision (not vectors='float64' on float32 products, which makes them in "
               "float64 from a float64 residual of one value per row)" if vectors == 'float64' and use_float32 else
               "no deflation, or Deflate(direct=False) (a direct deflation's start and refresh make row-length "
               "vectors)" if deflate is not None and getattr(deflate, 'direct', True) else None)
        if why is not None:
            raise ValueError(f"row_vectors=False (no row-length vector in the solve) needs {why}")
    if vectors not in (None, 'float32', 'float64'):
        raise ValueError(f"vectors={vectors!r}: 'float32', 'float64' or None")
    if vectors == 'float32' and not use_float32:
        raise ValueError("vectors='float32' needs use_float32=True (float32 vectors on a float64 matrix)")
    # The dtype of the solver's vectors: CGLS's float64 by default, LSQR's / LSMR's the products' (as before).
    vdt = (np.float32 if vectors == 'float32' else np.float64 if vectors == 'float64'
           else np.float64 if solver == 'cgls' else None)
    keep64 = vdt is np.float64 and use_float32                   # float64 vectors on a float32 matrix
    # CGLS with vectors='float64' asked for: every vector in float64, the residual it carries (one value per row)
    # included, and so the products, computed in float64 from the float32 matrix (the operator declares float64,
    # _in_float64): what the setting gives LSQR and LSMR. Without it CGLS keeps its residual and its products in the
    # matrix's precision, as before.
    products64 = solver == 'cgls' and vectors == 'float64' and use_float32
    promote = keep64 and (solver != 'cgls' or products64)        # the products in float64 too
    if (stop is not None or monitor is not None) and isinstance(A, coo_matrix):
        raise ValueError("monitors and stop rules need the CSR or block system setup_lsqr builds; the COO path's "
                         "LSQR (scipy's) has no iteration hook")
    if snapshot is not None:
        if snapshot_every is None or int(snapshot_every) < 1:
            raise ValueError(f"snapshot_every={snapshot_every}: snapshots need a period of at least 1 iteration")
        if isinstance(A, coo_matrix):
            raise ValueError("snapshots need the CSR or block system setup_lsqr builds; the COO path's LSQR "
                             "(scipy's) has no iteration hook")

    ref_h, ref_w = ref_shape
    num_sky = ref_h * ref_w

    # setup_lsqr may emit f32 b (exactly-f32-representable values only). For
    # use_float32 solves that's the wanted dtype already; for f64 solves,
    # upcasting is exact (every f32 value is exactly representable in f64),
    # so the solver sees a b bit-identical to one built in f64 from the start.
    if not use_float32 and b.dtype == np.float32:
        b = b.astype(np.float64)

    # ---- Pre-compacted fast path: setup_lsqr already dropped all-zero
    # ---- columns; A arrives as compact CSR (or int32 BlockCSR).
    if isinstance(A, (csr_matrix, BlockCSR, ColSplitCSR, ObservationTable)):
        is_block = isinstance(A, BlockCSR)
        is_split = isinstance(A, ColSplitCSR)
        is_table = isinstance(A, ObservationTable)
        if active_mask is not None:
            if num_cols_full is None:
                raise ValueError(
                    "num_cols_full must be supplied alongside active_mask")
            num_cols = int(num_cols_full)
            n_active = int(active_mask.sum())
            if A.shape[1] != n_active:
                raise ValueError(
                    f"A.shape[1]={A.shape[1]} != active_mask.sum()={n_active}")
            x0_compressed = x0[active_mask] if x0 is not None else None
        else:
            num_cols = A.shape[1]
            n_active = num_cols
            x0_compressed = x0
        # Drop this function's reference to the full-layout x0 (the caller
        # transferred ownership and dropped its own reference — see
        # Calibrator.apply_lsqr) so the f64 original can be freed once
        # x0_compressed is cast to float32 below.
        x0 = None

        A_shape = A.shape
        if use_float32:
            logger.info("Downcasting to float32 for faster SpMV...")
            if is_split:
                for _b in range(A.nblocks):
                    for _t in range(A.nranges):
                        _d, _i, _ip = A.sub[_b][_t]
                        if _d.dtype != np.float32:
                            A.sub[_b][_t] = (_d.astype(np.float32), _i, _ip)
            elif not is_table:                # the table's entries are float32 by construction
                for _blk in (A.blocks if is_block else (A,)):
                    if _blk.data.dtype != np.float32:
                        _blk.data = _blk.data.astype(np.float32)
            if not promote:                   # CGLS carries its residual in the products' precision
                _b_in = b
                # without row vectors b is only read (parked below), so one already in float32 is not copied
                b = _b_in.astype(np.float32, copy=row_vectors)
                del _b_in
            elif products64 and b.dtype != np.float64:     # its float64 residual starts from b (exact upcast), and
                b = b.astype(np.float64)                   # the deflation's shift of b is kept in float64
            if x0_compressed is not None and not keep64:
                x0_compressed = x0_compressed.astype(np.float32)

        # an exclusion measured with the columns' information (Overlap(weights='information')) needs their squared norms
        weighted = bool(exclusions) and any(len(e) > 2 and e[2] is not None for e in exclusions)
        if precondition:
            logger.info("Applying column-norm preconditioning...")
            chunk_size = 64_000_000  # ~256 MB per chunk at f32
            col_sq_norm = np.zeros(n_active, dtype=np.float32)

            # Same GLOBAL chunk cuts for blocks and unified (the float32
            # partial-sum tree is part of the byte-equal contract); a chunk
            # that straddles storage blocks comes as its blocks' slices, folded
            # one after another (the fold over their concatenation), never split.
            def _chunk_pieces(A):
                """Each global chunk as [(col_offset, width, [(data, indices), ...])]:
                one entry per column range for partitioned storage, a single
                whole-width one otherwise."""
                if is_split:
                    yield from _iter_range_pieces_colsplit(A, chunk_size, join=False)
                elif is_table:
                    for _slices in A.entry_chunks(chunk_size):
                        yield [(0, n_active, _slices)]
                elif is_block:
                    for _slices in _iter_global_entry_chunks(A.blocks, chunk_size, join=False):
                        yield [(0, n_active, _slices)]
                else:
                    _d, _c = A.data, A.indices
                    for start in range(0, _d.size, chunk_size):
                        stop = min(start + chunk_size, _d.size)
                        yield [(0, n_active, [(_d[start:stop], _c[start:stop])])]

            _one = np.ones(1)

            def _take(slot, name, size, dtype):
                a = slot.get(name)
                if a is None or a.size < size or a.dtype != dtype:
                    a = slot[name] = np.empty(max(int(size), 1), dtype=dtype)
                return a[:size]

            def _partial(pieces, slot):
                # A column lives in exactly one range, so folding a range's
                # entries into its own slice sees the same addends in the
                # same order as one whole-width bincount would. The fold is
                # bincount's (each square, taken in the data's dtype, added in
                # entry order from 0.0, in float64), by scipy's transposed
                # kernel into the slot's buffer: no full-width output, index
                # copy or weights copy allocated per chunk.
                out = []
                for c0, w, slices in pieces:
                    acc = _take(slot, f'acc{c0}', w, np.float64)
                    acc.fill(0.0)
                    for d, i in slices:
                        sq = _take(slot, 'squares', d.size, np.float64)
                        np.multiply(d, d, out=sq)
                        _sparsetools.csc_matvec(w, 1, np.array([0, d.size], dtype=i.dtype), i, sq, _one, acc)
                    p = _take(slot, f'partial{c0}', w, np.float32)
                    np.copyto(p, acc, casting='same_kind')
                    out.append((c0, p))
                return out

            def _fold(parts):
                for c0, p in parts:
                    col_sq_norm[c0:c0 + p.size] += p

            # Each chunk's partial is a pure function; computing a few of
            # them in threads (the kernel releases the GIL) and applying
            # `+=` strictly in chunk order reproduces the serial loop's
            # partial-sum tree bit for bit. An in-flight partial holds
            # ~12 B x n_active (its float64 sums + float32 cast) in a slot
            # reused once it is folded, so the window is capped to keep the
            # buffers under the solve plateau; window 1 is the serial loop.
            _win = max(1, min(8, int(32e9 // max(1, n_active * 12))))
            _slots = [{} for _ in range(_win)]
            if _win > 1:
                from collections import deque
                with ThreadPoolExecutor(max_workers=_win) as _ex:
                    _q = deque()
                    for _k, _pieces in enumerate(_chunk_pieces(A)):
                        _q.append(_ex.submit(_partial, _pieces, _slots[_k % _win]))
                        if len(_q) >= _win:
                            _fold(_q.popleft().result())
                    while _q:
                        _fold(_q.popleft().result())
            else:
                for _pieces in _chunk_pieces(A):
                    _fold(_partial(_pieces, _slots[0]))
            del _slots

            col_norms = np.sqrt(col_sq_norm)
            no_data = np.flatnonzero(col_norms == 0) if exclusions else None
            information = col_sq_norm if weighted else None
            col_norms[col_norms == 0] = 1.0
            M_inv = col_norms
            M = 1.0 / M_inv
            # Elementwise in-place scaling over disjoint tiles: no entry is
            # read or written by two tiles and multiplication is elementwise,
            # so any execution order gives identical bytes — threaded. Each
            # tile's column scales are gathered into its thread's buffer
            # (~256 MB, reused).
            _tiles = []
            if is_split:
                for _b in range(A.nblocks):
                    for _t in range(A.nranges):
                        _d, _i, _ip = A.sub[_b][_t]
                        # range-local ids index the range's slice of M
                        _Mt = M[int(A.cuts[_t]):int(A.cuts[_t + 1])]
                        for start in range(0, _d.size, chunk_size):
                            _tiles.append(((_d, _i, _Mt), start,
                                           min(start + chunk_size, _d.size)))
            elif is_table:
                # the table scales every entry it makes (float32 M times the float32 entry, as the tiles below do);
                # its stored constraint rows are scaled here
                if M.dtype != np.float32:
                    raise TypeError(f"the column scale is {M.dtype}, not float32")
                A.scale = M
                if A.tail is not None:
                    for start in range(0, A.tail.data.size, chunk_size):
                        _tiles.append((A.tail, start, min(start + chunk_size, A.tail.data.size)))
            else:
                for _blk in (A.blocks if is_block else (A,)):
                    for start in range(0, _blk.data.size, chunk_size):
                        _tiles.append((_blk, start,
                                       min(start + chunk_size, _blk.data.size)))

            _gathered = {}

            def _scale_tile(t):
                _blk, s0, s1 = t
                if isinstance(_blk, tuple):        # partitioned storage: local ids
                    _bd, _bc, _Mt = _blk
                else:
                    _bd, _bc, _Mt = _blk.data, _blk.indices, M
                g = _gathered.get(threading.get_ident())
                if g is None or g.size < s1 - s0:
                    g = _gathered[threading.get_ident()] = np.empty(chunk_size, dtype=M.dtype)
                g = g[:s1 - s0]
                np.take(_Mt, _bc[s0:s1], out=g)
                np.multiply(_bd[s0:s1], g, out=_bd[s0:s1])

            _nsc = min(8, max(1, n_threads), max(1, len(_tiles)))
            if _nsc > 1:
                with ThreadPoolExecutor(max_workers=_nsc) as _ex:
                    list(_ex.map(_scale_tile, _tiles))
            else:
                for _t in _tiles:
                    _scale_tile(_t)
            del _tiles, _gathered
            x0_solver = x0_compressed * M_inv.astype(x0_compressed.dtype) if x0_compressed is not None else None
            # Only M (post-solve unscaling) is needed from here on; the
            # squared norms, the norm vector and the unscaled x0 are dead
            # weight for the whole solve (3 n-length vectors).
            del col_sq_norm, col_norms, M_inv
            x0_compressed = None
        else:
            M = None
            x0_solver = x0_compressed
            x0_compressed = None
            if exclusions:
                information = _column_squares(A, n_active)
                no_data = np.flatnonzero(information == 0)
                if not weighted:
                    information = None

        proj = None
        sig = None
        if signatures:
            if deflate is None:
                raise ValueError("Offsets(exclude=SkySignature(...)) needs Fit(deflate=Deflate(...)): the terms' responses "
                                 "to the sky fields come from the deflation's setup")
            if active_mask is not None:
                cmap = np.full(len(active_mask), -1, dtype=np.int64)
                cmap[np.asarray(active_mask, dtype=bool)] = np.arange(int(np.sum(active_mask)))
            sig = []
            for cols, k, name, chunk in signatures:
                cols = np.asarray(cols, dtype=np.int64)
                c = cols if active_mask is None else cmap[cols]
                sig.append((c[c >= 0], k if k == 'all' else int(k), str(name), np.asarray(chunk, dtype=np.int64)[c >= 0]))
            cmap = None                                   # the full layout's column map: one int64 per grid column
        def solver_columns(cols):
            # full-layout columns -> solver columns (the active ones)
            c = np.asarray(cols, dtype=np.int64)
            if active_mask is not None:
                smap = np.full(len(active_mask), -1, dtype=np.int64)
                smap[np.asarray(active_mask, dtype=bool)] = np.arange(int(np.sum(active_mask)))
                c = smap[c]
                c = c[c >= 0]
            return c

        held_s = None
        if held is not None and deflate is not None and len(held):
            held_s = solver_columns(held)
        if exclusions:
            # a column without data (a coverage floor's) has no unknown in the constraints: in them it would take
            # the value that lifts them off the others
            proj = ColumnProjector.build(exclusions, active_mask, M if precondition else None, n_active,
                                         no_data=no_data, information=information)
            information = None
            if x0_solver is not None:
                proj.apply(x0_solver)
            logger.info(f"Column constraints: {proj} (the solver runs on A P: no row, no weight)")
        logger.info(f"Solving least squares for {n_active} unknowns with {A_shape[0]} equations (solver={solver}).")
        A_csr = A
        del A
        # x0_solver is a private temporary: hand it to lsqr_inplace as the
        # solution buffer (x0_owned) instead of letting it copy it.
        _x0_owned = [x0_solver]
        del x0_solver
        # lsqr_inplace (bit-identical to scipy's lsqr, in-place vector
        # updates) reads b exactly once; hand it over without keeping a
        # reference so the solver can release the m-length vector for the
        # rest of the solve. LSMR (scipy's, recorded) reads b in place and
        # keeps it. The final residual needs b after the solve: LSQR's copy
        # is parked on disk (never in memory) in scratch_dir; without it
        # (none given, or the write failed) the residuals are NaN.
        _b_owned = [b]
        del b
        history = SolveHistory()
        solve_kw = dict(atol=atol, btol=btol, damp=damp, conlim=conlim, iter_lim=iter_lim, history=history)
        if gradient != 'recomputed':
            if solver != 'cgls':
                raise ValueError(f"gradient={gradient!r} is CGLS's; the solver is {solver!r}")
            solve_kw['gradient'] = gradient           # (:func:`~selfcal.core.cgls.cgls`)
        watch = None
        if stop is not None or monitor is not None:
            watch = Watch(stop=stop, monitor=monitor, ref_shape=ref_shape, sky_names=sky_names, history=history,
                          damp=damp)
            solve_kw['watch'] = watch
        _active = (ActiveColumns(active_mask) if active_mask is not None and (snapshot is not None or watch is not None)
                   else None)
        if snapshot is not None:
            # The iterate as the solution it would be if the solve ended here: the end below converts
            # it as Iterate.read does (x * M, then the active columns into the full layout).
            _settings = dict(method=solver, atol=atol, btol=btol, conlim=conlim, damp=damp,
                             iteration_limit=_iteration_limit(solver, iter_lim, A_shape), rows=int(A_shape[0]),
                             columns=int(A_shape[1]))

            def _on_iteration(itn, x_iter):
                x_sol = _as_solution(x_iter, exact=True)
                if proj is not None:                     # the column constraints imposed again, as the end does
                    x_sol = np.array(x_sol, copy=True)
                    proj.apply(x_sol)
                snapshot(Iterate(itn, x_sol, scale=M, active=_active, num_cols=num_cols,
                                 estimates=history.last(), settings=_settings,
                                 cast=np.float32 if use_float32 else None))
            solve_kw.update(callback=_on_iteration, callback_every=int(snapshot_every))

        def _rhs():
            # The right-hand side the solver started from (LSQR's parked copy, None when it could
            # not be parked; LSMR keeps its own, or parks it too when deflating, which changes it).
            if _b_kept is not None:
                return _b_kept if _b_kept.available else None
            return _b_owned[0]

        def _watch(operator):
            if watch is not None:
                watch.bind(operator, _rhs, scale=M, active=_active, num_cols=num_cols)

        num_sky = int(ref_shape[0]) * int(ref_shape[1])
        first = active_mask[:num_sky] if active_mask is not None else None   # the first sky term's columns solved
        n_first = num_sky if first is None else int(np.count_nonzero(first))
        chi2 = [None]

        def _finish(matvec, result, t_solve, op0=None, passes=None):
            # The solve's wall time, then |b - A x| with one product of the
            # operator the solver ran on (the scaled A, the scaled x).
            wall = time.perf_counter() - t_solve
            b_ref = _rhs()
            squares = None
            wanted = chi_squared is not None and b_ref is not None and 0 < n_first <= A_shape[1]
            t0 = time.perf_counter()
            if passes is not None and b_ref is not None:     # no row-length vector: A x made a piece at a time
                rr, bb, _g = passes.residual_norms(result[0], b_ref)
                residual = (sqrt(rr), sqrt(bb))
                if wanted:                                   # the rows' squared residuals summed a piece at a time
                    t0 = time.perf_counter()
                    chi2[0] = passes.first_block_sums(result[0], b_ref, n_first, min(int(chi_squared), A_shape[0]))
            else:
                if wanted and op0 is not None:
                    squares = np.empty(A_shape[0], dtype=op0.dtype)
                residual = _true_residual(matvec, result[0], b_ref, squares)
            del b_ref
            if squares is not None:
                t0 = time.perf_counter()
                chi2[0] = _first_block_sums(op0, squares, n_first, min(int(chi_squared), A_shape[0]))
                del squares
            if chi2[0] is not None:
                logger.info(f"Chi-squared per sky pixel: {time.perf_counter() - t0:.1f} s "
                            f"(sum {float(chi2[0].sum(dtype=np.float64)):.6e})")
            rec = _record(solver, result, history, residual, atol=atol, btol=btol, damp=damp, conlim=conlim,
                          iter_lim=iter_lim, shape=A_shape, wall_s=wall)
            if watch is not None:
                watch.finish(rec)
            return rec

        defl = None

        def _as_solution(y, exact=False):
            # The solution an iterate of the solver stands for (itself, unless deflating); exact: with
            # the part in the deflated space solved again against it (one float64 pass over the matrix).
            if defl is None:
                return y
            x_full = defl.full(y)
            if exact:
                b_ref = _rhs()
                if b_ref is not None:
                    defl.resolve(x_full, b_ref)
            return x_full

        def _solve(op, storage):
            # Run the solver on the column-scaled operator op (the matrix storage behind it: storage),
            # deflated when asked; returns (the solver's result with the solution first, the record).
            nonlocal defl, proj
            shift_kept = None
            responses = None                                # Deflate(direct=False): the setup that made the constraints
            if products64:
                op = _in_float64(op if hasattr(op, 'matvec') else aslinearoperator(op))
            op0 = op if hasattr(op, 'matvec') else aslinearoperator(op)
            if deflate is not None:
                # The deflation first: with Deflate(exclude=) its setup adds the degenerate directions' sky shapes to
                # the column constraints, which the operator and the solution must then apply.
                t0 = time.perf_counter()
                defl = Deflation(storage, _b_owned[0], scale=M, active_mask=active_mask, ref_shape=ref_shape,
                                 sky_names=sky_names, settings=deflate, threads=n_threads, projector=proj,
                                 signatures=sig, held=held_s, products=np.float64 if products64 else None)
                if defl.projector is not proj:
                    proj = defl.projector
                    logger.info(f"Column constraints with the deflation's additions: {proj}")
                if not defl.direct:
                    # The offset responses alone: the constraints are made, and the solver runs on every unknown
                    # (the plain solve under the column constraints; a start is put in the allowed subspace).
                    responses, defl = defl, None
                    if _x0_owned[0] is not None:
                        proj.apply(_x0_owned[0])
            if proj is not None:
                op = proj.wrap(op0)
            _watch(op)
            kw, solver_op, setup_s = solve_kw, op, None
            if defl is not None:
                defl.bind(op, storage)
                _x0_owned[0] = defl.start(_b_owned[0], _x0_owned[0])
                setup_s = time.perf_counter() - t0
                solver_op = defl.operator()
                # LSQR / LSMR: the Lanczos vectors are kept in the complement of the space as well (constrain);
                # CGLS: the two projections alone (its gradients stay there by construction; the guard on top of
                # P^T was found to let a float32 solve drift far past convergence), except with the gradient by
                # recurrence, which no projection renews: a part of the gradient outside the complement would
                # grow from iteration to iteration, so the recurrence's gradient is kept there (constrain).
                guard = solver != 'cgls' or solve_kw.get('gradient') == 'recurrence'
                kw = dict(solve_kw, constrain=defl.constrain if guard else None)
                if solver == 'cgls':
                    # CGLS measures its residual against the deflated right-hand side b - B x_c, which start() has just
                    # made in b's buffer: parked on disk when the solve can reach a refresh, each refresh reads it back
                    # a piece at a time; without that copy a refresh makes it again from the parked original (a new
                    # m-vector and one float64 pass over the matrix). The same bits either way.
                    if (_rhs() is not None and _b_owned[0].dtype == np.dtype(op.dtype)
                            and (iter_lim is None or iter_lim >= REFRESH)):
                        shift_kept = ParkedVector(_b_owned[0], scratch_dir,
                                                  label='the deflated right-hand side (for the refresh)',
                                                  without='each refresh makes it again from the original')
                    kw['refresh'] = ((lambda: shift_kept) if shift_kept is not None and shift_kept.available else
                                     lambda: (None if _rhs() is None else defl.shifted(_rhs(), np.dtype(op.dtype))))
                if watch is not None:
                    kw['watch'] = (lambda itn, y, istop, tests:
                                   watch(itn, _as_solution(y) if any(watch._due(itn).values()) else y, istop, tests))
            release_free_memory('before the iterations')     # what the build and the deflation setup freed
            t_solve = time.perf_counter()
            try:
                result = _run_solver(solver_op, _b_owned, _x0_owned, solver, **kw)
                if defl is not None:
                    result = (_as_solution(result[0], exact=True),) + tuple(result[1:])
                record = _finish(op.matvec if hasattr(op, 'matvec') else op.dot, result, t_solve, op0,
                                 getattr(op, 'row_passes', None))
                if products64:
                    record.products = 'float64'
                if responses is not None:
                    record.deflation = responses.summary_json()
                    record.deflation_s = responses.setup_s
                if defl is not None:
                    record.deflation = defl.summary_json()
                    record.deflation_s = setup_s
                    d = defl.summary()
                    logger.info(f"Deflation: {defl.kept} directions solved directly (setup {setup_s:.1f} s): they took "
                                f"{d['coarse_residual_drop']:.4e} off |b|^2 at the start; the final re-solve of them "
                                f"changed them by {defl.resolve_change:.1e} (relative)")
            finally:
                if defl is not None:
                    defl.close()
                if responses is not None:
                    responses.close()
                if shift_kept is not None:
                    shift_kept.discard()
            return result, record

        _b_kept = (ParkedVector(_b_owned[0], scratch_dir, label='the right-hand side (for the true residual)')
                   if solver in ('lsqr', 'cgls') or deflate is not None else None)
        if not row_vectors:
            if not _b_kept.available:
                raise RuntimeError(f"row_vectors=False: the right-hand side could not be parked ({_b_kept.reason})")
            _b_owned[0] = None                       # only its parked copy is read from here on
        if solver == 'cgls':
            solve_kw.update(refresh=_rhs, vectors=vdt)
        elif vdt is not None:
            solve_kw['vectors'] = vdt
        try:
            if is_block or is_split or is_table:
                op = (_make_table_operator(A_csr, n_threads, promote=promote, row_vectors=row_vectors) if is_table else
                      _make_parallel_operator_colsplit(A_csr, n_threads, A_csr.nranges, promote=promote)
                      if is_split else
                      _make_parallel_operator_blocks(A_csr, n_threads, a_owned=a_owned, promote=promote))
                try:
                    with threadpool_limits(limits=1, user_api='blas'):
                        result, record = _solve(op, storage_of(op, A_csr) if deflate is not None else None)
                finally:
                    for _ex_name in ('_executor', '_rmatvec_executor', '_rowsplit_executor'):
                        if getattr(op, _ex_name, None) is not None:
                            getattr(op, _ex_name).shutdown(wait=False)
            elif n_threads > 1:
                op = _make_parallel_operator(A_csr, n_threads, promote=promote)
                try:
                    with threadpool_limits(limits=1, user_api='blas'):
                        result, record = _solve(op, A_csr)
                finally:
                    op._executor.shutdown(wait=False)
                    if getattr(op, '_rmatvec_executor', None) is not None:
                        op._rmatvec_executor.shutdown(wait=False)
            else:
                result, record = _solve(A_csr if deflate is None else aslinearoperator(A_csr), A_csr)
        finally:
            if _b_kept is not None:
                _b_kept.discard()
        del _b_owned
        x_solver = result[0]
        del result, A_csr
        if proj is not None:
            proj.apply(x_solver)
        if use_float32 and not products64 and x_solver.dtype != np.float32:
            # The solution in the products' precision, whatever the solver's vectors (the cal's dtype).
            x_solver = x_solver.astype(np.float32)
        if precondition:
            x_solver = x_solver * M
        if active_mask is not None:
            x = np.zeros(num_cols, dtype=x_solver.dtype)
            x[active_mask] = x_solver
        else:
            x = x_solver
        if chi_squared is not None:
            chi2_map = None
            if chi2[0] is not None:
                chi2_map = np.zeros(num_sky, dtype=np.float32)
                chi2_map[slice(None) if first is None else first] = chi2[0]
            return x, record, chi2_map
        return (x, record) if return_record else x

    # ---- Legacy path: A is a COO. apply_lsqr does the compaction itself.
    if exclusions or signatures:
        raise NotImplementedError('column constraints (exclusions, signatures) need the CSR or block system setup_lsqr builds, not the COO path')
    num_cols = A.shape[1]

    # --- Fused preprocessing: column elimination + float32 + preconditioning + CSR ---
    col_nnz = np.bincount(A.col, minlength=num_cols)
    active_mask = col_nnz > 0
    num_active = int(np.sum(active_mask))

    if num_active < num_cols:
        logger.info(f"Eliminating {num_cols - num_active} zero columns ({num_active}/{num_cols} active)...")
        col_map = np.full(num_cols, -1, dtype=A.col.dtype)
        col_map[active_mask] = np.arange(num_active, dtype=A.col.dtype)
        new_col = col_map[A.col]
        x0_compressed = x0[active_mask] if x0 is not None else None
    else:
        new_col = A.col
        x0_compressed = x0
        active_mask = None
    x0 = None  # release the full-layout x0 (see fast-path comment)

    n_active = num_active if active_mask is not None else num_cols

    if use_float32:
        logger.info("Downcasting to float32 for faster SpMV...")
        # setup_lsqr workers always emit float32 for sub_data_vec, so A.data
        # is already f32 in production; skip the redundant nnz-sized f32 copy
        # (4 bytes per nonzero — tens of GB at production nnz ~1e10).
        if A.data.dtype == np.float32:
            data = A.data
        else:
            data = A.data.astype(np.float32)
        # Drop the f64 b reference once the f32 cast exists (caller already
        # released self.b; this releases the local f64 reference — 8 bytes
        # per equation, e.g. ~80 GB at ~1e10 equations).
        _b_in = b
        b = _b_in.astype(np.float32)
        del _b_in
        if x0_compressed is not None and not keep64:
            x0_compressed = x0_compressed.astype(np.float32)
    else:
        data = A.data

    if precondition:
        logger.info("Applying column-norm preconditioning...")
        # Chunked float32 accumulation of column-squared-norms.
        # Avoids materializing the full nnz-sized f64 (data**2) temp (8 bytes
        # per nonzero — e.g. ~56 GB at nnz ~7e9). f32 sum is safe: max per-column sum is bounded
        # (max data ~10 from apply_weight * max ~17k contributors ~1.7M, << f32 max 3.4e38).
        chunk_size = 64_000_000  # ~256 MB per chunk at f32
        col_sq_norm = np.zeros(n_active, dtype=np.float32)
        for start in range(0, data.size, chunk_size):
            stop = min(start + chunk_size, data.size)
            d_chunk = data[start:stop]
            c_chunk = new_col[start:stop]
            col_sq_norm += np.bincount(c_chunk, weights=d_chunk * d_chunk, minlength=n_active).astype(np.float32)
        col_norms = np.sqrt(col_sq_norm)
        col_norms[col_norms == 0] = 1.0
        M_inv = col_norms
        M = 1.0 / M_inv
        # Chunked in-place gather-multiply: avoids two full-nnz transients
        # (the M[new_col] gather and the .astype(data.dtype) copy, ~4 bytes
        # per nonzero each — e.g. ~52 GB combined at production nnz). M values are tiny
        # (n_active entries), so per-chunk gather is cheap.
        chunk_size = 64_000_000  # ~256 MB per chunk at f32
        for start in range(0, data.size, chunk_size):
            stop = min(start + chunk_size, data.size)
            data[start:stop] *= M[new_col[start:stop]].astype(data.dtype, copy=False)
        x0_solver = x0_compressed * M_inv.astype(x0_compressed.dtype) if x0_compressed is not None else None
    else:
        M = None
        x0_solver = x0_compressed

    # Bind the row array + shape locally so we can drop the COO container immediately
    # after CSR build. Caller already released its reference (see Calibrator.apply_lsqr);
    # this lets the COO's row/col/data arrays (~12-16 bytes per nonzero —
    # e.g. ~140 GB at nnz ~1e10) be freed as soon as CSR construction
    # finishes. row/col are scipy properties without deleters, so we
    # drop A itself after rebinding row locally.
    A_row = A.row
    A_shape = A.shape
    del A
    logger.info(f"Solving least squares for {n_active} unknowns with {A_shape[0]} equations (solver={solver}).")
    A_csr = coo_matrix((data, (A_row, new_col)), shape=(A_shape[0], n_active)).tocsr()
    del data, new_col, A_row

    # --- Build parallel operator or use CSR directly ---
    # scipy's lsqr (the legacy path's solver) has no hook: its history stays
    # empty. Neither solver here overwrites b, so the final residual reads it.
    history = SolveHistory() if solver in ('lsmr', 'cgls') else None

    def _solve_coo(Aop):
        t0 = time.perf_counter()
        if solver == 'lsmr':
            res = lsmr(Aop, b, x0=x0_solver, show=True, atol=atol, btol=btol, damp=damp, conlim=conlim,
                       maxiter=iter_lim, history=history)
        elif solver == 'cgls':
            res = cgls(Aop, b.copy(), x0=x0_solver, show=True, atol=atol, btol=btol, damp=damp, conlim=conlim,
                       iter_lim=iter_lim, history=history, refresh=lambda: b,
                       vectors=np.float64 if vdt is None else vdt)
        else:
            res = lsqr(Aop, b, x0=x0_solver, show=True, atol=atol, btol=btol, damp=damp, conlim=conlim,
                       iter_lim=iter_lim)
        wall = time.perf_counter() - t0
        matvec = Aop.matvec if isinstance(Aop, LinearOperator) else Aop.dot
        rec = _record(solver, res, history or SolveHistory(), _true_residual(matvec, res[0], b), atol=atol,
                      btol=btol, damp=damp, conlim=conlim, iter_lim=iter_lim, shape=Aop.shape, wall_s=wall)
        return res, rec

    if n_threads > 1:
        op = _make_parallel_operator(A_csr, n_threads)
        try:
            with threadpool_limits(limits=1, user_api='blas'):
                result, record = _solve_coo(op)
        finally:
            op._executor.shutdown(wait=False)
            if getattr(op, '_rmatvec_executor', None) is not None:
                op._rmatvec_executor.shutdown(wait=False)
    else:
        result, record = _solve_coo(A_csr)
    x_solver = result[0]
    del A_csr
    if use_float32 and x_solver.dtype != np.float32:
        x_solver = x_solver.astype(np.float32)

    # --- Undo preconditioning ---
    if precondition:
        x_solver = x_solver * M

    # --- Expand back to full column space ---
    if active_mask is not None:
        x = np.zeros(num_cols, dtype=x_solver.dtype)
        x[active_mask] = x_solver
    else:
        x = x_solver

    if chi_squared is not None:
        return x, record, None
    return (x, record) if return_record else x
