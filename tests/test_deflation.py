"""Deflation of the smooth sky patterns (selfcal.core.deflation; ``sc.Fit(deflate=sc.Deflate(...))``).

A deflated solve takes each sky term's smooth patterns together with the offsets that absorb them best,
solves the least squares along them directly, and iterates on the rest. It must reach THE least-squares
solution (the same one a plain solve reaches, its gauge included when the gauge lies in the space; the
same fit to the data otherwise), reach it in fewer iterations when the large scales are what is slow,
work on compacted and uncompacted systems, in float32 and float64, with LSQR and LSMR, from a warm
start, with monitors and snapshots that see the solution, and stay put past convergence. Through the
API: the setting is part of the fingerprint only when given, the plan says what it does, and the cal,
the action's record and the log say what it did.
"""
import json
import os
import shutil
import sys
import tempfile

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import selfcal as sc  # noqa: E402
from selfcal import _state  # noqa: E402
from selfcal.config import ConfigError  # noqa: E402
from selfcal.core.deflation import Deflation, axis_functions  # noqa: E402
from selfcal.core.monitor import SmoothFit  # noqa: E402
from selfcal.core.snapshots import ActiveColumns, Iterate  # noqa: E402
from selfcal.core.solve import apply_lsqr  # noqa: E402
from selfcal.io.calfile import CalFile  # noqa: E402
from selfcal.run import products  # noqa: E402
from tests.synthetic_exposures import DET, N_CHUNK_SIDE, REF_ARCSEC, write_exposures  # noqa: E402

pytestmark = pytest.mark.filterwarnings('ignore:overflow encountered in cast:RuntimeWarning')


# =================================================================== systems
def _chunk_system(h=24, w=24, frames=60, chunks=4, scalar=True, seed=1):
    """A sky of h x w pixels seen by frames of 8 rows x 16 columns at random places; each frame has a
    constant and a slope in x per 4-column chunk, a mean-zero anchor on its constants and (``scalar``) a
    per-frame scalar. Exact gauges: the sky's mean against the scalars, and the sky's x-plane (absorbed
    exactly by the per-chunk slopes). Returns (A full layout csr, b, the number of sky columns)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    sky = (0.7 * (yy / h) + 0.4 * (xx / w) ** 2 + 0.05 * rng.normal(size=(h, w))).ravel()
    npix = h * w
    off0 = npix
    sc0 = off0 + frames * chunks * 2
    rows, cols, vals, b = [], [], [], []
    r = 0
    for f in range(frames):
        y0, x0 = rng.integers(0, h - 8), rng.integers(0, w - 16)
        for yy_ in range(8):
            for xx_ in range(16):
                p = (y0 + yy_) * w + (x0 + xx_)
                c = xx_ * chunks // 16                 # the frame's 16 columns in `chunks` chunks (4-px chunks by default)
                ci = off0 + (f * chunks + c) * 2
                rows += [r, r, r]
                cols += [p, ci, ci + 1]
                vals += [1.0, 1.0, (xx_ % 4 - 1.5) / 1.5]
                if scalar:
                    rows.append(r)
                    cols.append(sc0 + f)
                    vals.append(1.0)
                b.append(sky[p] + 0.2 * np.sin(f) + 0.01 * rng.normal())
                r += 1
        for c in range(chunks):
            rows.append(r)
            cols.append(off0 + (f * chunks + c) * 2)
            vals.append(1.0)
        b.append(0.0)
        r += 1
    n = sc0 + (frames if scalar else 0)
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, n)), np.asarray(b), npix, (h, w)


def _near_null_system(H=16, W=24, weak=0.005, noise=0.05, seed=0):
    """Frames that each cover most of ONE pixel column, with an offset per frame: a sky varying along x is
    absorbed by the offsets and fixed only by weak cross-frames (one per row): near-null smooth patterns
    along x (as in test_monitor). Returns (A full layout csr, b, the number of sky columns, the grid)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    xt, yt = (xx - (W - 1) / 2) / ((W - 1) / 2), (yy - (H - 1) / 2) / ((H - 1) / 2)
    sky = 0.8 * xt + 0.5 * yt + 0.3 * xt ** 2 + 0.05 * rng.normal(size=(H, W))
    frames = []
    for x in range(W):
        for _ in range(3):
            frames.append(([(y, x) for y in np.sort(rng.choice(H, size=H * 3 // 4, replace=False))], 1.0))
    for y in range(H):
        frames.append(([(y, x) for x in range(W)], weak))
    nf = len(frames)
    offsets = rng.normal(size=nf)
    rows, cols, vals, b = [], [], [], []
    r = 0
    for f, (pix, w) in enumerate(frames):
        for (y, x) in pix:
            rows += [r, r]
            cols += [y * W + x, H * W + f]
            vals += [w, w]
            b.append(w * (sky[y, x] + offsets[f] + noise * rng.normal()))
            r += 1
    for f in range(nf):
        rows.append(r)
        cols.append(H * W + f)
        vals.append(1.0 / np.sqrt(nf))
    b.append(0.0)
    r += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, H * W + nf)), np.asarray(b), H * W, (H, W)


def _shared_system(frames=500, shared=16, seed=3, **kw):
    """The chunk system plus ``shared`` offsets every frame uses: one per frame-local column ``xx_``, the
    same unknown in all frames (a detector-fixed column pattern), with a fixed pattern added to the
    data. Each shared unknown couples to every frame's columns: in the offsets' normal matrix it is a
    hub. Returns (A, b, number of sky columns, grid, number of shared columns)."""
    A, b, npix, grid = _chunk_system(frames=frames, seed=seed, **kw)
    pattern = 0.1 * np.sin(np.arange(shared) * 0.9)
    n = A.shape[1]
    coo = A.tocoo()
    rows, cols, vals = list(coo.row), list(coo.col), list(coo.data)
    b = b.copy()
    # the data rows come in the frame order of _chunk_system: 8 x 16 pixels then one anchor row per frame
    r = 0
    for _f in range(frames):
        for yy_ in range(8):
            for xx_ in range(16):
                rows.append(r)
                cols.append(n + xx_ % shared)
                vals.append(1.0)
                b[r] += pattern[xx_ % shared]
                r += 1
        r += 1
    A2 = sp.csr_matrix((vals, (rows, cols)), shape=(A.shape[0], n + shared))
    return A2, b, npix, grid, shared

CHUNK = _chunk_system()
NEAR_NULL = _near_null_system()


@pytest.fixture(scope='module', autouse=True)
def scratch(tmp_path_factory):
    global _SCRATCH
    _SCRATCH = str(tmp_path_factory.mktemp('scratch'))
    yield _SCRATCH
    assert os.listdir(_SCRATCH) == []                   # every parked copy was removed


_SCRATCH = None


def _solve(system, deflate=None, compact=True, iter_lim=400, solver='lsqr', n_threads=1, float32=False,
           x0=None, **kw):
    A, b, _, grid = system
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    Ause = A[:, active].tocsr() if compact else A.tocsr()
    opts = dict(ref_shape=grid, atol=0.0, btol=0.0, conlim=0.0, damp=0.0, solver=solver, n_threads=n_threads,
                use_float32=float32, iter_lim=iter_lim, active_mask=active if compact else None,
                num_cols_full=A.shape[1] if compact else None, return_record=True, scratch_dir=_SCRATCH,
                sky_names=('sky',))
    opts.update(kw)
    return apply_lsqr(Ause.copy(), b.copy(), x0=None if x0 is None else x0.copy(), deflate=deflate, **opts)


def _converged(system, solver='lsqr'):
    """The least-squares solution plain LSQR from zero converges to: the minimum-norm one in the solver's
    column-scaled unknowns (a dense SVD solve of the small system), in the full layout."""
    A, b, _, _ = system
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    Ac = A[:, active].toarray()
    cn = np.sqrt((Ac * Ac).sum(axis=0))
    y = np.linalg.lstsq(Ac / cn, b, rcond=1e-12)[0]
    x = np.zeros(A.shape[1])
    x[active] = y / cn
    return x


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# =================================================================== offsets many frames share (hub columns)
def test_offsets_shared_by_every_frame_are_eliminated_by_a_schur_complement(caplog):
    """A column pattern every frame shares turns the offsets' normal matrix into one connected block
    (500 frames x 9 columns + 16 shared: above the dense limit). The shared columns are hubs: eliminated
    by a Schur complement, the blocks stay per frame, the pairing is exact, and the deflated solve
    reaches plain least squares' solution (gauges included)."""
    import logging
    A, b, npix, grid, shared = _shared_system()
    system = (A, b, npix, grid)
    x_plain = _converged(system)
    with caplog.at_level(logging.INFO, logger='selfcal.core.deflation'):
        x, rec = _solve(system, deflate=sc.Deflate(3, basis='polynomial'), iter_lim=600)
    assert _rel(x, x_plain) < 1e-7
    d = json.loads(rec.deflation)
    assert d['pairing_residual'] < 1e-10 and d['resolve_change'] < 1e-6
    msg = [m for m in caplog.messages if 'offset response solved' in m]
    assert msg and f'{shared} columns shared by many frames eliminated by a Schur complement' in msg[0]
    assert 'on 2500 blocks (largest 5,' in msg[0]   # per frame: the 4 constants + the scalar; the 4 slopes alone (orthogonal)


def test_the_schur_path_solves_the_normal_equations_exactly(monkeypatch):
    """On a small shared system, forced through the Schur path by a low dense limit: G X = R to rounding,
    and the same as the dense pseudo-inverse's G X."""
    import selfcal.core.deflation as D
    A, b, npix, grid, shared = _shared_system(frames=40)
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    Ac = A[:, active].tocsr()
    off = Ac[:, npix:]
    G = (off.T @ off).tocsr()
    G.sum_duplicates()
    rng = np.random.default_rng(0)
    R = rng.normal(size=(G.shape[0], 3))
    R = G @ R                                             # a consistent right-hand side
    X_dense, info_dense = D._block_pinv_solve(G, R)
    assert 'hubs' not in info_dense                       # one block of 376 columns: dense, no hub
    monkeypatch.setattr(D, '_DENSE_BLOCK', 16)
    X_schur, info = D._block_pinv_solve(G, R)
    assert info['hubs'] == shared and info['largest'] <= 9 and info['blocks'] >= 40     # per frame: at most 9 columns
    assert np.linalg.norm(G @ X_schur - R) < 1e-9 * np.linalg.norm(R)
    assert np.linalg.norm(G @ X_schur - G @ X_dense) < 1e-9 * np.linalg.norm(R)


def _one_search(G):
    """The components of one scipy search over the whole graph, numbered as the deflation numbers them."""
    from scipy.sparse.csgraph import connected_components
    count, labels = connected_components(G, directed=False)
    first = np.full(count, G.shape[0], dtype=np.int64)
    np.minimum.at(first, labels, np.arange(G.shape[0]))
    rank = np.empty(count, dtype=labels.dtype)
    rank[np.argsort(first, kind='stable')] = np.arange(count, dtype=labels.dtype)
    return count, rank[labels]


def test_the_component_search_joins_its_pieces_through_the_shared_columns():
    """The components found with columns set aside and joined through their rows are those of one search over the
    whole graph, labels included, for random symmetric graphs (blocks, isolated columns, columns coupled to many
    others) and any set of columns set aside: none, the default (by coupling count), random ones, all."""
    import selfcal.core.deflation as D
    rng = np.random.default_rng(3)
    for trial in range(8):
        n = int(rng.integers(50, 400))
        parts = []
        for _ in range(int(rng.integers(1, 12))):
            k = int(rng.integers(2, 30))
            idx = rng.choice(n, size=k, replace=False)
            m = int(rng.integers(1, 3 * k))
            parts.append((idx[rng.integers(0, k, m)], idx[rng.integers(0, k, m)]))
        if trial % 2:                                     # a few columns coupled to many others
            hub = rng.choice(n, size=3, replace=False)
            others = rng.choice(n, size=n // 3, replace=False)
            parts.append((np.repeat(hub, others.size), np.tile(others, hub.size)))
        r = np.concatenate([p[0] for p in parts] + [np.arange(n)])
        c = np.concatenate([p[1] for p in parts] + [np.arange(n)])
        G = sp.coo_matrix((np.ones(r.size), (r, c)), shape=(n, n)).tocsr()
        G = (G + G.T).tocsr()
        G.sum_duplicates()
        want = _one_search(G)
        for shared in ([], None, np.sort(rng.choice(n, size=n // 10, replace=False)), np.arange(n)):
            got = D._components(G, shared)
            assert got[0] == want[0]
            assert np.array_equal(got[1], want[1])


def test_the_block_solve_is_the_same_with_one_search_over_the_whole_graph(monkeypatch):
    """The shared-column system's block solve with the shared columns set aside in the component search, and with
    one search over the whole graph: the same solution, bit for bit."""
    import selfcal.core.deflation as D
    A, b, npix, grid, shared = _shared_system(frames=40)
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    off = A[:, active].tocsr()[:, npix:]
    G = (off.T @ off).tocsr()
    G.sum_duplicates()
    R = G @ np.random.default_rng(1).normal(size=(G.shape[0], 3))
    monkeypatch.setattr(D, '_DENSE_BLOCK', 16)
    X0, info0 = D._block_pinv_solve(G, R)
    monkeypatch.setattr(D, '_components', _one_search)
    X1, info1 = D._block_pinv_solve(G, R)
    assert info0['hubs'] == shared
    assert all(info1[k] == info0[k] for k in ('blocks', 'largest', 'zero_eigenvalues', 'hubs'))
    assert np.array_equal(X1, X0)


def test_the_schur_path_stays_put_past_convergence():
    """The shared-column system far past its convergence (~125 iterations), CGLS at a fixed count: the solution
    stays at plain least squares' (a response with a null-space component would let it drift: the Schur
    path returns the minimum-norm one)."""
    A, b, npix, grid, _ = _shared_system()
    system = (A, b, npix, grid)
    x_plain = _converged(system)
    x, _rec = _solve(system, deflate=sc.Deflate(3, basis='polynomial'), iter_lim=1000, solver='cgls')
    assert _rel(x, x_plain) < 1e-7


@pytest.mark.parametrize('float32', [False, True])
def test_cgls_refresh_reads_the_parked_deflated_right_hand_side(monkeypatch, float32):
    """A deflated CGLS solve parks the deflated right-hand side once (start() makes it in b's buffer) and its residual
    refresh reads that copy instead of making it again with a pass over the matrix: the same bits as a solve whose
    copy could not be parked (every 50 iterations a new one, from the parked original)."""
    import selfcal.core.solve as solve_mod
    made = []
    shifted = Deflation.shifted
    monkeypatch.setattr(Deflation, 'shifted', lambda self, *a, **k: made.append(1) or shifted(self, *a, **k))
    opts = dict(deflate=sc.Deflate(3, basis='polynomial'), iter_lim=120, solver='cgls', float32=float32)
    x, rec = _solve(CHUNK, **opts)
    assert made == []                                    # the two refreshes read the parked copy
    parked = solve_mod.ParkedVector
    monkeypatch.setattr(solve_mod, 'ParkedVector', lambda vec, directory, label='', **k:
                        parked(vec, None if 'deflated' in label else directory, label=label, **k))
    x0, rec0 = _solve(CHUNK, **opts)
    assert len(made) == 2                                # iterations 50 and 100 made it again
    assert np.array_equal(x, x0) and np.isfinite(rec.true_residual) and rec.true_residual == rec0.true_residual


# =================================================================== the method
def test_the_deflated_solution_is_the_least_squares_solution_gauge_included():
    """Polynomial patterns contain both exact gauges of the chunk system (the sky's mean against the
    scalars, the x-plane against the slopes): the deflated solve reaches plain LSQR's solution itself."""
    x_plain = _converged(CHUNK)
    x, rec = _solve(CHUNK, deflate=sc.Deflate(3, basis='polynomial'))
    assert _rel(x, x_plain) < 1e-7
    d = json.loads(rec.deflation)
    assert d['patterns'] == 16 and d['gauges'] == 2 and d['kept'] == 14
    assert d['pairing_residual'] < 1e-10 and d['nullness_min'] < 1e-8 and d['resolve_change'] < 1e-6
    assert rec.deflation_s is not None and rec.deflation_s >= 0
    assert 'deflation' in rec.attrs() and 'deflation_s' in rec.attrs()


def test_the_cosine_patterns_recognise_a_plane_gauge_whole():
    """Cosines alone contain the x-plane gauge only in part (the solve would drift along it once
    converged); the low-degree polynomials every basis includes put it in the space whole: the same
    solution, gauge included, and it stays there far past convergence."""
    x_plain = _converged(CHUNK)
    for n in (150, 1500):
        x, rec = _solve(CHUNK, deflate=sc.Deflate(3), iter_lim=n)
        d = json.loads(rec.deflation)
        assert d['patterns'] == 16 + 5 and d['gauges'] == 2
        assert _rel(x, x_plain) < 1e-7, n


def test_patterns_bounded_by_their_total_degree():
    """Deflate(total=True): the products with a + b <= order alone (with the polynomial basis, the polynomials of total
    degree at most order), the low-degree polynomials added only where the set lacks them; the same least-squares
    solution, both gauges of the chunk system recognised; the default left out of the encoding."""
    assert sc.Deflate(6, basis='polynomial', total=True).patterns_per_term == 28
    assert sc.Deflate(3, basis='polynomial', total=True).patterns_per_term == 10
    assert sc.Deflate(1, basis='polynomial', total=True).patterns_per_term == 3 + 3      # + x^2, x y, y^2
    assert sc.Deflate(3, total=True).patterns_per_term == 10 + 5                         # cosines + the 5 polynomials
    assert 'total' not in sc.Deflate(4).to_dict() and sc.Deflate(4, total=True).to_dict()['total'] is True
    with pytest.raises(ConfigError, match='total'):
        sc.Deflate(4, total=1)
    x_plain = _converged(CHUNK)
    x, rec = _solve(CHUNK, deflate=sc.Deflate(3, basis='polynomial', total=True))
    assert _rel(x, x_plain) < 1e-7
    d = json.loads(rec.deflation)
    labels = sorted(lbl.split(':', 1)[1] for lbl in d['pattern_labels'])
    assert labels == sorted(f'{a},{c}' for a in range(4) for c in range(4) if a + c <= 3)
    assert d['patterns'] == 10 and d['total'] is True and d['gauges'] == 2
    for n in (1, 2):                                       # order below 2: the missing quadratics are added, once each
        x, rec = _solve(CHUNK, deflate=sc.Deflate(n, basis='polynomial', total=True))
        d = json.loads(rec.deflation)
        assert d['patterns'] == 6 and len(set(d['pattern_labels'])) == 6, n
        assert _rel(x, x_plain) < 1e-7, n


def _x_gradient(x, system=NEAR_NULL):
    """The coefficient of x in the degree-2 fit of the sky of a full-layout solution."""
    A, b, npix, grid = system
    fit = SmoothFit(grid, ('sky',), degree=2, step=1)
    fit.bind(None)
    return float(fit.fit(Iterate(0, x[:npix], num_cols=npix))[0][1])


@pytest.mark.parametrize('solver', ['lsqr', 'lsmr'])
def test_the_large_scales_converge_in_far_fewer_iterations(solver):
    """On a system whose large scales along x are near-null, plain iterations are still far from the
    field-wide gradient after 15 iterations; the deflated solve has it (setup included: 2 passes)."""
    converged = _x_gradient(_converged(NEAR_NULL, solver=solver))
    plain = _x_gradient(_solve(NEAR_NULL, iter_lim=15, solver=solver)[0])
    x, rec = _solve(NEAR_NULL, deflate=sc.Deflate(4), iter_lim=15, solver=solver)
    assert abs(plain / converged - 1) > 0.1
    assert abs(_x_gradient(x) / converged - 1) < 1e-3
    assert json.loads(rec.deflation)['nullness_min'] < 0.05          # the slow patterns are near-null


def test_the_same_solution_compacted_or_not_and_with_threads():
    A, b, npix, grid = CHUNK
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    xc, rc = _solve(CHUNK, deflate=sc.Deflate(3, basis='polynomial'), iter_lim=60)
    xu, ru = _solve(CHUNK, deflate=sc.Deflate(3, basis='polynomial'), iter_lim=60, compact=False)
    xt, rt = _solve(CHUNK, deflate=sc.Deflate(3, basis='polynomial'), iter_lim=60, n_threads=3)
    assert np.all(xu[~active] == 0)                       # uncovered columns stay empty
    assert _rel(xu, xc) < 1e-9 and _rel(xt, xc) < 1e-9
    assert json.loads(ru.deflation)['columns'] == json.loads(rc.deflation)['columns'] == int(active.sum())


def test_float32_solves_reach_float32_precision_sooner():
    """In float32 the deflated solve reaches the solution to float32 precision in a fraction of the plain
    iterations. (Run far past convergence, float32 LSQR loses it again, deflated or not: an LSQR matter.)"""
    x64 = _converged(CHUNK)
    x32, rec = _solve(CHUNK, deflate=sc.Deflate(3), iter_lim=60, float32=True)
    plain = _solve(CHUNK, iter_lim=60, float32=True)[0]
    assert _rel(x32, x64) < 1e-5 < 1e-3 < _rel(plain, x64)


def test_stable_past_convergence():
    """Run far past convergence (the Krylov space of this small system is exhausted): the solution stays."""
    x_plain = _converged(CHUNK)
    for n in (200, 1500):
        x, rec = _solve(CHUNK, deflate=sc.Deflate(3, basis='polynomial'), iter_lim=n)
        assert _rel(x, x_plain) < 1e-7, n


def test_a_warm_start_at_the_solution_stays_there():
    A, b, npix, grid = CHUNK
    x_plain = _converged(CHUNK)
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    x, rec = _solve(CHUNK, deflate=sc.Deflate(2, basis='polynomial'), x0=x_plain, iter_lim=5)
    assert _rel(x, x_plain) < 1e-7
    assert abs(rec.history.arrays()['r1norm'][0] / np.linalg.norm(b - A @ x_plain) - 1) < 1e-8
    assert active.sum() > 0


def test_monitors_and_snapshots_see_the_solution():
    """A snapshot after k iterations is the solution of a k-iteration deflated solve; the monitors'
    true residual at a check is that solution's."""
    A, b, npix, grid = NEAR_NULL
    seen = {}

    def snap(it):
        seen[it.itn] = it.read(0, it.num_cols).copy()

    x10, _ = _solve(NEAR_NULL, deflate=sc.Deflate(3), iter_lim=10)
    x, rec = _solve(NEAR_NULL, deflate=sc.Deflate(3), iter_lim=20, snapshot=snap, snapshot_every=10,
                    monitor=sc.Monitor(10, gradient=True))
    assert sorted(seen) == [10]
    assert _rel(seen[10], x10) < 1e-10
    arr = rec.watch.arrays()
    assert list(arr['check_itn']) == [0, 10, 20]
    assert abs(arr['true_residual'][1] / np.linalg.norm(b - A @ x10) - 1) < 1e-8
    np.testing.assert_allclose(arr['residual_ratio'], 1, rtol=1e-6)       # the estimates are the full system's


def test_only_the_terms_asked_and_two_sky_terms():
    """Two sky terms (a line term whose coefficient varies from observation to observation): deflating
    both or only one reaches the least-squares solution."""
    A1, b, npix, grid = CHUNK
    rng = np.random.default_rng(3)
    A1 = A1.tocoo()
    coef = 0.2 + 1.6 * rng.random(A1.shape[0])
    sky = A1.col < npix
    rows = np.concatenate([A1.row, A1.row[sky]])
    cols = np.concatenate([np.where(sky, A1.col, A1.col + npix), A1.col[sky] + npix])
    vals = np.concatenate([A1.data, A1.data[sky] * coef[A1.row[sky]]])
    A2 = sp.csr_matrix((vals, (rows, cols)), shape=(A1.shape[0], A1.shape[1] + npix))
    system = (A2, b + 0.1 * coef * (b != 0), npix, grid)
    x_plain = _converged(system)
    for deflate in (sc.Deflate(3), sc.Deflate(3, terms=('continuum',))):
        x, rec = _solve(system, deflate=deflate, iter_lim=2000, sky_names=('continuum', 'line'))
        assert np.linalg.norm(A2 @ (x - x_plain)) / np.linalg.norm(A2 @ x_plain) < 1e-8
        assert json.loads(rec.deflation)['patterns'] == 21 * (2 if deflate.terms is None else 1)


def test_what_deflation_refuses():
    with pytest.raises(ValueError, match='undamped'):
        _solve(CHUNK, deflate=sc.Deflate(2), damp=0.1)
    A, b, npix, grid = CHUNK
    with pytest.raises(ValueError, match='COO'):
        apply_lsqr(A.tocoo(), b.copy(), ref_shape=grid, deflate=sc.Deflate(2), damp=0.0)
    with pytest.raises(ValueError, match="no sky term"):
        _solve(CHUNK, deflate=sc.Deflate(2, terms=('line',)))
    with pytest.raises(ConfigError, match='undamped'):
        sc.Fit(deflate=sc.Deflate(), damp=0.01)
    with pytest.raises(ConfigError):
        sc.Deflate(-1)
    with pytest.raises(ConfigError):
        sc.Deflate(2, basis='fourier')
    assert sc.Deflate(2, terms='continuum').terms == ('continuum',)
    with pytest.raises(ConfigError):
        sc.Deflate(2, storage='float16')
    with pytest.raises(ValueError, match="needs float32 products"):
        _solve(CHUNK, deflate=sc.Deflate(2, storage='float32'), iter_lim=5)
    for store, f32 in (('float64', True), (None, True), (None, False), ('float32', True)):
        x, rec = _solve(CHUNK, deflate=sc.Deflate(2, storage=store), float32=f32, iter_lim=5)
        assert json.loads(rec.deflation)['storage'] == ('float32' if (store == 'float32' or (store is None and f32)) else 'float64')
    assert sc.Deflate(3).patterns_per_term == 21 and sc.Deflate(3, basis='polynomial').patterns_per_term == 16
    assert sc.Deflate(1, basis='polynomial').patterns_per_term == 6 and sc.Deflate(0).patterns_per_term == 6


def test_the_pattern_functions():
    c = axis_functions('cosine', 3, 8)
    p = axis_functions('polynomial', 3, 8)
    assert c.shape == p.shape == (4, 8)
    np.testing.assert_allclose(c[0], 1)
    np.testing.assert_allclose(c[1], np.cos(np.pi * (np.arange(8) + 0.5) / 8))
    np.testing.assert_allclose(p[1], 2 * (np.arange(8) + 0.5) / 8 - 1)


def test_the_space_is_orthonormal_and_diagonalises_the_normal_matrix():
    A, b, npix, grid = CHUNK
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    Ac = A[:, active].tocsr()
    cn = np.sqrt(np.asarray(Ac.multiply(Ac).sum(axis=0)).ravel())
    B = (Ac @ sp.diags(1 / cn)).tocsr()
    D = Deflation(B, b, scale=1 / cn, active_mask=active, ref_shape=grid, sky_names=('sky',),
                  settings=sc.Deflate(3, basis='polynomial'), threads=1)
    V = D.V.T                                   # one direction per row of D.V
    np.testing.assert_allclose(V.T @ V, np.eye(D.kept), atol=1e-12)
    np.testing.assert_allclose(V.T @ (B.T @ (B @ V)), np.diag(D.lam), atol=1e-12 * D.lam.max())
    np.testing.assert_allclose(D.W.T, B.T @ (B @ V), atol=1e-12 * np.abs(D.W).max())
    D.close()
    # the same space, threaded or not (the patterns' passes in threads: disjoint outputs, the same sums)
    D4 = Deflation(B, b, scale=1 / cn, active_mask=active, ref_shape=grid, sky_names=('sky',),
                   settings=sc.Deflate(3, basis='polynomial'), threads=4)
    assert np.array_equal(D4.V, D.V) and np.array_equal(D4.W, D.W) and np.array_equal(D4.lam, D.lam)
    D4.close()


# =================================================================== through the API
NUMERICS = sc.Numerics(2, batch=4, mosaic_batch=4, coadd_batch=4)
ALL = sc.Job('All')                   # the camera's job: every chunk


def _recipe(iterations=30, name='d', **fit):
    # the sky damped (0.1): this toy's deflated and plain solves then reach the same solution in the iterations given
    return sc.Recipe(sc.continuum(damping=0.1), fit=sc.Fit(iterations, tolerance=0, **fit), coadd=None,
                     numerics=NUMERICS, name=name)


@pytest.fixture(scope='module')
def field():
    _state.set_progress(False)
    tmp = tempfile.mkdtemp(prefix='selfcal_deflate_')
    write_exposures(os.path.join(tmp, 'exposures'), 12, np.random.default_rng(5))
    f = sc.Field(os.path.join(tmp, 'out', 'toy'), sc.Camera((DET, DET), chunks=N_CHUNK_SIDE, dq_ext=2, tag='Toy'),
                 REF_ARCSEC, compute=sc.Compute(os.path.join(tmp, 'cache'), workers=2, io_limit=4))
    f.reproject(os.path.join(tmp, 'exposures', 'toy_exp_*_D0.fits'), method='interp', padding=8)
    yield f
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.mark.filterwarnings('ignore:.*recorded with code:UserWarning')
def test_a_deflated_calibration_is_recorded_and_fingerprinted(field, caplog):
    import logging
    job = ALL
    book = lambda r: field.plan(r, jobs=ALL).book.cal(job, field.frames)          # noqa: E731
    plain, deflated = _recipe(20, name='same'), _recipe(20, name='same', deflate=sc.Deflate(2))
    assert book(plain) != book(deflated)                    # the setting is part of the fingerprint when given
    assert book(plain) == book(_recipe(20, name='same', deflate=None))
    assert 'deflate     14 patterns (cosine, order 2) of every sky term' in str(field.plan(
        _recipe(20, name='d1', deflate=sc.Deflate(2)), jobs=ALL))
    with caplog.at_level(logging.INFO, logger='selfcal'):
        res = field.calibrate(_recipe(20, name='d1', deflate=sc.Deflate(2)), monitor=sc.Monitor(5), jobs=ALL)
    assert 'Deflation: ' in caplog.text and 'directions solved directly' in caplog.text and 'off |b|^2' in caplog.text
    cal = res.cal_paths[0]
    with h5py.File(cal, 'r') as f:
        attrs = dict(f['solve'].attrs)
    assert 'deflation_s' not in attrs                      # the setup time stays out of the cal
    d = json.loads(attrs['deflation'])
    assert d['basis'] == 'cosine' and d['order'] == 2 and d['patterns'] == 14 and d['kept'] >= 1
    (entry,) = json.load(open(res.record))['solves']
    assert entry['deflation']['patterns'] == 14 and entry['deflation_s'] >= 0
    # closer to the converged sky than plain iterations, and still there far past convergence
    def sky(recipe):
        with CalFile(field.calibrate(recipe, jobs=ALL).cal_paths[0]) as c:
            return np.nan_to_num(np.asarray(c.sky(0), dtype=np.float64))

    ref = sky(_recipe(300, name='ref64', float32=False))
    covered = ref != 0

    def err(s):
        d, r = (s - ref)[covered], ref[covered]
        return np.sqrt(np.mean((d - d.mean()) ** 2)) / np.sqrt(np.mean((r - r.mean()) ** 2))

    with CalFile(cal) as c:
        deflated20 = np.nan_to_num(np.asarray(c.sky(0), dtype=np.float64))
    assert err(deflated20) < err(sky(_recipe(20, name='plain20')))
    # the toy's sky pixels seen by one frame leave directions the data barely fix: solutions of the same fit
    # (true residuals equal to 1e-8) differ by a few 1e-5 along them
    assert err(sky(_recipe(160, name='d160', deflate=sc.Deflate(2)))) < 1e-4


def test_the_column_sums_go_to_their_own_columns_bit_for_bit():
    """The transposed products add each chunk's per-column sums at their own columns (one kernel entry per
    summed column, so the work is the chunk's columns', not the thread's column range's): the same single
    addition per element, in chunk order, as the earlier construction over the whole range."""
    from scipy.sparse import _sparsetools
    rng = np.random.default_rng(5)
    lo, hi, m = 1000, 6000, 3
    out_old = rng.standard_normal((hi - lo, m))
    out_new = out_old.copy()
    for _ in range(4):                                       # four chunks' partials, in order
        uniq = np.sort(rng.choice(np.arange(lo, hi), size=700, replace=False)).astype(np.int64)
        part = rng.standard_normal((uniq.size, m))
        ip = np.zeros(hi - lo + 1, dtype=np.int64)
        ip[uniq - lo + 1] = 1
        np.cumsum(ip, out=ip)
        _sparsetools.csr_matvecs(hi - lo, uniq.size, m, ip, np.arange(uniq.size, dtype=np.int64), np.ones(uniq.size),
                                 part, out_old)
        _sparsetools.csc_matvecs(hi - lo, uniq.size, m, np.arange(uniq.size + 1, dtype=np.int64), uniq - lo,
                                 np.ones(uniq.size), part, out_new)
    assert out_new.tobytes() == out_old.tobytes()


def test_a_chunk_split_between_two_threads_sums_the_same_bits():
    """The setup's second pass works a chunk with two threads: the images of its two row halves, then its offset sums
    with the pattern columns in two groups (each column's sum over the rows in order, half after half), and the norms
    of each group's images. Each is the same bits as the chunk's whole arrays give (a group two columns wide or more:
    numpy sums a single column in another order)."""
    from scipy.sparse import _sparsetools
    rng = np.random.default_rng(11)
    nr, ncol, k, per = 5001, 900, 9, 6
    k0, mid = (k + 1) // 2, nr // 2
    lip = np.arange(0, nr * per + 1, per).astype(np.int32)
    cols = rng.integers(0, ncol, nr * per).astype(np.int32)
    d = rng.standard_normal(nr * per)
    Zt = rng.standard_normal((ncol, k))
    U = np.zeros((nr, k))
    _sparsetools.csr_matvecs(nr, ncol, k, lip, cols, d, Zt, U)
    S = np.zeros((ncol, k))
    _sparsetools.csc_matvecs(ncol, nr, k, lip, cols, d, U, S)
    groups = [(0, k0), (k0, k)]
    Ug = [np.zeros((nr, g1 - g0)) for g0, g1 in groups]
    Sg = [np.zeros((ncol, g1 - g0)) for g0, g1 in groups]
    for lo, hi in ((0, mid), (mid, nr)):
        lp = (lip[lo:hi + 1] - lip[lo]).astype(np.int32)
        cc, dd = cols[lip[lo]:lip[hi]], d[lip[lo]:lip[hi]]
        for (g0, g1), u in zip(groups, Ug):
            _sparsetools.csr_matvecs(hi - lo, ncol, g1 - g0, lp, cc, dd, np.ascontiguousarray(Zt[:, g0:g1]), u[lo:hi])
    for lo, hi in ((0, mid), (mid, nr)):
        lp = (lip[lo:hi + 1] - lip[lo]).astype(np.int32)
        cc, dd = cols[lip[lo]:lip[hi]], d[lip[lo]:lip[hi]]
        for (g0, g1), u, s_ in zip(groups, Ug, Sg):
            _sparsetools.csc_matvecs(ncol, hi - lo, g1 - g0, lp, cc, dd, u[lo:hi], s_)
    assert np.concatenate(Ug, axis=1).tobytes() == U.tobytes()
    assert np.concatenate(Sg, axis=1).tobytes() == S.tobytes()
    norms = np.concatenate([np.einsum('ij,ij->j', u, u) for u in Ug])
    assert norms.tobytes() == np.einsum('ij,ij->j', U, U).tobytes()


def test_the_offset_terms_left_out_of_the_deflation_keep_the_solution(tmp_path):
    """Deflate(offsets=('gradient', 'scalar')): the response of the term every frame shares ('pattern', not listed) held
    at zero (no solve of its couplings: the per-frame block solve alone), the term still in the deflation's space. The
    least-squares problem is the same: after the same iterations (both stop at the limit, on the way to it) the two
    residuals agree to 1e-6 and the solutions to 1e-3 of each dataset's largest value; the record counts the held
    columns. A name the model does not have is refused."""
    import h5py

    from test_offset_rows import _field, _recipe
    from test_any_telescope import FIT

    field = _field(tmp_path)
    fit = FIT.replace(deflate=sc.Deflate(3, basis='polynomial'))
    out = {}
    for name, offsets in (('all', None), ('perframe', ('gradient', 'scalar'))):
        recipe = _recipe('all').replace(fit=fit.replace(deflate=fit.deflate.replace(offsets=offsets)),
                                        name=f'deflate_{name}')
        res = field.calibrate(recipe, jobs=sc.Job('All'))
        with h5py.File(res.cal_paths[0], 'r') as f:
            attrs = dict(f['solve'].attrs)
            solved = {f'{g}/{k}': f[g][k][()] for g in ('sky', 'offsets') for k in f[g]}
        out[name] = (json.loads(attrs['deflation']), float(attrs['r1norm']), solved)
    assert out['perframe'][0]['held_columns'] > 0 and 'held_columns' not in out['all'][0]
    assert abs(out['perframe'][1] - out['all'][1]) <= 1e-6 * out['all'][1]
    a, b = out['all'][2], out['perframe'][2]
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(b[k], a[k], rtol=0, atol=1e-3 * max(float(np.nanmax(np.abs(a[k]))), 1e-30),
                                   err_msg=k)
    bad = _recipe('all').replace(fit=fit.replace(deflate=fit.deflate.replace(offsets=('gradient', 'nosuch'))),
                                 name='deflate_bad')
    with pytest.raises(ValueError, match='nosuch'):
        field.calibrate(bad, jobs=sc.Job('All'))


@pytest.mark.parametrize('case', ['one term', 'one of two terms', 'zero entries', 'degenerate'])
def test_the_patterns_made_where_they_are_read_give_the_stored_bits(monkeypatch, case):
    """The setup makes the patterns where its passes, its Gram matrices and V read them, not into an array of them (a
    column constraint on sky columns, which changes them, keeps the array): the same values in the same sums, so the
    space, its eigenvalues, V, W and the start are the same bits as from the array. Checked with one sky term (threaded
    or not), with the first of two sky terms deflated (the other's columns zero), with an offset column whose entries
    are all zero (left out of the space: a chunk's offset piece then holds both kinds of column), and through
    Deflate(exclude=Degenerate(...)) (its re-basing combines the patterns: made into an array there) to the solution."""
    import selfcal.core.deflation as deflation

    def stored(*_a):
        return False

    if case == 'degenerate':
        from test_degenerate_exclusion import _shared_pattern_system
        from test_exclusions import _poly_basis
        A, b, npix, grid, _bowl = _shared_pattern_system(carry=0.95)
        n = A.shape[1]
        active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
        excl = [(np.arange(n - 16, n)[None, :], _poly_basis(16, 1))]

        def solve():
            return apply_lsqr(A[:, active].tocsr(), b.copy(), ref_shape=grid, atol=0.0, btol=0.0, conlim=0.0, damp=0.0,
                              solver='cgls', n_threads=4, iter_lim=50, active_mask=active, num_cols_full=n,
                              return_record=True, scratch_dir=_SCRATCH, sky_names=('sky',),
                              deflate=sc.Deflate(2, exclude=sc.Degenerate(below=0.15)), exclusions=excl)
        x, rec = solve()
        monkeypatch.setattr(deflation, '_sky_untouched', stored)
        x_s, rec_s = solve()
        assert x.tobytes() == x_s.tobytes()
        assert rec.deflation == rec_s.deflation
        return
    A, b, npix, grid = CHUNK
    names, settings = ('sky',), sc.Deflate(3, basis='polynomial')
    if case == 'one of two terms':
        A1 = A.tocoo()
        coef = 0.2 + 1.6 * np.random.default_rng(3).random(A1.shape[0])
        sky = A1.col < npix
        rows = np.concatenate([A1.row, A1.row[sky]])
        cols = np.concatenate([np.where(sky, A1.col, A1.col + npix), A1.col[sky] + npix])
        vals = np.concatenate([A1.data, A1.data[sky] * coef[A1.row[sky]]])
        A = sp.csr_matrix((vals, (rows, cols)), shape=(A1.shape[0], A1.shape[1] + npix))
        names, settings = ('continuum', 'line'), sc.Deflate(3, terms=('continuum',))
    active = np.asarray((A != 0).sum(axis=0)).ravel() > 0
    Ac = A[:, active].tocsr()
    cn = np.sqrt(np.asarray(Ac.multiply(Ac).sum(axis=0)).ravel())
    B = (Ac @ sp.diags(1 / cn)).tocsr()
    if case == 'zero entries':
        B = B.copy()
        last = B.indices == B.shape[1] - 1                    # the last offset column's entries stored as zeros
        B.data[last] = 0.0
    for threads in (1, 4):
        out = []
        for patch in (None, stored):
            with monkeypatch.context() as m:
                m.setattr(deflation, '_PATTERN_ROWS', 50)        # several row and column blocks of the patterns
                m.setattr(deflation, '_MIN_BLOCK', 256)          # and several blocks of the Gram matrices, threaded
                if patch is not None:
                    m.setattr(deflation, '_sky_untouched', patch)
                D = Deflation(B, b, scale=1 / cn, active_mask=active, ref_shape=grid, sky_names=names,
                              settings=settings, threads=threads)
            out.append({key: np.asarray(getattr(D, key)).tobytes()
                        for key in ('V', 'W', 'lam', 'directions', 'eigenvalues', 'c_star', 'x_c', 'nullness',
                                    'pairing_residual')})
            out[-1]['S'] = None if D.S is None else D.S.tobytes()
            D.close()
        assert out[0] == out[1], [key for key in out[0] if out[0][key] != out[1][key]]
        if case == 'zero entries':
            assert out[0]['S'] is not None                    # the zero column is out of the space
