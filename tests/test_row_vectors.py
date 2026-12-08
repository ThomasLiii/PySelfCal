"""The solve without row-length vectors (``sc.Numerics(row_vectors=False)``; ``apply_lsqr(row_vectors=False)``,
``setup_lsqr(rhs_on_disk=True)``).

On the synthetic frames of ``test_observation_table``, grouped by sky range: the table operator's passes that make
the rows a piece at a time give the vector forms' products bit for bit (the fused product, the residual's transpose
products as CGLS, the monitor and the record form them), plain and through column constraints, with their sums of
squares to the rounding; the right-hand side regrouped through the scratch disk is the same bytes; the solve agrees
with ``gradient='recurrence'`` bit for bit until the recurrence first recomputes its gradient and to the rounding
after; the setting runs through the API and is refused where it cannot hold.
"""
import numpy as np
import pytest

pytest.importorskip('numba')

import selfcal as sc  # noqa: E402
from selfcal.core.cgls import _dot  # noqa: E402
from selfcal.core.projector import ColumnProjector  # noqa: E402
from selfcal.core.solve import _first_block_sums, _make_table_operator, _true_residual, apply_lsqr  # noqa: E402
from selfcal.core.spill import ParkedVector  # noqa: E402
from selfcal.core.system import setup_lsqr  # noqa: E402
from tests.test_observation_table import GRID, _bits, _common, _frames  # noqa: E402


def _grouped(paths, **kw):
    return setup_lsqr(paths, GRID, matrix='compact', row_order='sky', **_common(), **kw)


@pytest.mark.parametrize('threads', [2, 3])
@pytest.mark.parametrize('constrained', [False, True])
def test_the_passes_are_the_vector_products(tmp_path, threads, constrained):
    """``row_passes`` against the operator's vector products: ``normal_norm`` is ``normal_product``'s transpose product
    (bit for bit) and its ``|A p|^2``; ``residual_gradient`` is the float64 transpose product of the residual CGLS
    forms at its start and at its refresh; ``residual_norms`` is the monitor's ``|b - A x|`` and ``|b|`` and the
    transpose product of the float32 residual; ``first_block_sums`` is the chi-squared per sky pixel of the vector
    form (bit for bit), with every row an observation and with the last rows constraint rows. The right-hand side read
    from a parked copy, and through a column constraint (``A P``) as well."""
    t = _grouped(_frames(tmp_path))
    op = op0 = _make_table_operator(t.A, threads, row_vectors=False)
    if constrained:
        n = op.shape[1]
        rng = np.random.default_rng(3)
        cols = rng.choice(n, size=(2, 4), replace=False)
        q = np.stack([np.linalg.qr(rng.standard_normal((4, 1)))[0] for _ in range(2)])     # (groups, columns, 1)
        op = ColumnProjector([(cols, q)]).wrap(op)
    passes = op.row_passes
    rng = np.random.default_rng(1)
    b = np.asarray(t.b, dtype=np.float32)
    parked = ParkedVector(b, str(tmp_path), label='b')
    p = rng.standard_normal(op.shape[1]).astype(np.float32)
    q, tt = op.normal_product(p)
    q = np.array(q, copy=True)
    t2, qq = passes.normal_norm(p)
    np.testing.assert_array_equal(_bits(np.asarray(t2)), _bits(np.asarray(tt)))
    np.testing.assert_allclose(qq, _dot(q, q), rtol=1e-12)
    x = rng.standard_normal(op.shape[1])
    ax = np.array(op.matvec(x.astype(np.float32)), copy=True)
    for start in (True, False):
        if start:
            r = b.astype(np.float64)
            np.subtract(r, ax, out=r, casting='unsafe')
        else:
            r = np.empty(b.shape, dtype=np.float64)
            np.subtract(b, ax, out=r, casting='unsafe')
        g, rr = passes.residual_gradient(x.astype(np.float32), parked, start)
        np.testing.assert_array_equal(_bits(np.asarray(g)), _bits(np.asarray(op.rmatvec_promoted(r))))
        np.testing.assert_allclose(rr, _dot(r, r), rtol=1e-12)
    g0, _ = passes.residual_gradient(None, parked, True)
    np.testing.assert_array_equal(_bits(np.asarray(g0)), _bits(np.asarray(op.rmatvec_promoted(b.astype(np.float64)))))
    ax64 = np.array(op.matvec(x), copy=True)
    piece = b.astype(np.float64) - ax64
    rr, bb, g = passes.residual_norms(x, parked, gradient=True)
    np.testing.assert_allclose(rr, np.dot(piece, piece), rtol=1e-12)
    np.testing.assert_allclose(bb, np.dot(b.astype(np.float64), b.astype(np.float64)), rtol=1e-12)
    np.testing.assert_array_equal(_bits(np.asarray(g)), _bits(np.asarray(op.rmatvec(piece.astype(np.float32)))))
    num_sky = GRID[0] * GRID[1]
    n_first = num_sky if t.active_mask is None else int(np.count_nonzero(t.active_mask[:num_sky]))
    m = op.shape[0]
    for data_rows in (m, m - 7):
        squares = np.empty(m, dtype=op0.dtype)
        _true_residual(op.matvec, x, b, squares)
        want = _first_block_sums(op0, squares, n_first, data_rows)
        got = passes.first_block_sums(x, parked, n_first, data_rows)
        assert got.shape == (n_first,) and got.dtype == want.dtype
        np.testing.assert_array_equal(_bits(got), _bits(want))
    parked.discard()


def test_the_right_hand_side_regrouped_through_the_disk_is_the_same(tmp_path):
    """``setup_lsqr(rhs_on_disk=True)``: the table and the right-hand side are those of the regrouping in memory, bit
    for bit; the right-hand side is a map of an unnamed file (never in memory), and nothing is left in the directory."""
    paths = _frames(tmp_path)
    spill = tmp_path / 'spill'
    a = _grouped(paths)
    c = _grouped(paths, rhs_on_disk=True, batch_spill_dir=str(spill))
    np.testing.assert_array_equal(_bits(np.asarray(a.b)), _bits(np.asarray(c.b)))
    assert a.A.nblocks == c.A.nblocks
    for x, y in zip(a.A.blocks, c.A.blocks):
        for name in ('frames', 'frame_rows', 'sky', 'x', 'y', 'w', 'zb', 'fl', 'base'):
            np.testing.assert_array_equal(getattr(x, name), getattr(y, name))
    assert isinstance(c.b, np.memmap)
    assert not [p for p in spill.rglob("*") if p.is_file()]


def test_the_solve_without_row_vectors(tmp_path):
    """``apply_lsqr(row_vectors=False)`` against ``gradient='recurrence'``: the same iterate, bit for bit, for the
    iterations before the recurrence first recomputes its gradient (from the residual it carries there, from
    ``b - A x`` here), to the rounding after, through the refresh at iteration 50, with the monitor's true residual and
    gradient and from a warm start."""
    paths = _frames(tmp_path)
    kw = dict(ref_shape=GRID, atol=0, btol=0, conlim=0, solver='cgls', use_float32=True, n_threads=3,
              return_record=True, scratch_dir=str(tmp_path), gradient='recurrence')

    def solve(**extra):               # a fresh table each time: apply_lsqr scales the one it is given in place
        t = _grouped(paths)
        return apply_lsqr(t.A, t.b.copy(), active_mask=t.active_mask,
                          num_cols_full=None if t.active_mask is None else t.active_mask.size, **kw, **extra)

    x_v, _ = solve(iter_lim=3)
    x_n, _ = solve(iter_lim=3, row_vectors=False)
    np.testing.assert_array_equal(_bits(x_n), _bits(x_v))
    mon = dict(monitor=sc.Monitor(every=10, gradient=True))
    x_v, rec_v = solve(iter_lim=60, **mon)
    x_n, rec_n = solve(iter_lim=60, row_vectors=False, **mon)
    assert rec_n.iterations == rec_v.iterations == 60
    scale = np.max(np.abs(x_v))
    np.testing.assert_allclose(x_n, x_v, rtol=0, atol=1e-5 * scale)
    np.testing.assert_allclose(rec_n.true_residual, rec_v.true_residual, rtol=1e-4)
    x0 = x_v.copy()
    x_v, rec_v = solve(iter_lim=20, x0=x0.copy())
    x_n, rec_n = solve(iter_lim=20, x0=x0.copy(), row_vectors=False)
    np.testing.assert_allclose(x_n, x_v, rtol=0, atol=1e-5 * scale)
    np.testing.assert_allclose(rec_n.true_residual, rec_v.true_residual, rtol=1e-4)


def test_refusals(tmp_path):
    paths = _frames(tmp_path)
    with pytest.raises(sc.ConfigError, match="gradient='recurrence'"):
        sc.Numerics(row_order='sky', row_vectors=False)
    with pytest.raises(sc.ConfigError, match="row_order='sky'"):
        sc.Numerics(gradient='recurrence', row_vectors=False)
    with pytest.raises(ValueError, match='batch_spill_dir'):
        _grouped(paths, rhs_on_disk=True)
    t = setup_lsqr(paths, GRID, matrix='compact', **_common())
    with pytest.raises(ValueError, match='grouped by sky range'):
        apply_lsqr(t.A, t.b.copy(), ref_shape=GRID, solver='cgls', use_float32=True, n_threads=3,
                   scratch_dir=str(tmp_path), gradient='recurrence', row_vectors=False)
    t = _grouped(paths)
    with pytest.raises(ValueError, match="gradient='recurrence'"):
        apply_lsqr(t.A, t.b.copy(), ref_shape=GRID, solver='cgls', use_float32=True, n_threads=3,
                   scratch_dir=str(tmp_path), row_vectors=False)
    with pytest.raises(ValueError, match='scratch directory'):
        apply_lsqr(t.A, t.b.copy(), ref_shape=GRID, solver='cgls', use_float32=True, n_threads=3,
                   gradient='recurrence', row_vectors=False)
    with pytest.raises(ValueError, match="vectors='float64'"):
        apply_lsqr(t.A, t.b.copy(), ref_shape=GRID, solver='cgls', use_float32=True, n_threads=3,
                   scratch_dir=str(tmp_path), gradient='recurrence', row_vectors=False, vectors='float64')
    from selfcal.run.lower import solver_options
    numerics = sc.Numerics(2, row_order='sky', gradient='recurrence', row_vectors=False)
    with pytest.raises(sc.ConfigError, match="vectors='float64'"):
        solver_options(sc.Recipe(sc.continuum(smooth=0.0), fit=sc.Fit(5, vectors='float64'), coadd=None,
                                 numerics=numerics))
    assert solver_options(sc.Recipe(sc.continuum(smooth=0.0), fit=sc.Fit(5, vectors='float64', float32=False),
                                    coadd=None, numerics=numerics))['row_vectors'] is False


def test_through_the_api(tmp_path):
    """``sc.Numerics(row_vectors=False)`` on a camera with the table grouped by sky range: the cal agrees with the
    recurrence's to the rounding, its chi-squared per sky pixel (``sky_chi2``) too; refused without a scratch
    directory."""
    import h5py
    from selfcal.io.calfile import CalFile
    from tests.synthetic_exposures import DET as CAM
    from tests.synthetic_exposures import N_CHUNK_SIDE, REF_ARCSEC, write_exposures
    rng = np.random.default_rng(5)
    paths, _offsets, _scalars = write_exposures(str(tmp_path / 'exposures'), 10, rng)
    cam = sc.Camera((CAM, CAM), chunks=(N_CHUNK_SIDE, N_CHUNK_SIDE), tag='Toy')
    cals = {}
    for vectors in (True, False):
        recipe = sc.Recipe(sc.continuum(smooth=0.0), fit=sc.Fit(20, tolerance=0, method='cgls'), coadd=None,
                           numerics=sc.Numerics(2, batch=4, row_order='sky', gradient='recurrence',
                                                row_vectors=vectors), name=f'vectors_{vectors}')
        field = sc.Field(tmp_path / f'run_{vectors}', cam, REF_ARCSEC,
                         compute=sc.Compute(str(tmp_path / f'scratch_{vectors}'), workers=2, stage=None,
                                            matrix='compact'))
        field.reproject(paths)
        result = field.calibrate(recipe, jobs=sc.Job('All'))
        cals[vectors] = result.final or result.cal_paths[0]
    with CalFile(str(cals[True])) as a, CalFile(str(cals[False])) as b:
        sa, sb = np.asarray(a.sky(0)), np.asarray(b.sky(0))
        ok = np.isfinite(sa)
        np.testing.assert_array_equal(ok, np.isfinite(sb))
        np.testing.assert_allclose(sb[ok], sa[ok], rtol=0, atol=1e-4 * np.abs(sa[ok]).max())
    with h5py.File(str(cals[True]), 'r') as fa, h5py.File(str(cals[False]), 'r') as fb:
        ca, cb = fa['sky_chi2'][:], fb['sky_chi2'][:]
    assert ca.shape == cb.shape and np.count_nonzero(ca) > 0 and np.count_nonzero(cb) > 0
    np.testing.assert_allclose(cb, ca, rtol=1e-3, atol=1e-6 * ca.max())
    field = sc.Field(tmp_path / 'run_noscratch', cam, REF_ARCSEC,
                     compute=sc.Compute(workers=2, stage=None, matrix='compact'))
    field.reproject(paths)
    recipe = sc.Recipe(sc.continuum(smooth=0.0), fit=sc.Fit(5, tolerance=0, method='cgls'), coadd=None,
                       numerics=sc.Numerics(2, batch=4, row_order='sky', gradient='recurrence', row_vectors=False),
                       name='noscratch')
    with pytest.raises(sc.ConfigError, match='scratch'):
        field.calibrate(recipe, jobs=sc.Job('All'))
