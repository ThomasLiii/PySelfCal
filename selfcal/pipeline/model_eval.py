"""Evaluating a solved model at a frame's observations, outside the solve.

The row assembly evaluates every function of the model (sky coefficients,
offset bases, weights) at each frame's observations. The mosaic and the N-pass
need the same values for the offset terms whose offsets are coefficients of
known functions of data variables (an offset term with a ``coefficient`` or a
``basis``): such an offset is not constant per chunk, so it cannot be rendered
from per-chunk values; it is evaluated per observation here with the same
variable machinery (:mod:`selfcal.models.variables`) and the same bilinear
chunk weights as the solve.
"""
from __future__ import annotations

import os

import numpy as np

from ..geometry.map_helper import compute_chunk_contrib, make_linear_interp_matrix
from ..io.calfile import CalFile
from ..io.reproj import load_reproj_file
from ..models.variables import FrameObservations, ObservationVariables

__all__ = ['frame_observations', 'weighted_pixels', 'BasisOffsetSubtractor', 'ObservationWeight', 'ComposedHook']


def weighted_pixels(ctx):
    """The observations of a frame that carry weight: the subframe pixels with ``sub_weight > 0`` and a
    detector position. The others never reach a coadd or a solve, so a hook that only has to be right
    where they do evaluates its functions there."""
    sm = np.asarray(ctx.sub_mapping)
    return np.nonzero((np.asarray(ctx.sub_weight) > 0) & np.isfinite(sm[0]) & np.isfinite(sm[1]))


def frame_observations(ctx, index, variables, pixels=None, oversample_factor=1, det_shape=None,
                       frame_row=None, detector_maps=None):
    """The data variables of a frame's subframe pixels outside the solve.

    ``ctx``: the frame hook's :class:`~selfcal.core.subframe.FrameContext`;
    ``index``: the frame's position in the solve (the built-in ``frame``);
    ``frame_row``: its position in ``variables``' frame values (default
    ``index``); ``variables``: a
    :class:`~selfcal.models.variables.VariableSet` (None: built-ins only).
    ``detector_maps``: ``{key: detector-grid array}``, the instrument's detector maps to sample as
    well (under their keys in ``geom.aux``: the names model functions are resolved to), next to
    ``variables``' own; a name both give is ``variables``'.
    ``pixels`` defaults to every subframe pixel with a detector position.
    Returns ``(obs, interp)``: the lazy variables and the bilinear matrix
    (rows = the pixels) onto the detector grid of shape ``det_shape``.

    The frame's layers are read once per frame: hooks composed on the same
    ``ctx`` (:class:`ComposedHook`) share them."""
    sm = np.asarray(ctx.sub_mapping)            # the stored dtype: converted at the pixels only
    if pixels is None:
        pixels = np.nonzero(np.isfinite(sm[0]) & np.isfinite(sm[1]))
    rows, cols = pixels
    interp = None
    det = {}
    if det_shape is not None:
        coords_yx = np.stack([np.asarray(sm[1][rows, cols], dtype=np.float64),
                              np.asarray(sm[0][rows, cols], dtype=np.float64)]) * oversample_factor
        interp = make_linear_interp_matrix(coords_yx, input_shape=tuple(det_shape))
        if variables is not None:
            for k, dmap in variables.detector.items():
                det[k] = np.asarray(interp @ np.asarray(dmap, dtype=np.float64).ravel())
        for k, dmap in (detector_maps or {}).items():
            if k not in det:
                det[k] = np.asarray(interp @ np.asarray(dmap, dtype=np.float64).ravel())
    layers = {}
    if variables is not None and variables.layers:
        read = getattr(ctx, '__dict__', {}).setdefault('_layers_read', {})      # one frame's context, one read
        missing = [n for n in variables.layers if n not in read]
        if missing:
            got = load_reproj_file(ctx.file, fields=[f'layers/{n}' for n in missing])
            read.update({n: got[f'layers/{n}'] for n in missing})
        layers = {n: read[n] for n in variables.layers}
    fv = {}
    if variables is not None:
        row = index if frame_row is None else frame_row
        fv = {k: np.asarray(v)[row] for k, v in variables.frame.items()}
    fctx = None
    if variables is not None and variables.frame_functions:
        fctx = FrameObservations(file=ctx.file, index=index, pixels=pixels, ref_coords=ctx.ref_coords,
                                 sub_data=ctx.sub_data, sub_weight=ctx.sub_weight, sub_mapping=ctx.sub_mapping)
    obs = ObservationVariables(
        pixels, index=index, ref_coords=ctx.ref_coords, sub_mapping=ctx.sub_mapping, detector=det,
        frame_values=fv, sky=None if variables is None else variables.sky, layers=layers,
        derived=None if variables is None else variables.derived,
        frame_functions=None if variables is None else variables.frame_functions, context=fctx,
        values=getattr(ctx, 'raw_data', None), flags=getattr(ctx, 'flags', None))
    return obs, interp


class BasisOffsetSubtractor:
    """A frame hook subtracting the offset terms that carry known functions of
    data variables, at every observation of each frame that carries weight
    (:func:`weighted_pixels`, as in the solve; the frame's other pixels keep
    their values: they never reach the coadd).

    ``cal_path``: the calibration whose ``offsets/map_<m>`` hold, per frame,
    the term's unknowns (``n_chunks * n`` coefficients, chunk-major).
    ``terms``: ``[(m, basis, det_chunk_map)]``; ``variables``: the data
    variables, their frame values aligned with ``frame_names`` (default: the
    cal's frame list). The offset at observation ``i`` of chunk weights
    ``w_c(i)`` is ``Σ_c w_c(i) Σ_k a[c, k] φ_k(v_i)``.

    ``drop``: None, or per map ``m`` a boolean ``(cal frames, n_chunks * n)``
    over the unknowns (the layout of ``offsets/map_<m>``): a frame's
    observations that a true unknown carries (``w_c(i) φ_k(v_i) != 0``) are
    set to NaN, so they leave the coadd (``Coadd(chunk_coverage='solved')``).
    """

    drop = None

    def __init__(self, cal_path, terms, variables=None, oversample_factor=1, frame_names=None, drop=None):
        self.terms = [(int(m), b, np.asarray(cm)) for m, b, cm in terms]
        self.drop = drop
        self.variables = variables
        self.oversample_factor = oversample_factor
        with CalFile(cal_path) as cal:
            offs = cal.rows('offsets', 'offset')                 # as stored: a map shared by groups of frames stays compact
            names = [os.path.basename(p) for p in cal.reproj_list]
            self.rows = {m: offs[m] for m, _, _ in self.terms}
        self.index = {n: i for i, n in enumerate(names)}
        fn = names if frame_names is None else [os.path.basename(p) for p in frame_names]
        self.var_index = {n: i for i, n in enumerate(fn)}

    def __call__(self, ctx):
        sub_data = ctx.sub_data
        name = os.path.basename(ctx.file)
        i = self.index.get(name)
        if i is None:
            return sub_data
        shapes = {cm.shape for _, _, cm in self.terms}
        pixels = weighted_pixels(ctx)
        for shape in shapes:
            obs, interp = frame_observations(ctx, i, self.variables, pixels=pixels, oversample_factor=self.oversample_factor,
                                             det_shape=shape, frame_row=self.var_index.get(name, i))
            if obs.n == 0:
                continue
            total = np.zeros(obs.n, dtype=np.float64)
            out = None
            for m, basis, cm in self.terms:
                if cm.shape != shape:
                    continue
                phi = np.asarray(basis.evaluate(obs), dtype=np.float64)          # (n_obs, n)
                nb = phi.shape[1]
                n_chunks = int(cm.max()) + 1
                a = self.rows[m][i].reshape(n_chunks, nb)
                contrib = compute_chunk_contrib(cm, interp)                       # (n_chunks, n_obs)
                off = np.asarray(contrib.T @ a)                                   # (n_obs, n)
                total += np.nan_to_num((off * phi).sum(axis=1))
                d = self.drop.get(m) if self.drop else None
                if d is not None and d[i].any():
                    carried = np.asarray(contrib.T @ d[i].reshape(n_chunks, nb).astype(np.float64)) * (phi != 0)
                    hit = carried.any(axis=1)
                    out = hit if out is None else out | hit
            rows, cols = obs.pixels
            sub_data[rows, cols] -= total.astype(sub_data.dtype)
            if out is not None and out.any():
                sub_data[rows[out], cols[out]] = np.nan
        return sub_data


class ObservationWeight:
    """A frame hook multiplying every observation's coadd weight by the model's
    observation weight to the power ``power`` (default 2: the model's weight is a
    row weight ``w`` — ``1/σ`` for an inverse-variance fit — which enters the
    least squares as ``w²``, so the mosaic's weighted mean matches the solve); a
    noise variance (``sc.Variance``) weights by ``1/variance``.

    ``weight``: the model's weight function (``evaluate(obs)``); ``variables``:
    the data variables, frame values aligned with ``frame_names``; ``det_shape``:
    the detector grid the detector maps live on."""

    def __init__(self, weight, variables=None, frame_names=None, det_shape=None, oversample_factor=1,
                 power=2.0):
        self.weight = weight
        self.variables = variables
        self.index = ({os.path.basename(p): i for i, p in enumerate(frame_names)}
                      if frame_names is not None else {})
        self.det_shape = None if det_shape is None else tuple(det_shape)
        self.oversample_factor = oversample_factor
        self.power = float(power)

    @property
    def needs_raw(self) -> bool:
        """Whether the weight reads the frames' stored values or flag bits (``keep_raw``)."""
        return bool(set(getattr(self.weight, 'variables', ())) & {'value', 'flags'})

    def __call__(self, ctx):
        i = self.index.get(os.path.basename(ctx.file), 0)
        # the observations of the frame: the pixels that carry weight (a per-frame statistic of
        # the weight function, e.g. a median, is over those); the others keep weight 0
        obs, _ = frame_observations(ctx, i, self.variables, pixels=weighted_pixels(ctx),
                                    oversample_factor=self.oversample_factor, det_shape=self.det_shape)
        factor = np.zeros(np.shape(ctx.sub_data), dtype=np.float64)
        if obs.n:
            w = (self.weight.coadd_weight(obs, self.power) if hasattr(self.weight, 'coadd_weight')
                 else np.abs(np.asarray(self.weight.evaluate(obs), dtype=np.float64)) ** self.power)
            rows, cols = obs.pixels
            factor[rows, cols] = np.where(np.isfinite(w), w, 0.0)
        return ctx.sub_data, np.asarray(ctx.sub_weight) * factor


class ComposedHook:
    """Several frame hooks applied in order. Each returns the new ``sub_data``,
    or ``(sub_data, sub_weight)``; the composition returns the tuple when any
    hook reweighted."""

    def __init__(self, hooks):
        self.hooks = [h for h in hooks if h is not None]

    def __call__(self, ctx):
        reweighted = False
        for h in self.hooks:
            out = h(ctx)
            if isinstance(out, tuple):
                ctx.sub_data, ctx.sub_weight = out
                reweighted = True
            else:
                ctx.sub_data = out
        return (ctx.sub_data, ctx.sub_weight) if reweighted else ctx.sub_data
