"""Three classes implement the pipeline's stages: reprojection, calibration and mosaicking.

- :class:`PipelineConfig` — the run's output paths and reference pixel scale.
- :class:`Reprojector` — defines the reference grid and reprojects the exposures onto
  it, one frame file per exposure and detector (:mod:`selfcal.io.reprojection`).
- :class:`Calibrator` — builds and solves the least-squares system for the sky and the
  offsets (:mod:`selfcal.core.system`, :mod:`selfcal.core.solve`) and writes the
  calibration file.
- :class:`Mosaicker` — subtracts a calibration's offsets from the frames and coadds
  them (:mod:`selfcal.core.coadd`) into a multi-extension FITS mosaic.

The run engine (:mod:`selfcal.run`) drives these classes for the Python API's actions.
"""
from __future__ import annotations

import datetime
import glob
import json
import logging
import os
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import h5py
import numpy as np
from astropy.io import fits
from tqdm import tqdm

from .. import _state
from ..core import coadd
from ..core.layout import SystemLayout
from ..core.lsqr import apply_lsqr, parse_pixel_counts_sky, parse_pixel_fisher_sky, setup_lsqr
from ..core.system import parse_offset_counts
from ..core.shmbuf import worker_pool_context
from ..core.solution import parse_x_sky
from ..core.spill import release_free_memory, restore_pixel_state, spill_pixel_state
from ..geometry import wcs_helper
from ..io.atomic import atomic_path
from ..io.cal_writer import write_sky_groups, write_sky_maps
from ..io.calfile import CalFile, FrameRows
from ..io.reproj import load_reproj_file, parse_reproj_basename, reproj_basename
from ..io.reprojection import batch_reproject
from ..models.sky_model import SkyModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..models.offset_model import OffsetModel

logger = logging.getLogger(__name__)

__all__ = [
    "PipelineConfig",
    "Reprojector",
    "Calibrator",
    "Mosaicker",
]

# Manifest schema bump when the JSON layout changes incompatibly.
_REPROJ_MANIFEST_SCHEMA = 1
_REPROJ_MANIFEST_NAME = 'manifest.json'
_REPROJ_FAILED_NAME = 'failed.jsonl'
_REPROJ_QUARANTINE_NAME = 'quarantine'

@contextmanager
def timer(description):
    """Log the wall-clock duration of a ``with`` block.

    On normal exit it logs ``"<description> finished in 12.34 seconds."`` at
    INFO level on the ``selfcal.pipeline.pipeline_wrapper`` logger, timed with
    ``time.perf_counter``. Nothing is logged when the block raises.
    """
    start = time.perf_counter() # distinct from time.time(), better for execution duration
    yield
    elapsed = time.perf_counter() - start
    logger.info(f"{description} finished in {elapsed:.2f} seconds.")

@dataclass
class PipelineConfig:
    """Output paths and reference pixel scale shared by the stages of one run.

    The paths left as ``None`` are filled in on creation, under the run
    directory ``<output_dir>/<run_name>``. Creating the object does not touch
    the disk.

    Parameters
    ----------
    output_dir : str
        Parent directory of the run directory.
    run_name : str
        Name of the run directory.
    resolution_arcsec : float
        Pixel scale, in arcsec, of a reference grid that
        :meth:`Reprojector.define_reference` computes from scratch. Not used
        when the grid is loaded from ``ref_path`` or derived from a source
        reference.
    ref_path : str, optional
        Reference-grid FITS file (WCS and shape), loaded or written by
        :meth:`Reprojector.define_reference` and loaded by :class:`Calibrator`
        and :class:`Mosaicker`. Default ``<output_dir>/<run_name>/ref.fits``.
    reproj_dir : str, optional
        Directory of the frame files and of the reprojection bookkeeping.
        Default ``<output_dir>/<run_name>/reprojected``.
    cal_dir : str, optional
        Where :meth:`Calibrator.save_calibration` writes, and
        :meth:`Calibrator.load_calibration` reads ``cal.h5``, when no path is
        given. Default ``<output_dir>/<run_name>/calibration``.
    mos_dir : str, optional
        Where :meth:`Mosaicker.save_mosaic` writes when no directory is given.
        Default ``<output_dir>/<run_name>/mosaic``.
    """
    output_dir: str
    run_name: str
    resolution_arcsec: float
    ref_path: str = None
    reproj_dir: str = None
    cal_dir: str = None
    mos_dir: str = None

    def __post_init__(self) -> None:
        # Auto-fill dependent paths if they weren't provided
        base_path = os.path.join(self.output_dir, self.run_name)
        if self.ref_path is None:
            self.ref_path = os.path.join(base_path, 'ref.fits')
        if self.reproj_dir is None:
            self.reproj_dir = os.path.join(base_path, 'reprojected')
        if self.cal_dir is None:
            self.cal_dir = os.path.join(base_path, 'calibration')
        if self.mos_dir is None:
            self.mos_dir = os.path.join(base_path, 'mosaic')

class Reprojector:
    """Reprojection stage: defines the reference grid and reprojects exposures onto it.

    An instance holds the run configuration, the input exposure paths
    (``exposure_list``) and the reference grid (``ref_wcs``, ``ref_shape``).
    :meth:`define_reference` loads the grid from ``config.ref_path``, or
    derives or computes one and saves it there. :meth:`run_reproject` then
    reprojects every (exposure, extension) pair onto the grid with
    :func:`selfcal.io.reprojection.batch_reproject`, one frame file
    ``exp_<exposure>_det_<detector>.h5`` per pair, by default skipping pairs
    whose file already exists. :meth:`run_reproject` and
    :meth:`get_reproj_files` set ``reproj_list``, the sorted frame paths.
    ``config.reproj_dir`` also holds the bookkeeping that :meth:`status`
    reports: ``manifest.json``, ``failed.jsonl`` and ``quarantine/``.

    Creating an instance creates ``config.reproj_dir`` if it is missing.
    :class:`Calibrator` and :class:`Mosaicker` subclass it to share the frame
    list and the reference grid.
    """
    def __init__(self, config: PipelineConfig, exposure_list: list[str] | None = None) -> None:
        '''Initialize path to reference WCS and reprojected files.

        Parameters
        ----------
        config : PipelineConfig
            Run configuration; supplies ``ref_path`` and ``reproj_dir``.
        exposure_list : list of str or None, optional
            Input exposure FITS paths consumed by ``define_reference`` /
            ``run_reproject``. ``None`` defers setting the list.

        Returns
        -------
        None
        '''
        self.config = config

        self.exposure_list = exposure_list
        if not os.path.exists(self.config.reproj_dir):
            os.makedirs(self.config.reproj_dir)

        self.ref_shape = None
        self.ref_wcs = None

    def define_reference(self, padding_pixels: int = 100, use_ext: tuple[int, ...] = (1,),
                         source_ref_path: str | None = None,
                         verify_projection: bool = True, reader=None) -> None:
        '''Define the smallest WCS oriented north-up, east-left frame that
        contains all exposures.

        Resolution order:
          1. If ``self.config.ref_path`` already exists, load it. When
             ``source_ref_path`` is also given and ``verify_projection`` is
             True, assert the loaded WCS shares the projection of the source
             (same CTYPE/CRVAL/CDELT/PC; only CRPIX/shape may differ). This
             guards against silently picking up an incompatible existing
             ref.fits on rerun.
          2. Else if ``source_ref_path`` is given, derive a new ref WCS from
             it via ``wcs_helper.derive_reference_from`` — same projection,
             new bbox + CRPIX sized to this run's exposures. Use this to
             keep multiple runs on a shared pixel grid even though they
             cover different areas.
          3. Else compute a fresh optimal frame from the exposure list.

        Parameters
        ----------
        padding_pixels : int, optional
            Padding (in pixels) added around the exposure bounding box when a
            new reference frame is derived or computed.
        use_ext : tuple of int, optional
            FITS extension index(es) whose WCS/footprints define the frame.
        source_ref_path : str or None, optional
            Reference FITS to inherit the projection from (resolution steps 1
            and 2 above). ``None`` computes a fresh optimal frame.
        verify_projection : bool, optional
            When an existing ref and ``source_ref_path`` are both present,
            assert their projections match before reusing the existing ref.
        reader : callable or None, optional
            The instrument's exposure reader (``selfcal.io.frames``) whose
            headers carry the WCS; ``None`` reads FITS headers.

        Returns
        -------
        None
        '''
        if os.path.exists(self.config.ref_path):
            self.ref_wcs, self.ref_shape = wcs_helper.load_from_fits(self.config.ref_path)
            if source_ref_path is not None and verify_projection:
                src_wcs, _ = wcs_helper.load_from_fits(source_ref_path)
                if not wcs_helper.projections_match(self.ref_wcs, src_wcs):
                    raise ValueError(
                        f"Existing reference at {self.config.ref_path} does "
                        f"not share projection with source_ref_path "
                        f"{source_ref_path}. Delete the existing ref to "
                        f"re-derive, or pass verify_projection=False to skip.")
        elif source_ref_path is not None:
            logger.info(f"Reference WCS not found at {self.config.ref_path}; "
                        f"deriving from {source_ref_path}.")
            self.ref_wcs, self.ref_shape = wcs_helper.derive_reference_from(
                source_ref_path=source_ref_path,
                exposure_list=self.exposure_list,
                padding_pixels=padding_pixels,
                use_ext=use_ext, reader=reader,
            )
            wcs_helper.save_to_fits(self.ref_wcs, self.ref_shape, self.config.ref_path)
            logger.info(f"Reference WCS saved to {self.config.ref_path}")
        else:
            logger.info(f"Reference WCS not found at {self.config.ref_path}. Creating a new reference frame.")
            self.ref_wcs, self.ref_shape = wcs_helper.find_optimal_frame(
                exposure_list=self.exposure_list,
                resolution_arcsec=self.config.resolution_arcsec,
                padding_pixels=padding_pixels,
                use_ext=use_ext, reader=reader
            )
            wcs_helper.save_to_fits(self.ref_wcs, self.ref_shape, self.config.ref_path)
            logger.info(f"Reference WCS saved to {self.config.ref_path}")
        logger.info(f'Mosaic shape: {self.ref_shape}')
        logger.info(f'Mosaic WCS: {self.ref_wcs}')

    # ---- Manifest / failed-log helpers ----
    #
    # Per-run state lives next to the reprojected files under reproj_dir:
    #   reproj_dir/
    #     manifest.json   -- intended task set for the most recent run_reproject
    #     failed.jsonl    -- append-only worker-failure log
    #     quarantine/     -- broken files moved here by check_reproj_files
    #
    # The manifest lets a re-run (after Ctrl-C / crash) know what was expected
    # without re-globbing FITS headers, and pairs cleanly with status() to
    # report done / pending / failed counts.

    @property
    def manifest_path(self) -> str:
        """Path to this run's ``manifest.json`` under ``reproj_dir``."""
        return os.path.join(self.config.reproj_dir, _REPROJ_MANIFEST_NAME)

    @property
    def failed_log_path(self) -> str:
        """Path to this run's append-only ``failed.jsonl`` worker-failure log."""
        return os.path.join(self.config.reproj_dir, _REPROJ_FAILED_NAME)

    @property
    def quarantine_dir(self) -> str:
        """Path to the ``quarantine/`` dir where broken reprojected files land."""
        return os.path.join(self.config.reproj_dir, _REPROJ_QUARANTINE_NAME)

    def _expected_output(self, exp_idx, det_idx, output_dir=None):
        out = output_dir or self.config.reproj_dir
        return os.path.join(out, reproj_basename(exp_idx, det_idx))

    @staticmethod
    def _safe_mtime(path):
        try:
            return float(os.path.getmtime(path))
        except OSError:
            return None

    def _build_task_records(self, sci_ext_list, dq_ext_list, exp_idx_list,
                            det_idx_list, output_dir):
        """Compose the per-task records (input fits + extensions + output
        filename) the manifest and resume logic both need. Pure function of
        the inputs — no FITS reads, no disk scans."""
        records = []
        if dq_ext_list is None:                       # no mask extension
            dq_ext_list = [None] * len(sci_ext_list)
        for i, file_path in enumerate(self.exposure_list):
            for j, (sci_ext, dq_ext) in enumerate(zip(sci_ext_list, dq_ext_list)):
                exp_idx = int(exp_idx_list[i]) if exp_idx_list is not None else i
                det_idx = int(det_idx_list[j]) if det_idx_list is not None else j
                records.append({
                    'exp_idx': exp_idx,
                    'det_idx': det_idx,
                    'input_fits': file_path,
                    'input_mtime': self._safe_mtime(file_path),
                    'sci_ext': int(sci_ext),
                    'dq_ext': None if dq_ext is None else int(dq_ext),
                    'output_h5': os.path.basename(
                        self._expected_output(exp_idx, det_idx, output_dir)),
                })
        return records

    def _write_manifest(self, records, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        payload = {
            'schema_version': _REPROJ_MANIFEST_SCHEMA,
            'created_iso': datetime.datetime.now().isoformat(timespec='seconds'),
            'run_name': self.config.run_name,
            'reproj_dir': output_dir,
            'ref_path': self.config.ref_path,
            'ref_shape': list(self.ref_shape) if self.ref_shape is not None else None,
            'tasks': records,
        }
        # Atomic write: tmp + rename so a crashed write never leaves
        # half-baked JSON behind.
        tmp = self.manifest_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.manifest_path)

    def load_manifest(self) -> dict | None:
        """Return the most recent run's manifest dict, or None if missing /
        unreadable. Schema-version check raises on mismatch."""
        if not os.path.exists(self.manifest_path):
            return None
        with open(self.manifest_path, 'r') as f:
            payload = json.load(f)
        v = payload.get('schema_version')
        if v != _REPROJ_MANIFEST_SCHEMA:
            raise ValueError(
                f'Manifest schema mismatch at {self.manifest_path}: '
                f'expected {_REPROJ_MANIFEST_SCHEMA}, found {v}.')
        return payload

    def _append_failures(self, failures):
        if not failures:
            return
        os.makedirs(os.path.dirname(self.failed_log_path), exist_ok=True)
        now = datetime.datetime.now().isoformat(timespec='seconds')
        with open(self.failed_log_path, 'a') as f:
            for fail in failures:
                f.write(json.dumps({
                    'timestamp_iso': now,
                    'exp_idx': fail.get('exp_idx'),
                    'det_idx': fail.get('det_idx'),
                    'input_fits': fail.get('input_fits'),
                    'output_h5': os.path.basename(fail.get('output_file', '')),
                    'reason': 'worker_error',
                    'error': fail.get('error'),
                }) + '\n')

    def status(self, output_dir: str | None = None) -> dict:
        """Report a snapshot of reprojection state for this run.

        Reads the manifest (expected tasks), scans the output dir for
        completed files, counts failed.jsonl entries and quarantined files.
        Returns the dict it prints, so drivers can consume it too.

        Parameters
        ----------
        output_dir : str or None, optional
            Directory of reprojected outputs to scan. ``None`` uses
            ``self.config.reproj_dir``.

        Returns
        -------
        dict
            Keys ``expected``, ``done``, ``pending``, ``failed_logged``,
            ``quarantined``, ``reproj_dir`` (counts may be ``None`` when no
            manifest is present).
        """
        out = output_dir or self.config.reproj_dir
        manifest = None
        try:
            manifest = self.load_manifest()
        except ValueError as e:
            logger.warning(f'WARNING: could not load manifest: {e}')
        expected = len(manifest['tasks']) if manifest else None
        existing = set(os.listdir(out)) if os.path.isdir(out) else set()
        done = pending = None
        if manifest is not None:
            expected_names = [t['output_h5'] for t in manifest['tasks']]
            done = sum(1 for n in expected_names if n in existing)
            pending = expected - done
        failed_logged = 0
        if os.path.exists(self.failed_log_path):
            with open(self.failed_log_path, 'r') as f:
                failed_logged = sum(1 for _ in f if _.strip())
        quarantined = 0
        if os.path.isdir(self.quarantine_dir):
            quarantined = sum(1 for n in os.listdir(self.quarantine_dir)
                              if n.endswith('.h5'))
        report = {
            'expected': expected,
            'done': done,
            'pending': pending,
            'failed_logged': failed_logged,
            'quarantined': quarantined,
            'reproj_dir': out,
        }
        # Compact one-line summary, easy to grep in logs.
        def _s(v):
            return '?' if v is None else str(v)
        logger.info(f"[reproj status] expected={_s(expected)} done={_s(done)} "
                    f"pending={_s(pending)} failed_logged={failed_logged} "
                    f"quarantined={quarantined} dir={out}")
        return report

    def run_reproject(self, max_workers: int = 50, reproj_func: str = 'exact',
                      padding_percentage: float = 0.05,
                      sci_ext_list: list[int] | None = None,
                      dq_ext_list: list[int] | None = None,
                      exp_idx_list: list[int] | None = None,
                      det_idx_list: list[int] | None = None,
                      output_dir: str | None = None, replace_existing: bool = False,
                      reproject_kwargs: dict | None = None, reader=None) -> None:
        """Build per-(exposure, extension) reprojection tasks, dispatch the
        pending subset, write the run manifest, and log any worker failures.

        Resume behavior: with ``replace_existing=False`` (the default), tasks
        whose final output already exists on disk are filtered out before
        dispatch (zero worker overhead per skipped task). The worker also
        retains its own existing-file check as a safety net. ``self.reproj_list``
        is set to the sorted union of pre-existing and newly-completed outputs.

        Parameters
        ----------
        max_workers : int, optional
            Number of worker processes for ``batch_reproject``.
        reproj_func : str, optional
            Reprojection kernel to use (e.g. ``'exact'``, ``'interp'``).
        padding_percentage : float, optional
            Fractional padding added around each exposure footprint.
        sci_ext_list : list of int or None, optional
            Per-extension science FITS extension indices (shared across
            exposures). ``None`` uses the reprojection default.
        dq_ext_list : list of int or None, optional
            Per-extension data-quality FITS extension indices, paired with
            ``sci_ext_list``.
        exp_idx_list : list of int or None, optional
            Explicit exposure indices for output naming; ``None`` uses the
            enumeration order of ``self.exposure_list``.
        det_idx_list : list of int or None, optional
            Explicit detector/extension indices for output naming; ``None``
            uses the enumeration order of the extension lists.
        output_dir : str or None, optional
            Destination for reprojected ``*.h5``. ``None`` uses
            ``self.config.reproj_dir``.
        replace_existing : bool, optional
            When True, re-run tasks whose output already exists instead of
            skipping them.
        reproject_kwargs : dict or None, optional
            Extra keyword arguments forwarded to the reprojection kernel.

        Returns
        -------
        None
        """
        if reproject_kwargs is None:
            reproject_kwargs = {}
        if self.ref_wcs is None or self.ref_shape is None:
            raise ValueError("Reference WCS and shape must be defined before running reprojection. Call define_reference() first.")
        if output_dir is None:
            output_dir = self.config.reproj_dir
        os.makedirs(output_dir, exist_ok=True)

        records = self._build_task_records(
            sci_ext_list=sci_ext_list, dq_ext_list=dq_ext_list,
            exp_idx_list=exp_idx_list, det_idx_list=det_idx_list,
            output_dir=output_dir)
        self._write_manifest(records, output_dir)

        # Partition into already-done vs pending. Pre-filtering pending saves
        # the per-task pool dispatch overhead when most files exist (common
        # on resume).
        existing_paths = []
        pending = []
        for rec in records:
            out_path = os.path.join(output_dir, rec['output_h5'])
            if not replace_existing and os.path.exists(out_path):
                existing_paths.append(out_path)
            else:
                pending.append(rec)

        logger.info(f'[run_reproject] manifest={len(records)} tasks, '
                    f'already_done={len(existing_paths)}, pending={len(pending)}')

        new_success = []
        failures = []
        if pending:
            pending_files = [r['input_fits'] for r in pending]
            pending_exp = [r['exp_idx'] for r in pending]
            pending_det = [r['det_idx'] for r in pending]
            # The incoming sci/dq ext args are per-extension, shared across
            # exposures; the pending records already flatten that
            # (exposure x extension) cross product. With
            # per_task_extensions=True, batch_reproject zips exposure_list
            # with sci_ext_list/dq_ext_list element-wise, so pass one
            # (file, sci_ext, dq_ext) triple per pending task.
            with timer("Reprojection"):
                new_success, failures = batch_reproject(
                    num_processes=max_workers,
                    reproj_func=reproj_func,
                    exposure_list=pending_files,
                    ref_wcs=self.ref_wcs,
                    ref_shape=self.ref_shape,
                    output_dir=output_dir,
                    padding_percentage=padding_percentage,
                    sci_ext_list=[r['sci_ext'] for r in pending],
                    dq_ext_list=[r['dq_ext'] for r in pending],
                    exp_idx_list=pending_exp,
                    det_idx_list=pending_det,
                    replace_existing=replace_existing,
                    reproject_kwargs=reproject_kwargs, reader=reader,
                    per_task_extensions=True,
                )
        else:
            logger.info('[run_reproject] nothing to do; all outputs already exist.')

        if failures:
            self._append_failures(failures)
            logger.warning(f'[run_reproject] logged {len(failures)} failures to '
                           f'{self.failed_log_path}')

        self.reproj_list = sorted(set(existing_paths) | set(new_success))
        # Mirror get_reproj_files so callers always see consistent idx state.
        self.exp_idx_list = []
        self.det_idx_list = []
        for path in self.reproj_list:
            exp_idx, det_idx = parse_reproj_basename(path)
            self.exp_idx_list.append(exp_idx)
            self.det_idx_list.append(det_idx)

    def _check_one(self, path):
        """Read sub_data from a single h5 to check if it loads. Returns
        (path, ok, error_str)."""
        try:
            result = load_reproj_file(path, fields=['sub_data'])
            if result['_is_missing_'] or result.get('sub_data') is None:
                return (path, False, 'load_reproj_file _is_missing_ or sub_data is None')
            return (path, True, None)
        except Exception as e:
            return (path, False, str(e))

    def check_reproj_files(self, quarantine: bool = True, max_workers: int = 8) -> None:
        """Verify each reprojected file loads. Broken files are quarantined
        (moved to ``quarantine_dir``) by default, or deleted if
        ``quarantine=False`` (legacy behavior). Failures are appended to
        ``failed.jsonl`` either way.

        Parameters
        ----------
        quarantine : bool, optional
            When True, move broken files to ``quarantine_dir``; when False,
            delete them (legacy behavior).
        max_workers : int, optional
            Number of worker processes used to load-test the files.

        Returns
        -------
        None
        """
        if not self.reproj_list:
            logger.info('check_reproj_files: nothing to check (reproj_list empty)')
            return
        broken = []
        # Reads are I/O bound; a small ThreadPool would also work, but the
        # existing _hdd_io_semaphore is process-local, so use ProcessPool
        # for symmetry with batch_reproject. max_workers small to avoid HDD
        # seek thrash when files live on the RAID.
        with ProcessPoolExecutor(max_workers=max_workers,
                                 mp_context=worker_pool_context()) as ex:
            futures = {ex.submit(self._check_one, p): p for p in self.reproj_list}
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc='Checking reprojected files',
                            disable=not _state.progress_enabled):
                path, ok, err = fut.result()
                if not ok:
                    broken.append((path, err))
        if not broken:
            logger.info(f'check_reproj_files: all {len(self.reproj_list)} files OK')
            return
        if quarantine:
            os.makedirs(self.quarantine_dir, exist_ok=True)
        records = []
        for path, err in broken:
            base = os.path.basename(path)
            try:
                if quarantine:
                    dest = os.path.join(self.quarantine_dir, base)
                    shutil.move(path, dest)
                    action = f'quarantined to {dest}'
                else:
                    os.remove(path)
                    action = 'deleted'
            except OSError as e:
                action = f'remove/move failed: {e}'
            logger.warning(f'check_reproj_files: {base}: {err} -> {action}')
            # parse idx from filename (best-effort; quarantined names match
            # the exp_NNNN_det_DD.h5 pattern)
            try:
                exp_idx, det_idx = parse_reproj_basename(base)
            except ValueError:
                exp_idx = det_idx = None
            records.append({
                'exp_idx': exp_idx,
                'det_idx': det_idx,
                'input_fits': None,
                'output_file': path,
                'error': f'{err} ({action})',
            })
        self._append_failures(records)
        # Drop the broken paths from reproj_list so downstream stages don't
        # try to consume them.
        broken_set = {p for p, _ in broken}
        self.reproj_list = [p for p in self.reproj_list if p not in broken_set]
        logger.warning(f'check_reproj_files: {len(broken)} broken; '
                       f'{len(self.reproj_list)} remain in reproj_list')

    def get_reproj_files(self, reproj_dir: str | None = None) -> None:
        """Populate ``reproj_list`` / ``exp_idx_list`` / ``det_idx_list`` by
        globbing reprojected ``*.h5`` files and parsing their indices.

        Parameters
        ----------
        reproj_dir : str or None, optional
            Directory to scan for reprojected files. ``None`` uses
            ``self.config.reproj_dir``.

        Returns
        -------
        None
        """
        if reproj_dir is None:
            reproj_dir = self.config.reproj_dir
        self.reproj_list = sorted(glob.glob(os.path.join(reproj_dir, '*.h5')))
        self.det_idx_list = []
        self.exp_idx_list = []
        for file in tqdm(self.reproj_list, disable=not _state.progress_enabled):
            exp_idx, det_idx = parse_reproj_basename(file)
            self.det_idx_list.append(det_idx)
            self.exp_idx_list.append(exp_idx)
        
class Calibrator(Reprojector):
    """Calibration stage: solves jointly for the sky and the instrument's additive offsets.

    An instance works on the frame files of ``reproj_dir`` (default
    ``config.reproj_dir``) and on the reference grid saved at
    ``config.ref_path``, which must exist. :meth:`setup_lsqr` assembles the
    sparse system ``A x = b`` from the frames in ``reproj_list``; the unknowns
    ``x`` are, in order, the sky maps (one block of reference-grid pixels per
    sky component) and the offsets of each chunk map (a per-frame scalar is the
    map of one chunk). :meth:`apply_lsqr` solves the system iteratively (LSMR by
    default), or :meth:`solve_sky_closed_form` solves a sky-only system pixel
    by pixel, and :meth:`save_calibration` writes the calibration file.
    :meth:`load_calibration` reads a saved one back into ``x``; the ``get_*``
    methods split ``x`` into sky maps and offsets.

    ``reproj_list`` may be reassigned before :meth:`setup_lsqr` to solve a
    subset of the frames; the calibration file records the list.
    """
    def __init__(self, config: PipelineConfig, reproj_dir: str | None = None) -> None:
        """Load the reference WCS and reprojected file list for calibration.

        Parameters
        ----------
        config : PipelineConfig
            Run configuration; supplies ``ref_path`` and ``cal_dir``.
        reproj_dir : str or None, optional
            Directory of reprojected inputs. ``None`` uses
            ``self.config.reproj_dir``.

        Returns
        -------
        None
        """
        super().__init__(config)
        self.get_reproj_files(reproj_dir)
        self.ref_wcs, self.ref_shape = wcs_helper.load_from_fits(self.config.ref_path)
        self.A = None
        self.b = None
        self.x = None
        self.pixel_counts = None
        self.pixel_fisher = None
        # Per-pixel cont x line cross moment (2-block sky models). Enables the
        # separability map I_P = Σw²G² − (Σw²G)²/Σw² saved by save_calibration.
        self.pixel_cross = None
        # Set when setup_lsqr parked the pixel state on scratch disk; the
        # arrays are materialised on first use (save_calibration).
        self._pixel_spill = None
        # When setup_lsqr runs its early zero-column compaction (skipped when a
        # constraint row touches an otherwise-uncovered column), it returns a
        # CSR matrix that has already had its zero columns eliminated. ``active_mask`` (length num_cols_full) marks which
        # original columns survived; apply_lsqr uses it to expand the
        # compact solution back to the full layout. Both are None in the
        # uncompacted path.
        self.active_mask = None
        self.num_cols_full = None
        # If set to a non-None float, save_calibration writes it as an
        # informational ``line_fisher_threshold`` attr on the cal file. This is
        # the *recommended* read-time threshold for analysis; the saved
        # skymap_line is always raw (non-destructive). Apply the mask at read
        # time via selfcal.core.lsqr.apply_line_fisher_mask. Default None disables
        # the attr write.
        self.line_fisher_threshold = None
        # Multi-chunk-map state — always lists, even at K=1.
        self.chunk_maps = []
        self.frame_to_groups = []
        self.num_offset_groups_list = []
        self.num_chunks_list = []
        self.col_bases = None  # length K+1; col_bases[K] == the total column count
        self.layout = None  # selfcal.core.layout.SystemLayout, set in setup_lsqr
        # The detector pixels the solve can observe (grid_valid_weight > 0), set in setup_lsqr:
        # the offsets' coverage fractions are taken over a chunk's pixels inside it.
        self.window = None
        self.sky_model = None  # selfcal.models.sky_model.SkyModel, set in setup_lsqr
        self.sky_component_names = None  # set in load_calibration (v3)
        # How the last apply_lsqr ran and stopped (selfcal.core.solve_record.SolveRecord);
        # save_calibration writes it as the cal file's `solve` group.
        self.solve_record = None

    def setup_lsqr(self, chunk_maps: list[np.ndarray] | None = None,
                   grid_valid_weight: np.ndarray | None = None,
                   oversample_factor: int = 1,
                   apply_mask: bool = True, apply_weight: bool = True,
                   max_workers: int = 20,
                   outlier_thresh: float | None = None, outlier_group_edges=None,
                   ignore_list: list[int] | None = None,
                   batch_size: int = 10,
                   offset_regularization: bool = False,
                   reg_weights: list[float] | None = None, adj_infos: list | None = None,
                   det_groups_list: list | None = None,
                   postprocess_func: Callable | None = None,
                   preprocess_func: Callable | None = None,
                   weighted_damping: bool = False, damp_weight: float = 0.0,
                   damp_offset_maps: list[float] | None = None,
                   group_adjacency_maps: list[int] | None = None,
                   det_aux: np.ndarray | None = None,
                   aux_keys: list[str] | None = None,
                   damp_weight_line: float | None = None,
                   offset_model: OffsetModel | None = None,
                   sky_model: SkyModel | None = None,
                   sky_rhs_moments: bool = False,
                   batch_spill_dir: str | None = None,
                   variables=None, weight_function=None, priors: list | None = None,
                   outlier_group_variable: str | None = None, outlier_chunk_groups=None,
                   fixed_sky: bool = False, moments_only: bool = False, reduce=None,
                   min_observations: int | None = None, offset_min_observations: list | None = None,
                   matrix: str = 'stored', window_edge: str = 'partial', functions: str = 'computed',
                   row_order: str = 'frame', rhs_on_disk: bool = False) -> None:
        """Build the LSQR system for K chunk maps.

        ``min_observations``: the sky pixels observed fewer times than this leave
        the solve (``Fit(min_observations=)``; :func:`selfcal.core.system.setup_lsqr`).
        ``window_edge``: the observations at the edge of ``grid_valid_weight > 0``,
        ``'partial'`` or ``'inside'`` (``Fit(window_edge=)``; :func:`selfcal.core.system.setup_lsqr`).
        ``offset_min_observations``: per offset map, its floor or None (``Offsets(min_observations=)``):
        the offsets observed fewer times leave the solve the same way.
        ``matrix``: ``'stored'`` (the matrix's entries) or ``'compact'`` (an
        :class:`~selfcal.core.observations.ObservationTable`, the observations the rows are made from;
        ``sc.Compute(matrix=)``; :func:`selfcal.core.system.setup_lsqr`). ``functions``, with the table:
        ``'computed'`` (the model's functions evaluated at every pass) or ``'stored'`` (their values kept with
        the table; ``sc.Compute(functions=)``). ``row_order``, with the table: ``'frame'`` or ``'sky'`` (its rows
        grouped by ranges of reference pixels; ``sc.Numerics(row_order=)``). ``rhs_on_disk``, with ``row_order='sky'``:
        the right-hand side parked on scratch disk while the rows are regrouped (``sc.Numerics(row_vectors=False)``).

        ``fixed_sky``: the sky is known and subtracted from the data by a frame
        hook (``postprocess_func``): the system fits the offset terms alone, and :meth:`save_calibration` writes the solved
        offsets without sky maps (:func:`selfcal.core.system.setup_lsqr`).
        ``moments_only`` and ``reduce`` build no matrix (see
        :func:`selfcal.core.system.setup_lsqr`): the pixel state alone, or each
        subframe's reduction (``self.reduced``) and the constraint rows
        (``self.constraint_blocks``) beside ``pixel_counts``.

        ``variables`` (a :class:`~selfcal.models.variables.VariableSet`) adds
        data-variable sources beyond ``det_aux`` (per-frame values, sky maps,
        stored layers, derived variables, frame functions);
        ``weight_function`` multiplies every observation's weight by a function
        of data variables; ``priors`` are user prior rows (see
        :func:`selfcal.core.system.setup_lsqr`). An ``offset_model`` block with a
        ``basis`` makes that map's offsets coefficients of known functions of
        data variables.

        ``chunk_maps`` must be a list of K ndarrays sharing one shape. Per-map
        configuration arguments (``reg_weights``, ``adj_infos``,
        ``det_groups_list``) are each either ``None`` (default for every map) or
        length-K lists. A ``ValueError`` is raised on length mismatch.

        Parameters
        ----------
        offset_model : OffsetModel or None, optional
            Recommended way to specify the offset configuration. Bundles the
            per-map ``chunk_maps``/``det_groups_list``/``reg_weights``/``adj_infos``/
            ``basis_list``; when given it overrides all of those flat kwargs.
        sky_model : SkyModel or None, optional
            The sky model (continuum-only, or continuum plus spectral
            components). Defaults to ``SkyModel.continuum_only()``.
        chunk_maps : list of np.ndarray or None, optional
            Deprecated flat kwarg (prefer ``offset_model``). List of K chunk
            maps, each 0-indexed and contiguous, all sharing one shape.
        grid_valid_weight : np.ndarray or None, optional
            Per-grid-pixel weight marking valid pixels.
        oversample_factor : int, optional
            Integer oversampling factor of the working grid relative to ref.
        apply_mask : bool, optional
            Apply the per-frame data-quality mask when accumulating rows.
        apply_weight : bool, optional
            Apply per-sample inverse-variance weighting.
        max_workers : int, optional
            Number of worker processes for the parallel matrix assembly.
        outlier_thresh : float or None, optional
            Sigma threshold for per-pixel outlier rejection during assembly (None, the default: none).
        ignore_list : list of int or None, optional
            Data-quality flag bits to ignore. ``None`` means ignore nothing.
        batch_size : int, optional
            Number of frames processed per worker batch.
        offset_regularization : bool, optional
            Enable the offset regularization block.
        reg_weights : list of float or None, optional
            Deprecated flat kwarg (prefer ``offset_model``). Per-map adjacency
            regularization weights (length K); defaults to all 0.
        adj_infos : list or None, optional
            Deprecated flat kwarg (prefer ``offset_model``). Per-map precomputed
            adjacency information (length K); each entry is a
            ``(chunk_i, chunk_j)`` tuple or ``None``.
        det_groups_list : list or None, optional
            Deprecated flat kwarg (prefer ``offset_model``). Per-map frame→group
            labels (length K); each entry is ``None`` (one group per frame) or
            a length-num_frames array.
        postprocess_func : Callable or None, optional
            Callable applied to each subframe's ``locals()`` after assembly,
            returning the modified ``sub_data``.
        preprocess_func : Callable or None, optional
            Callable applied to each subframe's ``locals()`` before assembly,
            returning the modified ``sub_data``.
        weighted_damping : bool, optional
            Scale the LSQR damping per column by coverage.
        damp_weight : float, optional
            Coverage-weighted damping weight of the first sky term (with ``weighted_damping``; default 0: none).
        damp_offset_maps : list of float or None, optional
            Per-map coverage-weighted offset damping (length K); maps with
            weight 0 stay free.
        group_adjacency_maps : list of int or None, optional
            Maps whose adjacency regularization is emitted once per group
            (weight ``reg_weight·√k``) instead of once per frame. Same normal
            equations, far fewer nonzeros; only useful for det-grouped maps.
        det_aux : list of np.ndarray or None, optional
            Per-pixel aux maps on the detector grid, in ``aux_keys`` order.
        aux_keys : list of str or None, optional
            Names of the ``det_aux`` entries (the keys the sky model's components
            read, e.g. an instrument's wavelength map). ``None`` keeps the
            historical ``['BC', 'BW']`` positional convention.
        damp_weight_line : float or None, optional
            Damping weight of the sky terms after the first that set none of
            their own (default None: none).
        batch_spill_dir : str or None, optional
            When set, workers stream each batch's bulk COO arrays to files
            under this directory instead of SharedMemory (byte-equal output,
            lower peak RAM). ``None`` keeps the pure-SharedMemory path.

        Returns
        -------
        None
        """
        if ignore_list is None:
            ignore_list = []
        # An OffsetModel bundles the per-map offset config; expanding it here to
        # the parallel-list kwargs keeps a single downstream code path that is
        # numerically identical to the equivalent flat-kwarg call. Passing the
        # per-map lists directly (offset_model=None with chunk_maps set) is the
        # deprecated transitional API — still fully supported, but new code
        # should construct an OffsetModel.
        if offset_model is not None:
            om = offset_model.to_setup_kwargs()
            chunk_maps = om['chunk_maps']
            det_groups_list = om['det_groups_list']
            reg_weights = om['reg_weights']
            adj_infos = om['adj_infos']
            basis_list = om['basis_list']
        else:
            basis_list = None
        if offset_model is None and chunk_maps is not None:
            warnings.warn(
                "Passing the offset configuration as flat kwargs (chunk_maps, "
                "det_groups_list, adj_infos, reg_weights) is deprecated. Bundle it into an "
                "OffsetModel and pass offset_model= instead, e.g. "
                "offset_model=OffsetModel([OffsetBlock(chunk_map=cm, "
                "adj_info=adj, ...)]). The flat kwargs still work but will be "
                "removed in a future release.",
                DeprecationWarning, stacklevel=2)

        # K=0 (empty chunk_maps) is allowed ONLY for a sky-only solve: no offset
        # columns, the offset already subtracted from the data (e.g. two-pass
        # pass 2). Requires a sky_model + det_aux so there is still something to
        # fit. Otherwise a non-empty chunk_maps list is required.
        sky_only = (isinstance(chunk_maps, list) and len(chunk_maps) == 0
                    and sky_model is not None)
        if not sky_only and not (isinstance(chunk_maps, list) and len(chunk_maps) >= 1):
            raise ValueError(
                "chunk_maps must be a non-empty list of ndarrays (or pass "
                "offset_model=), unless sky-only (empty chunk_maps + sky_model)")
        K = len(chunk_maps)

        def _check_len(name, val):
            if val is not None and len(val) != K:
                raise ValueError(f"{name} must have length {K} (got {len(val)})")
        _check_len('reg_weights', reg_weights)
        _check_len('adj_infos', adj_infos)
        _check_len('det_groups_list', det_groups_list)

        # The sky is always an explicit SkyModel (continuum-only by default).
        self.sky_model = sky_model if sky_model is not None else SkyModel.continuum_only()

        with timer("Setup LSQR"):
            _setup_result = setup_lsqr(
                self.reproj_list, self.ref_shape,
                chunk_maps=chunk_maps,
                grid_valid_weight=grid_valid_weight,
                apply_mask=apply_mask, apply_weight=apply_weight,
                max_workers=max_workers, outlier_thresh=outlier_thresh,
                outlier_group_edges=outlier_group_edges,
                ignore_list=ignore_list, oversample_factor=oversample_factor,
                batch_size=batch_size, offset_regularization=offset_regularization,
                reg_weights=reg_weights, adj_infos=adj_infos,
                det_groups_list=det_groups_list,
                postprocess_func=postprocess_func, preprocess_func=preprocess_func,
                weighted_damping=weighted_damping, damp_weight=damp_weight,
                damp_offset_maps=damp_offset_maps,
                group_adjacency_maps=group_adjacency_maps, det_aux=det_aux,
                aux_keys=aux_keys, damp_weight_line=damp_weight_line,
                sky_model=self.sky_model,
                sky_rhs_moments=sky_rhs_moments,
                batch_spill_dir=batch_spill_dir,
                basis_list=basis_list, variables=variables,
                weight_function=weight_function, priors=priors,
                outlier_group_variable=outlier_group_variable,
                outlier_chunk_groups=outlier_chunk_groups,
                fixed_sky=fixed_sky, moments_only=moments_only, reduce=reduce,
                min_observations=min_observations, offset_min_observations=offset_min_observations,
                matrix=matrix, window_edge=window_edge, functions=functions, row_order=row_order,
                rhs_on_disk=rhs_on_disk)
            self.fixed_sky = bool(fixed_sky)
            # setup_lsqr returns a SetupResult (named, so no arity branching).
            # When it parked the pixel state on scratch, the three arrays come
            # back as None and `pixel_spill` carries the handle; we leave them
            # there until save_calibration asks for them, so they never sit
            # alongside the CSR and apply_lsqr has nothing to spill.
            r = _setup_result
            self.reduced = getattr(r, 'reduced', None)
            self.constraint_blocks = getattr(r, 'constraint_blocks', None)
            if r is None or getattr(r, 'A', None) is None and getattr(r, 'pixel_counts', None) is None:
                self.A, self.b = None, None
                self.pixel_counts, self.pixel_fisher = None, None
                self.active_mask, self.num_cols_full = None, None
                self.pixel_cross = None
                self.pixel_rhs = None
                self._pixel_spill = None
                self.offset_counts_solved = None
            else:
                self.A, self.b = r.A, r.b
                self.data_rows = getattr(r, 'data_rows', None)
                self.offset_counts_solved = getattr(r, 'offset_counts_solved', None)
                self.pixel_counts = r.pixel_counts
                self.pixel_fisher = r.pixel_fisher
                self.pixel_cross = r.pixel_cross
                self.pixel_rhs = r.pixel_rhs
                self.active_mask = r.active_mask
                self.num_cols_full = (int(r.active_mask.size)
                                      if r.active_mask is not None else None)
                self._pixel_spill = r.pixel_spill

        # Track sky-block count so parse_x / save_calibration / get_skymap
        # all know the sky layout. Derived from the resolved sky model.
        self.num_sky_blocks = self.sky_model.n_blocks

        # Mirror the column layout setup_lsqr computed via the SAME SystemLayout
        # so parse_x / save_calibration don't recompute (and can't drift from)
        # frame_to_group, col_bases, etc.
        num_frames = len(self.reproj_list)
        self.layout = SystemLayout.build(
            self.ref_shape, chunk_maps, num_sky_blocks=self.num_sky_blocks,
            num_frames=num_frames, det_groups_list=det_groups_list, basis_list=basis_list)
        self.chunk_maps = chunk_maps
        self.basis_list = list(basis_list) if basis_list is not None else [None] * len(chunk_maps)
        self.frame_to_groups = self.layout.frame_to_group_list
        self.num_offset_groups_list = self.layout.num_offset_groups_list
        self.num_chunks_list = self.layout.num_chunks_list
        self.col_bases = self.layout.col_bases
        self.window = None if grid_valid_weight is None else np.asarray(grid_valid_weight) > 0

    def solve_sky_closed_form(self, damp_weights) -> np.ndarray:
        """Solve a K=0 SKY-ONLY system in closed form per pixel (no LSQR).

        Requires ``setup_lsqr(chunk_maps=[], sky_model=..., sky_rhs_moments=True)``
        so the per-pixel normal equations are complete. Sets ``self.x`` in the
        full column layout (sky blocks only — there are no offset columns
        in a K=0 solve) so ``save_calibration`` works unchanged.

        ``damp_weights``: each sky term's damping (coverage-weighted Tikhonov per
        block, as in the LSQR path; :meth:`SkyModel.damp_weights`). See
        :func:`selfcal.core.solution.solve_sky_closed_form` for why this
        replaces the iterative solve for sky-only systems.
        """
        from ..core.solution import solve_sky_closed_form as _closed
        if self.chunk_maps:
            raise ValueError("solve_sky_closed_form is for K=0 sky-only systems "
                             "(setup_lsqr(chunk_maps=[]))")
        if getattr(self, 'pixel_rhs', None) is None:
            raise ValueError("pixel_rhs missing — call setup_lsqr(..., sky_rhs_moments=True)")
        self._materialize_pixel_state()
        J = self.num_sky_blocks
        num_sky = self.ref_shape[0] * self.ref_shape[1]
        with timer("Closed-form sky solve"):
            self.x = _closed(self.pixel_fisher, self.pixel_cross, self.pixel_rhs,
                             self.pixel_counts, num_sky, J, damp_weights=list(damp_weights))
        return self.x

    def _materialize_pixel_state(self):
        """Load pixel_counts/fisher/cross if they are parked on scratch disk."""
        if getattr(self, '_pixel_spill', None) is None:
            return
        (self.pixel_counts, self.pixel_fisher,
         self.pixel_cross) = self._pixel_spill.restore()
        self._pixel_spill = None

    def __del__(self):
        """Delete the per-pixel coverage and Fisher arrays if still parked on scratch disk."""
        # A Calibrator dropped without ever saving (an aborted tile, a failed
        # solve) would otherwise leave its parked pixel-state arrays behind
        # on scratch disk — full-reference-grid float64 arrays that reach
        # tens of GB on production-size grids.
        try:
            spill = getattr(self, '_pixel_spill', None)
            if spill is not None:
                spill.discard()
        except Exception:
            pass

    def _spill_pixel_state(self):
        """Park pixel_counts/fisher/cross on scratch disk for the solve.

        They are write-once setup products read again only by
        save_calibration, but they otherwise sit in RAM through the whole
        LSQR solve — their size scales with (reference-grid pixel count) x
        (number of sky blocks) x 8 bytes per array, e.g. ~17 GB apiece for
        a 4-sky-block model on a large tiled grid. setup_lsqr does the same
        round trip across the CSR build; see selfcal.core.spill for why
        this is byte-identical. Returns the spill dir, or None if nothing
        was spilled (below the size threshold).
        """
        spill_dir, _ = spill_pixel_state(self.pixel_counts, self.pixel_fisher,
                                         self.pixel_cross,
                                         label='for the solve')
        if spill_dir is not None:
            self.pixel_counts = self.pixel_fisher = self.pixel_cross = None
        return spill_dir

    def _restore_pixel_state(self, spill_dir):
        """Reload what _spill_pixel_state wrote and remove the scratch dir."""
        (self.pixel_counts, self.pixel_fisher,
         self.pixel_cross) = restore_pixel_state(spill_dir)

    def apply_lsqr(self, x0: np.ndarray | None = None, atol: float = 1e-06,
                   btol: float = 1e-06, damp: float = 0.0, iter_lim: int = 300,
                   precondition: bool = True, solver: str = 'lsmr', use_float32: bool = False,
                   n_threads: int = 32, conlim: float = 1e8, snapshots=None, stop=None, monitor=None,
                   scratch_dir: str | None = None, deflate=None, vectors=None, exclusions=None,
                   signatures=None, held=None, gradient: str = 'recomputed', row_vectors: bool = True,
                   chi_squared: bool = True) -> None:
        """Solve the assembled LSQR system, storing the result in ``self.x`` and the record of the
        solve in ``self.solve_record``. ``chi_squared``: also keep the chi-squared of the solution per sky pixel
        (``self.pixel_chi2``, which :meth:`save_calibration` writes as ``sky_chi2``; made at the end of the solve,
        :func:`~selfcal.core.solve.apply_lsqr`; not for a system without sky unknowns).

        Parameters
        ----------
        x0 : np.ndarray or None, optional
            Initial-guess solution vector. ``None`` starts from zero (or the
            solver's default warm start).
        atol : float, optional
            Absolute stopping tolerance passed to the iterative solver.
        btol : float, optional
            Tolerance on the residual passed to the iterative solver.
        damp : float, optional
            Tikhonov damping applied to the least-squares system (default 0: none).
        iter_lim : int, optional
            Maximum solver iterations.
        precondition : bool, optional
            Enable diagonal preconditioning of the system.
        solver : str, optional
            Iterative solver to use (``'cgls'``, ``'lsqr'`` or ``'lsmr'``).
        use_float32 : bool, optional
            Solve in single precision to halve the working-set memory.
        n_threads : int, optional
            Threads for the parallel sparse matrix-vector products.
        conlim : float, optional
            The solver's condition-estimate stop (default 1e8, the solvers' own); ``0`` turns it
            off. With ``atol = btol = 0`` as well the solve runs exactly ``iter_lim`` iterations
            (``sc.Fit(iterations=N, tolerance=0)``).
        snapshots : SnapshotWriter or None, optional
            Write the solution every ``snapshots.every`` iterations as a cal file
            (:class:`~selfcal.core.snapshots.SnapshotWriter`; :mod:`selfcal.core.snapshots`):
            the cal's parts that do not depend on the solution are written once, before the
            solve (:meth:`write_cal_static`), each snapshot's from the iterate
            (:meth:`write_cal_solution`). The solve and ``self.x`` are unchanged. Snapshots are best
            effort: one that fails is logged and recorded (``snapshots.failed``) and the solve goes
            on; a template that cannot be written turns this solve's snapshots off.
        stop : Stop or None, optional
            Opt-in rules that may end the solve before ``iter_lim`` (a
            :class:`~selfcal.run.recipe.Stop`, ``sc.Fit(stop=...)``; :mod:`selfcal.core.monitor`); the
            record says which rule ended the solve and what it measured.
        monitor : Monitor or None, optional
            Checks every ``monitor.every`` iterations (a :class:`~selfcal.run.schedule.Monitor`): the
            true residual and gradient and the large-scale fit of the sky terms, saved with the
            history. The solve and ``self.x`` are unchanged.
        scratch_dir : str or None, optional
            Where an LSQR solve parks, on disk, the copy of ``b`` it needs for the true residual
            after LSQR has overwritten ``b`` (:func:`~selfcal.core.solve.apply_lsqr`; the run
            engine gives the run's scratch directory). None: no copy, and the true residual is
            recorded as NaN.
        deflate : Deflate or None, optional
            Solve the smooth sky patterns of each sky term directly and iterate on the rest (a
            :class:`~selfcal.run.recipe.Deflate`, ``sc.Fit(deflate=...)``; :mod:`selfcal.core.deflation`):
            the same solution, in fewer iterations when the large scales are what is slow. The record
            keeps what it did (``deflation``).
        vectors : {'float32', 'float64'} or None, optional
            The precision of the solver's vectors (``sc.Fit(vectors=...)``;
            :func:`~selfcal.core.solve.apply_lsqr`). None: the method's own.
        gradient : {'recomputed', 'recurrence'}, optional
            How CGLS has each iteration's gradient (``sc.Numerics(gradient=)``;
            :func:`~selfcal.core.solve.apply_lsqr`).
        row_vectors : bool, optional
            False: no vector of one value per row in the solve (``sc.Numerics(row_vectors=)``;
            :func:`~selfcal.core.solve.apply_lsqr`).
        exclusions, signatures : list or None, optional
            The model's hard constraints (:meth:`~selfcal.models.spec.ModelSpec.column_exclusions`,
            :meth:`~selfcal.models.spec.ModelSpec.signature_exclusions`;
            :func:`~selfcal.core.solve.apply_lsqr`).
        held : array of int or None, optional
            The offset columns of the terms ``Deflate(offsets=)`` leaves out: their response to the
            deflation's patterns is held at zero (:func:`~selfcal.core.solve.apply_lsqr`).

        Returns
        -------
        None
            ``self.x`` holds the solution and ``self.solve_record`` its
            :class:`~selfcal.core.solve_record.SolveRecord` (how it stopped, its final estimates,
            its history per iteration and the true residual ``|b - A x|``), which
            :meth:`save_calibration` writes as the cal file's ``solve`` group.
        """
        if self.A is None or self.b is None:
            raise ValueError("LSQR matrix A and vector b must be set up before applying LSQR.")
        with timer("LSQR"):
            # Hand A / b / x0 to apply_lsqr WITHOUT keeping any reference in this
            # method: a plain `A_local = self.A` local would pin the arrays for the
            # entire solve (the f64 b holds 8 bytes per retained data sample — e.g.
            # ~22 GB at ~2.7e9 rows — and a COO A costs ~12-16 bytes/nnz, i.e.
            # ~140 GB at nnz ~1e10), defeating the release that apply_lsqr's
            # internal `del`/rebinds are meant to enable. The list-pop idiom
            # transfers ownership: after the pops, the callee's parameters hold the
            # only references, so the f64 b really is freed right after its float32
            # cast and the full-layout x0 right after its active_mask compress.
            active_mask_local = getattr(self, "active_mask", None)
            num_cols_full_local = getattr(self, "num_cols_full", None)
            _owned = [self.A, self.b, x0]
            self.A = None
            self.b = None
            self.active_mask = None
            del x0
            # Snapshots: the cal's parts that do not depend on the solution are written once, now,
            # while the pixel state is in memory or parked by the setup (read memory-mapped). They
            # are best effort: a template that cannot be written turns this solve's snapshots off.
            snap = {'scratch_dir': scratch_dir}
            try:
                if snapshots is not None:
                    try:
                        snapshots.bind(self)
                    except Exception as e:
                        snapshots.template_failed(e)
                    else:
                        snap.update(snapshot=snapshots, snapshot_every=snapshots.every)
                if stop is not None or monitor is not None:
                    snap.update(stop=stop, monitor=monitor, sky_names=self._cal_sky_names())
                if deflate is not None:
                    snap.update(deflate=deflate, sky_names=self._cal_sky_names())
                if vectors is not None:
                    snap['vectors'] = vectors
                if gradient != 'recomputed':
                    snap['gradient'] = gradient      # CGLS's gradient by recurrence (``sc.Numerics(gradient=)``)
                if not row_vectors:
                    snap['row_vectors'] = False      # no row-length vector in the solve (``sc.Numerics(row_vectors=)``)
                # Spill setup products unused during the solve; restored (byte
                # identically) in the finally so save_calibration and any
                # post-solve consumer see unchanged state even on error.
                _spill_dir = self._spill_pixel_state()
                try:
                    # the observations' rows, for the chi-squared per sky pixel (none without sky unknowns)
                    rows = (getattr(self, 'data_rows', None)
                            if chi_squared and not getattr(self, 'fixed_sky', False) else None)
                    self.pixel_chi2 = None
                    solved = apply_lsqr(
                        _owned.pop(0), _owned.pop(0), ref_shape=self.ref_shape, x0=_owned.pop(0), a_owned=True,
                        atol=atol, btol=btol, damp=damp, iter_lim=iter_lim, precondition=precondition,
                        solver=solver, use_float32=use_float32, n_threads=n_threads, active_mask=active_mask_local,
                        num_cols_full=num_cols_full_local, conlim=conlim, return_record=True, exclusions=exclusions,
                        signatures=signatures, held=held, chi_squared=rows,
                        **snap)
                    self.x, self.solve_record = solved[:2]
                    if rows is not None:
                        self.pixel_chi2 = solved[2]
                finally:
                    if _spill_dir is not None:
                        self._restore_pixel_state(_spill_dir)
            finally:
                if snapshots is not None:
                    snapshots.close()
            self.num_cols_full = None
            del active_mask_local
            release_free_memory('after the solve')            # the matrix, its deflation, the solver's vectors

    def load_calibration(self, cal_path: str | None = None) -> None:
        """Load a saved calibration (tri-generation schema).

        v3: per-component ``sky/<name>`` groups (any number of sky blocks).
        v2: top-level ``skymap`` + ``offsets/map_m`` (+ optional ``skymap_line``).
        v1: legacy top-level ``offset``.

        Parameters
        ----------
        cal_path : str or None, optional
            Path to the calibration ``.h5``. ``None`` uses
            ``os.path.join(self.config.cal_dir, 'cal.h5')``.

        Returns
        -------
        None
        """
        if cal_path is None:
            cal_path = os.path.join(self.config.cal_dir, 'cal.h5')
        num_frames = len(self.reproj_list)
        num_sky = self.ref_shape[0] * self.ref_shape[1]
        with h5py.File(cal_path, 'r') as f:
            if 'sky' in f:
                # v3: named per-component sky blocks, in declared order.
                names = [n.decode() if isinstance(n, bytes) else n
                         for n in f.attrs['sky_components']]
                sky_maps = [f['sky'][n][:] for n in names]
                self.sky_component_names = names
            else:
                # v2/v1: continuum (+ optional single line via legacy names).
                sky_maps = [f['skymap'][:]]
                if int(f.attrs.get('num_sky_blocks', 1)) == 2 and 'skymap_line' in f:
                    sky_maps.append(f['skymap_line'][:])
                self.sky_component_names = (['continuum', 'line'] if len(sky_maps) == 2
                                            else ['continuum'])
            self.num_sky_blocks = len(sky_maps)
            if 'offsets' in f:
                K = int(f.attrs.get('num_maps', len(f['offsets'])))
                offsets = [f['offsets'][f'map_{m}'][:] for m in range(K)]
                if 'offset_frame_group' in f:          # maps stored once per group of frames: expanded per frame
                    offsets = [o[f['offset_frame_group'][f'map_{m}'][()]] if f'map_{m}' in f['offset_frame_group'] else o
                               for m, o in enumerate(offsets)]
                chunk_maps = ([f['chunk_maps'][f'map_{m}'][:] for m in range(K)]
                              if 'chunk_maps' in f else [])
            else:
                offsets = [f['offset'][:]]
                chunk_maps = []
            if 'frame_scalar' in f:
                raise ValueError(f"{cal_path} holds a separate per-frame scalar (frame_scalar), an older layout "
                                 f"whose offsets miss each frame's level: it is not read; remake it")
        # Rebuild self.x assuming saved offsets are already per-frame expanded
        # (which is what save_calibration writes for all schemas).
        parts = [m.flatten() for m in sky_maps] + [o.flatten() for o in offsets]
        self.x = np.concatenate(parts)
        self.solve_record = None          # this x was read, not solved here
        self.pixel_chi2 = None

        K = len(offsets)
        self.chunk_maps = chunk_maps
        self.frame_to_groups = [np.arange(num_frames) for _ in range(K)]
        self.num_offset_groups_list = [num_frames for _ in range(K)]
        self.num_chunks_list = [int(o.shape[1]) for o in offsets]
        self.col_bases = [self.num_sky_blocks * num_sky]
        for nc in self.num_chunks_list:
            self.col_bases.append(self.col_bases[-1] + num_frames * nc)

    def _stored_by_group(self, m) -> bool:
        """Whether map ``m`` is written once per group of frames, with each frame's group: a term whose offsets
        groups of frames share (its frames do not each have their own; ``per='all'`` or a frame variable)."""
        ftg = np.asarray(self.frame_to_groups[m])
        return not (int(self.num_offset_groups_list[m]) == ftg.size and np.array_equal(ftg, np.arange(ftg.size)))

    def _write_frame_groups(self, f, K):
        """``offset_frame_group/map_<m>``: each frame's group, for the maps stored once per group."""
        maps = [m for m in range(K) if self._stored_by_group(m)]
        if maps:
            grp = f.require_group('offset_frame_group')
            for m in maps:
                grp.create_dataset(f'map_{m}', data=np.asarray(self.frame_to_groups[m], dtype=np.int32), compression='gzip')

    def _offset_rows(self, m, det_offset_m):
        """Map ``m``'s offsets as the cal stores them: per group for a map stored so, else per frame."""
        return np.asarray(det_offset_m) if self._stored_by_group(m) else self._expand_offset(m, det_offset_m)

    def _expand_offset(self, m, det_offset_m):
        """Expand map ``m``'s grouped offsets to per-frame ``(num_frames, num_chunks_m)``."""
        return det_offset_m[self.frame_to_groups[m]]

    def save_calibration(self, cal_dir: str | None = None, cal_file: str = 'cal.h5') -> str:
        """Write the calibration in the new ``offsets/map_m`` group schema.

        Each map's per-frame offset is stored under ``offsets/map_m`` after
        expansion through that map's frame_to_group. Per-map ``chunk_maps/map_m`` arrays are also stored so analysis can
        recover the chunk indexing without round-tripping config. The record
        of the solve (``self.solve_record``, set by :meth:`apply_lsqr`) is
        written as the attributes of the ``solve`` group.

        Parameters
        ----------
        cal_dir : str or None, optional
            Output directory. ``None`` uses ``self.config.cal_dir``.
        cal_file : str, optional
            Output filename within ``cal_dir``.

        Returns
        -------
        str
            The full path the calibration was written to.
        """
        if cal_dir is None:
            cal_dir = self.config.cal_dir
        os.makedirs(cal_dir, exist_ok=True)
        # Materialise the pixel state if setup parked it on scratch. This is
        # its first and only read: it stayed on disk across the CSR build and
        # the whole solve, so it never coexisted with either.
        self._materialize_pixel_state()
        K = len(self.chunk_maps)

        # Generic per-component parse (N sky blocks; block 0 = continuum).
        sky_maps, det_offsets = parse_x_sky(
            self.x, ref_shape=self.ref_shape,
            num_offset_groups_list=self.num_offset_groups_list,
            num_chunks_list=self.num_chunks_list,
            num_sky_blocks=self.num_sky_blocks)

        sky_names, sky_coverages, sky_fishers, map_coverages, map_coverage_fracs = self._cal_static(
            self.pixel_counts, self.pixel_fisher)
        expanded_offsets = [self._offset_rows(m, det_offsets[m]) for m in range(K)]

        # Non-destructive line masking: skymap_line is saved RAW. The
        # Fisher-info threshold (self.line_fisher_threshold) is saved as an
        # informational attr only; analysis applies the mask at read time via
        # ``selfcal.core.lsqr.apply_line_fisher_mask``. This lets analysts
        # sweep the threshold without re-running the calibration solve (many
        # hours of compute at production scale).

        cal_path = os.path.join(cal_dir, cal_file)
        with atomic_path(cal_path) as tmp, h5py.File(tmp, 'w') as f:      # complete or absent
            f.attrs['num_maps'] = K
            if getattr(self, 'fixed_sky', False):
                # The sky was held fixed (subtracted from the data by a frame hook): no unknown of
                # this solve, so the file holds the solved offsets alone.
                f.attrs['fixed_sky'] = True
            else:
                # v3 sky blocks (+ per-block separability + v2 aliases): ONE writer
                # shared with the sky-only producers (selfcal.io.cal_writer).
                write_sky_groups(
                    f, sky_names=sky_names, sky_maps=sky_maps, sky_coverages=sky_coverages,
                    sky_fishers=sky_fishers,
                    pixel_cross=(self.pixel_cross if (getattr(self, 'pixel_cross', None) is not None
                                                      and self.pixel_fisher is not None) else None),
                    pixel_fisher=self.pixel_fisher, ref_shape=self.ref_shape,
                    num_sky_blocks=self.num_sky_blocks,
                    line_fisher_threshold=self.line_fisher_threshold,
                    chi2=getattr(self, 'pixel_chi2', None))
            f.create_dataset('reproj_list', data=np.array(self.reproj_list, dtype='S'))
            offsets_grp = f.create_group('offsets')
            cov_grp = f.create_group('offset_coverage')
            frac_grp = f.create_group('offset_coverage_frac')
            cm_grp = f.create_group('chunk_maps')
            basis_list = getattr(self, 'basis_list', None) or [None] * K
            for m in range(K):
                ds_m = offsets_grp.create_dataset(f'map_{m}', data=expanded_offsets[m], compression='gzip')
                if self._stored_by_group(m):
                    ds_m.attrs['rows'] = 'groups'
                if basis_list[m] is not None:
                    # The map's offsets are coefficients of known functions of data
                    # variables: per frame, n_chunks * n_basis values (chunk-major).
                    ds_m.attrs['n_basis'] = int(basis_list[m].n)
                    ds_m.attrs['basis'] = basis_list[m].coefficient.describe()
                cov_grp.create_dataset(f'map_{m}', data=map_coverages[m], compression='gzip')
                frac_grp.create_dataset(f'map_{m}', data=map_coverage_fracs[m], compression='gzip')
                cm_grp.create_dataset(f'map_{m}', data=self.chunk_maps[m], compression='gzip')
            self._write_solved_coverage(f)
            self._write_frame_groups(f, K)
            if getattr(self, 'solve_record', None) is not None:
                # The record of the solve: attributes of a group (no dataset), so every
                # dataset of the file is what it was before records existed.
                self.solve_record.write(f.create_group('solve'))
        logger.info(f"Calibration saved to {cal_path}")
        return cal_path

    def _cal_sky_names(self):
        """The sky terms' names a cal is written with (block 0 = continuum): the resolved sky
        model's, else synthesized (a loaded or legacy calibration)."""
        if getattr(self, 'sky_model', None) is not None:
            sky_names = list(self.sky_model.names)
        else:
            sky_names = ['continuum'] + [f'line_{j}' for j in range(1, self.num_sky_blocks)]
        # Internal invariant: sky_names is derived from self.sky_model / num_sky_blocks
        # above, so a mismatch is a self-consistency bug, not caller input. Keep as assert.
        assert len(sky_names) == self.num_sky_blocks
        return sky_names

    def _cal_static(self, pixel_counts, pixel_fisher):
        """The parts of a cal that do not depend on the solution, from the pixel state:
        ``(sky_names, sky_coverages, sky_fishers, map_coverages, map_coverage_fracs)`` (the
        offsets' coverage expanded per frame, as the cal stores it)."""
        K = len(self.chunk_maps)
        sky_coverages, offset_coverages_layout, offset_valid_fracs_layout = (
            parse_pixel_counts_sky(
                pixel_counts=pixel_counts, ref_shape=self.ref_shape,
                num_offset_groups_list=self.num_offset_groups_list,
                chunk_maps=self.chunk_maps,
                num_sky_blocks=self.num_sky_blocks,
                num_chunks_list=self.num_chunks_list,
                window=getattr(self, 'window', None)))

        if pixel_fisher is not None:
            sky_fishers = parse_pixel_fisher_sky(
                pixel_fisher=pixel_fisher, ref_shape=self.ref_shape,
                num_sky_blocks=self.num_sky_blocks)
        else:
            sky_fishers = [None] * self.num_sky_blocks

        sky_names = self._cal_sky_names()

        map_coverages = []
        map_coverage_fracs = []
        for m in range(K):
            if self._stored_by_group(m):
                cov_m, frac_m = offset_coverages_layout[m], offset_valid_fracs_layout[m]    # one row per group
            else:
                cov_m = offset_coverages_layout[m][self.frame_to_groups[m]]
                frac_m = offset_valid_fracs_layout[m][self.frame_to_groups[m]]
            map_coverages.append(cov_m)
            map_coverage_fracs.append(frac_m)
        return sky_names, sky_coverages, sky_fishers, map_coverages, map_coverage_fracs

    def write_cal_static(self, f, reproj_list=None) -> None:
        """Write into the open HDF5 file ``f`` the parts of a cal file that do not depend on the
        solution, as :meth:`save_calibration` writes them: the root attributes, the sky terms'
        coverage, Fisher information and separability (with their aliases), ``reproj_list``
        (``reproj_list``, default ``self.reproj_list``), each offset term's coverage and chunk map.
        :meth:`write_cal_solution` completes the file (the snapshots of a solve,
        :mod:`selfcal.core.snapshots`). The pixel state is read where it is: in memory, or
        memory-mapped from the scratch directory the setup parked it in (it stays parked)."""
        if getattr(self, '_pixel_spill', None) is not None:
            counts, fisher, cross = self._pixel_spill.peek()
        else:
            counts, fisher, cross = self.pixel_counts, self.pixel_fisher, getattr(self, 'pixel_cross', None)
        sky_names, sky_coverages, sky_fishers, map_coverages, map_coverage_fracs = self._cal_static(counts, fisher)
        K = len(self.chunk_maps)
        f.attrs['num_maps'] = K
        write_sky_groups(
            f, sky_names=sky_names, sky_maps=None, sky_coverages=sky_coverages, sky_fishers=sky_fishers,
            pixel_cross=cross if (cross is not None and fisher is not None) else None,
            pixel_fisher=fisher, ref_shape=self.ref_shape, num_sky_blocks=self.num_sky_blocks,
            line_fisher_threshold=self.line_fisher_threshold)
        f.create_dataset('reproj_list', data=np.array(self.reproj_list if reproj_list is None else reproj_list,
                                                      dtype='S'))
        cov_grp = f.create_group('offset_coverage')
        frac_grp = f.create_group('offset_coverage_frac')
        cm_grp = f.create_group('chunk_maps')
        for m in range(K):
            cov_grp.create_dataset(f'map_{m}', data=map_coverages[m], compression='gzip')
            frac_grp.create_dataset(f'map_{m}', data=map_coverage_fracs[m], compression='gzip')
            cm_grp.create_dataset(f'map_{m}', data=self.chunk_maps[m], compression='gzip')
        self._write_solved_coverage(f)
        self._write_frame_groups(f, K)

    def _write_solved_coverage(self, f) -> None:
        """``offset_coverage_solved/map_<m>``: with a coverage floor in the solve
        (``Fit(min_observations=)``, ``Offsets(min_observations=)``), each offset's observations that the floor left
        in the solve, laid out as ``offset_coverage/map_<m>`` (which counts every observation the build made, the
        rows the floor zeroed too); nothing without a floor, where the two are the same."""
        counts = getattr(self, 'offset_counts_solved', None)
        if counts is None:
            return
        grp = f.create_group('offset_coverage_solved')
        layout = parse_offset_counts(counts, self.num_offset_groups_list, self.chunk_maps,
                                     num_chunks_list=self.num_chunks_list)
        for m, cov in enumerate(layout):
            rows = cov if self._stored_by_group(m) else cov[self.frame_to_groups[m]]
            grp.create_dataset(f'map_{m}', data=rows, compression='gzip')

    def write_cal_solution(self, f, iterate) -> None:
        """Write into the open HDF5 file ``f`` (holding :meth:`write_cal_static`'s parts) the parts
        of a cal file that depend on the solution, read from ``iterate`` (a
        :class:`~selfcal.core.snapshots.Iterate`, the solution in its full column layout): the sky
        maps ``sky/<name>`` (a band of rows at a time) with their aliases, each offset term's
        ``offsets/map_<m>`` (expanded per frame, with its basis attributes). Every dataset is the
        one :meth:`save_calibration` writes for that solution."""
        L = self.layout
        K = len(self.chunk_maps)
        ref_h, ref_w = self.ref_shape
        num_sky = ref_h * ref_w
        write_sky_maps(f, sky_names=self._cal_sky_names(), ref_shape=self.ref_shape, dtype=iterate.dtype,
                       rows=lambda j, r0, r1: iterate.read(j * num_sky + r0 * ref_w,
                                                           j * num_sky + r1 * ref_w).reshape(r1 - r0, ref_w))
        offsets_grp = f.create_group('offsets')
        basis_list = getattr(self, 'basis_list', None) or [None] * K
        cursor = self.num_sky_blocks * num_sky            # the offsets' columns, as parse_x_sky reads them
        for m in range(K):
            ng, nc = int(L.num_offset_groups_list[m]), int(L.num_chunks_list[m])
            block = iterate.read(cursor, cursor + ng * nc).reshape(ng, nc)
            cursor += ng * nc
            ds_m = offsets_grp.create_dataset(f'map_{m}', data=self._offset_rows(m, block), compression='gzip')
            if self._stored_by_group(m):
                ds_m.attrs['rows'] = 'groups'
            del block
            if basis_list[m] is not None:
                ds_m.attrs['n_basis'] = int(basis_list[m].n)
                ds_m.attrs['basis'] = basis_list[m].coefficient.describe()

    def _sky_names(self):
        """Ordered sky-component names (block 0 = continuum)."""
        if getattr(self, 'sky_model', None) is not None:
            return list(self.sky_model.names)
        if getattr(self, 'sky_component_names', None) is not None:
            return list(self.sky_component_names)
        return ['continuum'] + [f'line_{j}' for j in range(1, self.num_sky_blocks)]

    def _parse_x_helper(self):
        """Parse self.x into ``(sky_maps, det_offsets)``.

        ``sky_maps`` is a length-``num_sky_blocks`` list (block 0 = continuum).
        """
        return parse_x_sky(self.x, ref_shape=self.ref_shape,
            num_offset_groups_list=self.num_offset_groups_list,
            num_chunks_list=self.num_chunks_list,
            num_sky_blocks=self.num_sky_blocks)

    def get_skymap(self) -> np.ndarray:
        """Continuum sky map (block 0)."""
        sky_maps, _o = self._parse_x_helper()
        return sky_maps[0]

    def get_skymap_line(self) -> np.ndarray | None:
        """Back-compat: the first spectral component's map; None if continuum-only.

        For N>2 components, prefer ``get_sky(name)``.
        """
        sky_maps, _o = self._parse_x_helper()
        return sky_maps[1] if len(sky_maps) > 1 else None

    def get_sky(self, name: str) -> np.ndarray:
        """Return the sky map for a named component (e.g. 'continuum', 'pah_3p29').

        Parameters
        ----------
        name : str
            Sky-component name; must be one of ``self._sky_names()``.

        Returns
        -------
        np.ndarray
            The per-pixel amplitude map for that component.
        """
        names = self._sky_names()
        if name not in names:
            raise KeyError(f"sky component {name!r} not in {names}")
        sky_maps, _o = self._parse_x_helper()
        return sky_maps[names.index(name)]

    def get_skymaps(self) -> dict[str, np.ndarray]:
        """All sky-component maps as a name -> ndarray dict."""
        sky_maps, _o = self._parse_x_helper()
        return dict(zip(self._sky_names(), sky_maps))

    def get_offsets(self) -> list[np.ndarray]:
        """Return per-frame expanded offsets, one ndarray per chunk map."""
        _sky, det_offsets = self._parse_x_helper()
        return [self._expand_offset(m, det_offsets[m]) for m in range(len(self.chunk_maps))]

    def get_offset(self) -> np.ndarray:
        """K=1 convenience: return ``get_offsets()[0]``."""
        return self.get_offsets()[0]

    def get_det_offset(self, m: int = 0) -> np.ndarray:
        """Get grouped detector offsets before per-frame expansion.

        Parameters
        ----------
        m : int, optional
            Chunk-map index (0-based).

        Returns
        -------
        np.ndarray
            Grouped offsets of shape ``(num_groups, num_chunks)``.
        """
        _sky, det_offsets = self._parse_x_helper()
        return det_offsets[m]  # shape (num_groups, num_chunks)

class Mosaicker(Reprojector):
    """Mosaic stage: coadds the frames, minus a calibration's offsets, on the reference grid.

    An instance reads the reference grid saved at ``config.ref_path``, which
    must exist, and starts with the frame files of ``reproj_dir`` (default
    ``config.reproj_dir``). :meth:`load_calibration` reads a calibration file
    and replaces ``reproj_list`` with the frame paths recorded in it.
    :meth:`make_mosaic` subtracts each frame's offsets and coadds the frames
    into ``maps``: a mean map and, optionally, standard-deviation and
    sigma-clipped mean maps. :meth:`append_maps` adds further named maps and
    :meth:`save_mosaic` writes them all to one multi-extension FITS file, by
    default in ``config.mos_dir``. ``unit`` (default ``'MJy/sr'``) is the
    ``BUNIT`` of the mean, standard-deviation and sigma-clipped maps.
    """
    def __init__(self, config: PipelineConfig, reproj_dir: str | None = None,
                 unit: str = 'MJy/sr') -> None:
        """Load the reference WCS and reprojected file list for mosaicking.

        Parameters
        ----------
        config : PipelineConfig
            Run configuration; supplies ``ref_path`` and ``mos_dir``.
        reproj_dir : str or None, optional
            Directory of reprojected inputs. ``None`` uses
            ``self.config.reproj_dir``.

        Returns
        -------
        None
        """
        super().__init__(config)
        self.get_reproj_files(reproj_dir)
        self.ref_wcs, self.ref_shape = wcs_helper.load_from_fits(self.config.ref_path)
        self.cal_path = None
        self.cached_list = []
        # Multi-chunk-map state — list-form, with K=1 the legacy single-map case.
        self.offsets = []
        self.offset_coverages = []
        self.offset_coverage_fracs = []
        self.cal_chunk_maps = []  # chunk_maps stored in the cal file (new schema only)
        self.skymap = None
        self.skymap_coverage = None
        self.skymap_fisher = None
        self.skymap_line_fisher = None
        # `unit` = the calibrated data's unit (the instrument's unit) -> FITS BUNIT.
        self.unit = unit
        self.maps = {'mean_map': {'data': None, 'weight': None, 'aux': None, 'unit': unit},
                     'std_map': {'data': None, 'weight': None, 'aux': None, 'unit': unit},
                     'sc_mean_map': {'data': None, 'weight': None, 'aux': None, 'unit': unit}}
        self.mean_offset = 0.0  # mean of map-0 offsets over the valid mask, used in FITS header

    def load_calibration(self, cal_path: str) -> None:
        """Load a saved calibration (dual schema, multi-map aware).

        Populates ``self.offsets`` / ``self.offset_coverages`` /
        ``self.offset_coverage_fracs`` as length-K lists. For the legacy
        single-map schema, K=1 and ``self.cal_chunk_maps`` stays empty. A cal
        of the older layout with a separate per-frame scalar is refused
        (:meth:`~selfcal.io.calfile.CalFile.check_offsets_complete`).

        Parameters
        ----------
        cal_path : str
            Path to the calibration ``.h5`` to load.

        Returns
        -------
        None
        """
        with CalFile(cal_path) as cal:
            if cal.num_maps == 0:
                raise ValueError(f"{cal_path} carries no per-frame offsets (a stitched or sky-only "
                                 f"product); the mosaic needs the cal that solved the frames")
            self.skymap = cal.sky(0)
            self.reproj_list = cal.reproj_list
            self.skymap_coverage = cal.sky_coverage(0)
            self.skymap_fisher = cal.sky_fisher(0)
            names = cal.sky_names
            self.skymap_line_fisher = cal.sky_fisher(names[-1]) if len(names) > 1 else None
            cal.check_offsets_complete()
            # a map stored once per group of frames stays so (a FrameRows): the coadd reads each frame's row from it
            self.offsets = cal.rows('offsets', 'offset')
            self.offset_coverages = cal.rows('offset_coverage', 'offset_coverage')
            self.offset_coverage_fracs = cal.rows('offset_coverage_frac', 'offset_coverage_frac')
            self.offset_coverage_solved = cal.rows('offset_coverage_solved') or None
            self.cal_chunk_maps = cal.chunk_maps
        logger.info(f"Calibration loaded from {cal_path} ({len(self.offsets)} map(s))")
        self.cal_path = cal_path

    def _solved_fracs(self, m, fracs):
        """Map ``m``'s coverage fractions over the observations the solve kept: ``fracs`` (the observed ones, as
        stored) times the solved over the observed counts (0 where nothing was observed); ``fracs`` itself for a map
        without a solved record (None)."""
        solved = self.offset_coverage_solved[m]
        if solved is None:
            return fracs
        observed = self.offset_coverages[m]
        solved = np.asarray(solved.values if isinstance(solved, FrameRows) else solved, dtype=np.float64)
        observed = np.asarray(observed.values if isinstance(observed, FrameRows) else observed, dtype=np.float64)
        return np.where(observed > 0, np.asarray(fracs, dtype=np.float64) * solved / np.maximum(observed, 1.0), 0.0)

    def make_mosaic(self, chunk_maps: list[np.ndarray], grid_valid_weight: np.ndarray,
        oversample_factor: int = 1, apply_mask: bool = True, apply_weight: bool = True,
        max_workers: int = 20,
        make_std_map: bool = False, apply_sigma_clipping: bool = False, sigma: float = 2.0,
        normalize_offset: bool = False, apply_offset: bool = True,
        ignore_list: list[int] | None = None,
        det_offset_funcs: list[Callable] | None = None, cache_batch_size: int = 10,
        coadd_batch_size: int = 10, cache_dir: str = 'cache/',
        cache_intermediate: bool = False, det_aux: np.ndarray | None = None,
        postprocess_func: Callable | None = None,
        valid_chunk_thresh: float = 0.01,
        wav_maps: tuple[np.ndarray, np.ndarray] | None = None, keep_raw: bool = False,
        chunk_coverage: str = 'observed') -> dict:
        """Build coadded maps applying per-map calibration offsets.

        ``keep_raw`` hands ``postprocess_func`` each frame's stored values and flag
        bits too (``raw_data`` / ``flags`` of its context: the data variables
        ``value`` / ``flags``).

        ``chunk_maps`` is a length-K list of (typically grid-resolution) chunk
        maps; ``det_offset_funcs`` is the matching length-K list of
        ``(chunk_map, chunk_offset) -> grid_offset`` callables. The
        per-frame offsets loaded by ``load_calibration`` (one ``(num_frames,
        num_chunks_m)`` array per map) are zeroed where the per-map
        coverage fraction falls below ``valid_chunk_thresh``. A renderer whose
        ``fills_invalid`` is true fills a frame's zeroed chunks from its other
        chunks of that map (:attr:`~selfcal.instruments.base.Chunks.renderers`);
        a chunk the frame observed (a fraction above 0) but below the threshold,
        which nothing fills (another renderer, or a frame with no chunk of the
        map above the threshold), leaves the coadd: its pixels in that frame are
        not coadded (their offset is NaN), so no pixel enters with an offset
        left out. A chunk of fraction 0 (outside the solve's window) keeps its
        zero. ``mean_offset`` is reported on map 0 only and embedded
        in the FITS header by ``save_mosaic`` for legacy compatibility.

        Parameters
        ----------
        chunk_maps : list of np.ndarray
            Length-K list of chunk maps (typically grid-resolution).
        grid_valid_weight : np.ndarray
            Per-grid-pixel weight marking valid pixels.
        oversample_factor : int, optional
            Integer oversampling factor of the working grid relative to ref.
        apply_mask : bool, optional
            Apply the per-frame data-quality mask when coadding.
        apply_weight : bool, optional
            Apply per-sample inverse-variance weighting.
        max_workers : int, optional
            Number of worker processes per ``compute_coadd_map`` call.
        make_std_map : bool, optional
            Also compute the per-pixel standard-deviation map.
        apply_sigma_clipping : bool, optional
            Compute a sigma-clipped mean map (requires ``make_std_map``).
        sigma : float, optional
            Clipping threshold (in sigma) for the sigma-clipped mean.
        normalize_offset : bool, optional
            Subtract ``mean_offset`` from map-0 offsets before coadding.
        apply_offset : bool, optional
            Apply the loaded calibration offsets; when False, coadd raw data.
        ignore_list : list of int or None, optional
            Data-quality flag bits to ignore. ``None`` means ignore nothing.
        det_offset_funcs : list of Callable or None, optional
            Length-K list of ``(chunk_map, chunk_offset) -> grid_offset``
            callables matching ``chunk_maps``.
        cache_batch_size : int, optional
            Batch size for the intermediate-cache pass.
        coadd_batch_size : int, optional
            Batch size for the mean/std/sigma-clip coadd passes.
        cache_dir : str, optional
            Directory for intermediate caches when ``cache_intermediate``.
        cache_intermediate : bool, optional
            Cache per-frame intermediates once, then reuse across passes.
        det_aux : np.ndarray or None, optional
            Auxiliary per-detector array carried alongside the data (e.g. a
            per-sample wavelength map).
        postprocess_func : Callable or None, optional
            Callable applied to each subframe's ``locals()`` after coadding.
        valid_chunk_thresh : float, optional
            Minimum per-map coverage fraction below which a chunk's offset is
            zeroed out (and refilled, or its pixels left out).
        chunk_coverage : {'observed', 'solved'}, optional
            The observations the coverage fraction counts: every one the
            build made (``offset_coverage_frac``, the default), or those the
            solve's coverage floor left in it (``offset_coverage_solved``):
            a chunk whose observations the floor mostly zeroed, held only by
            the few the solve kept, then counts as the chunk of a frame that
            observed it little. Still judged inside the solve's window by its
            observed fraction. A map whose ``offset_coverage_solved`` is None
            (set so by the caller for the terms it subtracts per observation)
            keeps the observed rule.
        wav_maps : (np.ndarray, np.ndarray) or None, optional
            ``(band centre, band width)`` detector-grid maps. When given
            (requires ``make_std_map`` and ``apply_sigma_clipping``), the
            sigma-clip pass also coadds their band-width-weighted per-pixel
            mean and std, added as ``wav_mean_map`` / ``wav_std_map`` (unit
            unset; the instrument's ``wavelength_append`` labels it).

        Returns
        -------
        dict
            ``self.maps`` — the ``mean_map`` / ``std_map`` / ``sc_mean_map``
            entries (each a ``{'data', 'weight', 'aux', 'unit'}`` dict), plus
            the wavelength maps when ``wav_maps`` was given.

        Notes
        -----
        The passes run through ``coadd.run_coadd_schedule``: one pass prepares
        every frame, writes the intermediate cache (if ``cache_intermediate``)
        and accumulates the mean; the std and sigma-clipped passes then read
        the cache (or re-prepare the frames). Accumulation order is fixed
        (batch order, frame order within a batch), so the maps depend only on
        the frames and the batch sizes, not on ``max_workers``.
        """
        if ignore_list is None:
            ignore_list = []
        if not (isinstance(chunk_maps, list) and chunk_maps):
            raise ValueError("chunk_maps must be a non-empty list of ndarrays")
        K = len(chunk_maps)
        if det_offset_funcs is not None:
            if len(det_offset_funcs) != K:
                raise ValueError(f"det_offset_funcs length must match chunk_maps ({K})")
        self.chunk_maps = chunk_maps

        offset_lists_param = None
        if chunk_coverage not in ('observed', 'solved'):
            raise ValueError(f"chunk_coverage={chunk_coverage!r}: 'observed' or 'solved'")
        if (apply_offset and chunk_coverage == 'solved' and self.offsets
                and getattr(self, 'offset_coverage_solved', None) is None):
            raise ValueError(f"{getattr(self, 'cal_path', 'the calibration')}: no offset_coverage_solved, which "
                             "chunk_coverage='solved' judges the "
                             "chunks by: its solve had no coverage floor (the observed coverage is then the solved "
                             "one: chunk_coverage='observed'), or was made before the cal recorded it (2026-11)")
        if apply_offset:
            if self.offsets:
                if len(self.offsets) != K:
                    raise ValueError(
                        f"calibration has {len(self.offsets)} maps but "
                        f"make_mosaic was called with {K} chunk_maps")
                offset_lists_param = []
                for m in range(K):
                    # A map stored once per group of frames (FrameRows) is prepared on its group rows, each weighted
                    # by its frames where frames are counted, and handed to the coadd still so.
                    grouped = isinstance(self.offsets[m], FrameRows)
                    fg = self.offsets[m].frame_group if grouped else None
                    nper = np.bincount(fg, minlength=self.offsets[m].values.shape[0]) if grouped else None
                    off = (self.offsets[m].values if grouped else self.offsets[m]).copy()
                    fracs = self.offset_coverage_fracs[m]
                    fracs = fracs.values if isinstance(fracs, FrameRows) else fracs
                    valid = (fracs if chunk_coverage == 'observed' else self._solved_fracs(m, fracs)) >= valid_chunk_thresh
                    if m == 0:
                        # Legacy compat: report mean_offset on map 0 only.
                        if grouped:
                            n_valid = float(np.sum(nper[:, None] * valid))
                            self.mean_offset = (float(np.sum(nper[:, None] * np.where(valid, off, 0.0))) / n_valid
                                                if n_valid else 0.0)
                        else:
                            self.mean_offset = (float(np.mean(off[valid]))
                                                if np.any(valid) else 0.0)
                        if normalize_offset:
                            off[valid] = off[valid] - self.mean_offset
                    off[~valid] = 0.0
                    # A chunk the frame observed too little that nothing refills leaves the coadd (NaN: its
                    # pixels get no weight); a chunk of fraction 0 (outside the solve's window) keeps its zero.
                    drop = ~valid & (np.asarray(fracs) > 0)
                    if det_offset_funcs is not None and getattr(det_offset_funcs[m], 'fills_invalid', False):
                        drop &= ~valid.any(axis=1, keepdims=True)
                    if drop.any():
                        off = off.astype(np.float64)
                        off[drop] = np.nan
                        n_chunks = int(np.sum(nper[:, None] * drop)) if grouped else int(drop.sum())
                        n_frames = int(nper[drop.any(axis=1)].sum()) if grouped else int(drop.any(axis=1).sum())
                        logger.info(f"Offset map {m}: {n_chunks} chunk(s) of {n_frames} "
                                    f"frame(s) below the coverage fraction {valid_chunk_thresh} with nothing to fill "
                                    f"them: their pixels are left out of the coadd")
                    offset_lists_param.append(FrameRows(off, fg) if grouped else off)
            else:
                logger.warning("Warning: Calibration offsets not available. No offsets will be applied.")

        with timer("Mosaic coadd passes"):
            maps, cached_list = coadd.run_coadd_schedule(
                ref_shape=self.ref_shape,
                file_list=self.reproj_list,
                offset_lists=offset_lists_param,
                apply_weight=apply_weight,
                apply_mask=apply_mask,
                chunk_maps=chunk_maps,
                grid_valid_weight=grid_valid_weight,
                max_workers=max_workers,
                ignore_list=ignore_list,
                det_offset_funcs=det_offset_funcs,
                oversample_factor=oversample_factor,
                cache_batch_size=cache_batch_size,
                coadd_batch_size=coadd_batch_size,
                cache_dir=cache_dir,
                cache_intermediate=cache_intermediate,
                det_aux=det_aux,
                postprocess_func=postprocess_func,
                keep_raw=keep_raw,
                make_std_map=make_std_map,
                apply_sigma_clipping=apply_sigma_clipping,
                sigma=sigma,
                wav_maps=wav_maps)
        self.cached_list = cached_list
        for name, entry in maps.items():
            if name not in self.maps:
                self.maps[name] = {'data': None, 'weight': None, 'aux': None, 'unit': None}
            for key in ('data', 'weight', 'aux'):
                self.maps[name][key] = entry.get(key)

        return self.maps
    
    def append_maps(self, new_maps: dict) -> None:
        """Merge additional named maps into ``self.maps``.

        Parameters
        ----------
        new_maps : dict
            Mapping ``map_name -> {'data', 'weight', 'aux', ...}``; each named
            entry is added to (or overwrites) ``self.maps``.

        Returns
        -------
        None
        """
        for map_name in new_maps:
            self.maps[map_name] = {'data': None, 'weight': None, 'aux': None, 'unit': None}
            for key in new_maps[map_name]:
                self.maps[map_name][key] = new_maps[map_name][key]

    def save_mosaic(self, mos_dir: str | None = None, mos_file: str = 'mosaic.fits',
                    overwrite: bool = False) -> str:
        '''Write ``self.maps`` to a multi-extension FITS mosaic.

        Parameters
        ----------
        mos_dir : str or None, optional
            Output directory. ``None`` uses ``self.config.mos_dir``.
        mos_file : str, optional
            Output filename within ``mos_dir``.
        overwrite : bool, optional
            Overwrite an existing file at the destination path.

        Returns
        -------
        str
            The full path the mosaic was written to.

        Extension naming convention:
        Coadd Maps: 
            - 'MEAN_MAP': Simple mean coadd
            - 'MEAN_MAP_WEIGHT': Weight map for mean coadd
            - 'STD_MAP': Standard deviation of pixel values per pixel
            - 'STD_MAP_WEIGHT': Weight map for std coadd
            - 'SC_MEAN_MAP': Sigma-clipped mean coadd
            - 'SC_MEAN_MAP_WEIGHT': Weight map for sigma-clipped mean coadd
        Auxiliary Maps:
            - 'WAV_MEAN': Mean wavelength map
            - 'WAV_STD': Standard deviation of wavelength map
        A map entry's optional ``'header'`` is a list of cards written after the standard
        ones: ``(key, value[, comment])`` or ``('COMMENT', text)``.
        '''
        if mos_dir is None:
            mos_dir = self.config.mos_dir
        if not os.path.exists(mos_dir):
            os.makedirs(mos_dir)

        mos_path = os.path.join(mos_dir, mos_file)

        hdu_list = []
        for m in self.maps:
            if self.maps[m]['data'] is not None:
                hdu = fits.ImageHDU(data=self.maps[m]['data'], header=self.ref_wcs.to_header())
                hdu.header['NAXIS1'] = self.ref_shape[1]
                hdu.header['NAXIS2'] = self.ref_shape[0]
                hdu.header['NAXIS'] = 2
                hdu.header['BUNIT'] = self.maps[m]['unit']
                hdu.header['EXTNAME'] = m.upper()
                hdu.header['MEANOFF'] = float(self.mean_offset) if np.isfinite(self.mean_offset) else 0.0
                for card in self.maps[m].get('header') or ():         # (key, value[, comment]), or ('COMMENT', text)
                    if card[0] == 'COMMENT':
                        hdu.header.add_comment(card[1])
                    else:
                        hdu.header.set(*card)
                hdu_list.append(hdu)
            if self.maps[m]['weight'] is not None:
                hdu = fits.ImageHDU(data=self.maps[m]['weight'], header=self.ref_wcs.to_header())
                hdu.header['NAXIS1'] = self.ref_shape[1]
                hdu.header['NAXIS2'] = self.ref_shape[0]
                hdu.header['NAXIS'] = 2
                hdu.header['BUNIT'] = 'Weight'
                hdu.header['EXTNAME'] = f"{m.upper()}_WEIGHT"
                hdu_list.append(hdu)
            if self.maps[m]['aux'] is not None:
                hdu = fits.ImageHDU(data=self.maps[m]['aux'], header=self.ref_wcs.to_header())
                hdu.header['NAXIS1'] = self.ref_shape[1]
                hdu.header['NAXIS2'] = self.ref_shape[0]
                hdu.header['NAXIS'] = 2
                hdu.header['BUNIT'] = 'Auxiliary'
                hdu.header['EXTNAME'] = f"{m.upper()}_AUX"
                hdu_list.append(hdu)


        primary_hdu = fits.PrimaryHDU()

        hdul = fits.HDUList([primary_hdu] + hdu_list)
        if os.path.exists(mos_path) and not overwrite:
            raise OSError(f"{mos_path} exists (pass overwrite=True)")
        with atomic_path(mos_path) as tmp:                               # complete or absent
            hdul.writeto(tmp)
        logger.info(f"Mosaic saved to {mos_path}")
        return mos_path
