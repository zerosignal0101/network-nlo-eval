"""Numba kernels of the paper Raman coupled ODE (opt-in ``raman_backend="numba"``).

The module is imported **lazily** by
:class:`~network_nlo_eval.models.raman_ode.RamanPaperSpanSolver`: the default
``backend="python"`` never imports it, so the historical path is untouched and
no JIT compilation is triggered.

Kernels provided
----------------
* ``rk4_forward`` / ``rk4_backward``: single-sweep fixed-step RK4 integrators
  with preallocated stage buffers (kept for direct callers and tests).
* ``solve_uniform_numba``: complete uniform-grid coupled Raman fixed-point
  solve (``relaxed``, ``picard``, or ``anderson``) in a single JIT call.
* ``solve_segmented_numba``: complete segmented coupled Raman fixed-point solve
  supporting in-span lumped losses in a single JIT call.

Design notes
------------
* All arguments are contiguous ``float64``/``int64`` arrays or scalars: no
  Python object enters the JIT boundary, so one compilation serves every span
  of a link.
* For small wave counts (typical flex-grid and sparse multiband links,
  ``<= 96`` waves), matrix-vector products use an allocation-free inner loop
  that avoids BLAS call dispatch overhead; larger systems dispatch to
  ``np.dot`` (BLAS ``dgemv``).
* ``cache=True`` writes the compiled artifacts into the system temporary
  directory (``NUMBA_CACHE_DIR`` when set, else
  ``<tmp>/network-nlo-eval-numba-cache``), never into the repository tree.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

if TYPE_CHECKING:
    from network_nlo_eval.core.types import NDArrayFloat, NDArrayInt

try:  # pragma: no cover - the branch without numba is covered by monkeypatch.
    import numba.core.config as _numba_config
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _numba_config = None
    njit = None
    NUMBA_AVAILABLE = False

__all__ = [
    "NUMBA_AVAILABLE",
    "cpu_count_hint",
    "rk4_backward",
    "rk4_forward",
    "solve_segmented_numba",
    "solve_uniform_numba",
]

#: Sub-directory of the system temporary directory used when the caller did not
#: configure ``NUMBA_CACHE_DIR``.
_CACHE_DIR_NAME = "network-nlo-eval-numba-cache"

#: Matrix dimension threshold below which an inline loop beats BLAS ``dgemv``
#: dispatch overhead inside compiled RK4 stages.
_INLINE_MATVEC_MAX_DIM: int = 96

#: Method codes matching ``raman_iteration.RAMAN_ITERATION_METHODS``.
METHOD_RELAXED: int = 0
METHOD_PICARD: int = 1
METHOD_ANDERSON: int = 2

_JitFunction = TypeVar("_JitFunction", bound=Callable[..., Any])


def _redirect_cache() -> None:
    """Point Numba's on-disk cache at the system temporary directory.

    Numba's default locator writes ``.nbc``/``.nbi`` files into the
    ``__pycache__`` directory next to the source file, i.e. into the checkout.
    The locator is chosen when the decorator runs, so assigning
    ``config.CACHE_DIR`` here (before the kernels are defined) is enough.  A
    user-provided ``NUMBA_CACHE_DIR`` always wins.
    """
    if not NUMBA_AVAILABLE or _numba_config is None:
        return
    if _numba_config.CACHE_DIR:
        return
    cache_dir = Path(
        os.environ.get("NUMBA_CACHE_DIR")
        or Path(tempfile.gettempdir()) / _CACHE_DIR_NAME
    )
    _numba_config.CACHE_DIR = str(cache_dir)
    with suppress(
        OSError
    ):  # A read-only temporary directory still permits in-memory compilation.
        cache_dir.mkdir(parents=True, exist_ok=True)


_redirect_cache()


def _jit(function: _JitFunction) -> _JitFunction:
    """Decorate with ``njit(cache=True, nogil=True)``, or leave plain Python."""
    if not NUMBA_AVAILABLE:
        return function
    assert njit is not None
    return cast("_JitFunction", njit(cache=True, nogil=True)(function))


def cpu_count_hint() -> int:
    """Return the CPU count used by the benchmark script (kept here for the report)."""
    return os.cpu_count() or 1


@_jit
def _matvec_into(
    matrix: NDArrayFloat,
    vector: NDArrayFloat,
    out: NDArrayFloat,
) -> None:
    """Compute ``out = matrix @ vector`` without temporary allocation for small sizes."""
    rows = matrix.shape[0]
    cols = matrix.shape[1]
    if rows == 0 or cols == 0:
        for i in range(rows):
            out[i] = 0.0
        return
    if rows <= _INLINE_MATVEC_MAX_DIM and cols <= _INLINE_MATVEC_MAX_DIM:
        for i in range(rows):
            acc = 0.0
            for j in range(cols):
                acc += matrix[i, j] * vector[j]
            out[i] = acc
    else:
        res = np.dot(matrix, vector)
        for i in range(rows):
            out[i] = res[i]


@_jit
def _rhs_forward_rows(
    coupling_fwd: NDArrayFloat,
    fwd_slots: NDArrayInt,
    bw_slots: NDArrayInt,
    alpha_fwd: NDArrayFloat,
    source_fwd: NDArrayFloat,
    ase_source_coeff: NDArrayFloat,
    drive_scale: NDArrayFloat,
    drive_uniform: bool,
    ase_source_scale: float,
    include_ase: bool,
    power: NDArrayFloat,
    ase: NDArrayFloat,
    backward_total: NDArrayFloat,
    total: NDArrayFloat,
    drive: NDArrayFloat,
    gain_fwd: NDArrayFloat,
    src_buf: NDArrayFloat,
    d_power: NDArrayFloat,
    d_ase: NDArrayFloat,
) -> None:
    """Allocation-free forward RHS operating on forward coupling rows only."""
    n_fwd = fwd_slots.size
    n_bw = bw_slots.size
    n_waves = total.size
    for i in range(n_fwd):
        total[fwd_slots[i]] = power[i] + ase[i]
    for i in range(n_bw):
        total[bw_slots[i]] = backward_total[i]
    if drive_uniform:
        drive_ref = total
    else:
        for j in range(n_waves):
            drive[j] = total[j] * drive_scale[j]
        drive_ref = drive
    _matvec_into(coupling_fwd, drive_ref, gain_fwd)
    if not include_ase:
        for i in range(n_fwd):
            p_i = power[i]
            d_power[i] = p_i * gain_fwd[i] - alpha_fwd[i] * p_i
            d_ase[i] = 0.0
        return
    ase_drive = total if ase_source_scale == 2.0 else drive_ref
    _matvec_into(source_fwd, ase_drive, src_buf)
    for i in range(n_fwd):
        p_i = power[i]
        a_i = ase[i]
        g_i = gain_fwd[i]
        al_i = alpha_fwd[i]
        d_power[i] = p_i * g_i - al_i * p_i
        d_ase[i] = g_i * a_i + ase_source_coeff[i] * src_buf[i] - al_i * a_i


@_jit
def _interp_row_into(
    forward_total: NDArrayFloat,
    index: int,
    weight: float,
    total: NDArrayFloat,
) -> None:
    """``total = (1 - w) * row[index] + w * row[index + 1]`` (same as Python)."""
    row0 = forward_total[index]
    row1 = forward_total[index + 1]
    one_minus = 1.0 - weight
    for column in range(total.size):
        total[column] = one_minus * row0[column] + weight * row1[column]


@_jit
def _rhs_backward_rows(
    coupling_bw: NDArrayFloat,
    bw_slots: NDArrayInt,
    alpha_bw: NDArrayFloat,
    drive_scale: NDArrayFloat,
    drive_uniform: bool,
    include_ase: bool,
    power: NDArrayFloat,
    ase: NDArrayFloat,
    total: NDArrayFloat,
    drive: NDArrayFloat,
    gain_bw: NDArrayFloat,
    d_power: NDArrayFloat,
    d_ase: NDArrayFloat,
) -> None:
    """Allocation-free backward RHS on an already interpolated ``total`` row."""
    n_bw = bw_slots.size
    n_waves = total.size
    for i in range(n_bw):
        total[bw_slots[i]] = power[i] + ase[i]
    if drive_uniform:
        drive_ref = total
    else:
        for j in range(n_waves):
            drive[j] = total[j] * drive_scale[j]
        drive_ref = drive
    _matvec_into(coupling_bw, drive_ref, gain_bw)
    if not include_ase:
        for i in range(n_bw):
            p_i = power[i]
            d_power[i] = p_i * gain_bw[i] - alpha_bw[i] * p_i
            d_ase[i] = 0.0
    else:
        for i in range(n_bw):
            p_i = power[i]
            a_i = ase[i]
            g_i = gain_bw[i]
            al_i = alpha_bw[i]
            d_power[i] = p_i * g_i - al_i * p_i
            d_ase[i] = g_i * a_i - al_i * a_i


@_jit
def _rk4_forward_into(
    coupling_fwd: NDArrayFloat,
    fwd_slots: NDArrayInt,
    bw_slots: NDArrayInt,
    alpha_fwd: NDArrayFloat,
    source_fwd: NDArrayFloat,
    ase_source_coeff: NDArrayFloat,
    drive_scale: NDArrayFloat,
    z_m: NDArrayFloat,
    z_start: int,
    n_steps: int,
    power_in: NDArrayFloat,
    ase_in: NDArrayFloat,
    backward_total: NDArrayFloat,
    bw_offset: int,
    drive_uniform: bool,
    ase_source_scale: float,
    include_ase: bool,
    power_out: NDArrayFloat,
    ase_out: NDArrayFloat,
    power_grid: NDArrayFloat,
    ase_grid: NDArrayFloat,
    grid_offset: int,
    samples: NDArrayFloat,
    sample_offset: int,
    total: NDArrayFloat,
    drive: NDArrayFloat,
    gain_fwd: NDArrayFloat,
    src_buf: NDArrayFloat,
    bw_mid: NDArrayFloat,
    p_tmp: NDArrayFloat,
    a_tmp: NDArrayFloat,
    dp1: NDArrayFloat,
    da1: NDArrayFloat,
    dp2: NDArrayFloat,
    da2: NDArrayFloat,
    dp3: NDArrayFloat,
    da3: NDArrayFloat,
    dp4: NDArrayFloat,
    da4: NDArrayFloat,
) -> None:
    """In-place RK4 integration of one forward segment using preallocated buffers."""
    n_fwd = power_in.size
    n_bw = bw_slots.size
    for i in range(n_fwd):
        power_out[i] = power_in[i]
        ase_out[i] = ase_in[i]
        power_grid[grid_offset, i] = power_in[i]
        ase_grid[grid_offset, i] = ase_in[i]

    for step in range(n_steps):
        h = z_m[z_start + step + 1] - z_m[z_start + step]
        half_h = 0.5 * h
        quarter_h = 0.25 * h
        sixth_h = h / 6.0
        bw0 = backward_total[bw_offset + step]
        bw1 = backward_total[bw_offset + step + 1]
        for k in range(n_bw):
            bw_mid[k] = 0.5 * (bw0[k] + bw1[k])

        _rhs_forward_rows(
            coupling_fwd,
            fwd_slots,
            bw_slots,
            alpha_fwd,
            source_fwd,
            ase_source_coeff,
            drive_scale,
            drive_uniform,
            ase_source_scale,
            include_ase,
            power_out,
            ase_out,
            bw0,
            total,
            drive,
            gain_fwd,
            src_buf,
            dp1,
            da1,
        )
        for i in range(n_fwd):
            p_tmp[i] = power_out[i] + half_h * dp1[i]
            a_tmp[i] = ase_out[i] + half_h * da1[i]
        _rhs_forward_rows(
            coupling_fwd,
            fwd_slots,
            bw_slots,
            alpha_fwd,
            source_fwd,
            ase_source_coeff,
            drive_scale,
            drive_uniform,
            ase_source_scale,
            include_ase,
            p_tmp,
            a_tmp,
            bw_mid,
            total,
            drive,
            gain_fwd,
            src_buf,
            dp2,
            da2,
        )
        for i in range(n_fwd):
            p_tmp[i] = power_out[i] + half_h * dp2[i]
            a_tmp[i] = ase_out[i] + half_h * da2[i]
        _rhs_forward_rows(
            coupling_fwd,
            fwd_slots,
            bw_slots,
            alpha_fwd,
            source_fwd,
            ase_source_coeff,
            drive_scale,
            drive_uniform,
            ase_source_scale,
            include_ase,
            p_tmp,
            a_tmp,
            bw_mid,
            total,
            drive,
            gain_fwd,
            src_buf,
            dp3,
            da3,
        )
        for i in range(n_fwd):
            p_tmp[i] = power_out[i] + h * dp3[i]
            a_tmp[i] = ase_out[i] + h * da3[i]
        _rhs_forward_rows(
            coupling_fwd,
            fwd_slots,
            bw_slots,
            alpha_fwd,
            source_fwd,
            ase_source_coeff,
            drive_scale,
            drive_uniform,
            ase_source_scale,
            include_ase,
            p_tmp,
            a_tmp,
            bw1,
            total,
            drive,
            gain_fwd,
            src_buf,
            dp4,
            da4,
        )

        s0 = sample_offset + 2 * step
        s1 = s0 + 1
        g1 = grid_offset + step + 1
        for i in range(n_fwd):
            p_i = power_out[i]
            samples[s0, i] = p_i + half_h * dp1[i] + quarter_h * (dp2[i] - dp1[i])
            p_new = p_i + sixth_h * (dp1[i] + 2.0 * dp2[i] + 2.0 * dp3[i] + dp4[i])
            a_new = ase_out[i] + sixth_h * (
                da1[i] + 2.0 * da2[i] + 2.0 * da3[i] + da4[i]
            )
            power_out[i] = p_new
            ase_out[i] = a_new
            samples[s1, i] = p_new
            power_grid[g1, i] = p_new
            ase_grid[g1, i] = a_new


@_jit
def _rk4_backward_uniform_into(
    coupling_bw: NDArrayFloat,
    bw_slots: NDArrayInt,
    alpha_bw: NDArrayFloat,
    drive_scale: NDArrayFloat,
    z_m: NDArrayFloat,
    interp_index: NDArrayInt,
    interp_weight: NDArrayFloat,
    power_in: NDArrayFloat,
    ase_in: NDArrayFloat,
    forward_total: NDArrayFloat,
    drive_uniform: bool,
    include_ase: bool,
    power_out: NDArrayFloat,
    ase_out: NDArrayFloat,
    power_grid: NDArrayFloat,
    ase_grid: NDArrayFloat,
    total: NDArrayFloat,
    drive: NDArrayFloat,
    gain_bw: NDArrayFloat,
    p_tmp: NDArrayFloat,
    a_tmp: NDArrayFloat,
    dp1: NDArrayFloat,
    da1: NDArrayFloat,
    dp2: NDArrayFloat,
    da2: NDArrayFloat,
    dp3: NDArrayFloat,
    da3: NDArrayFloat,
    dp4: NDArrayFloat,
    da4: NDArrayFloat,
) -> None:
    """In-place uniform-grid backward RK4 using preallocated scratch buffers."""
    n_steps = z_m.size - 1
    n_bw = power_in.size
    for i in range(n_bw):
        power_out[i] = power_in[i]
        ase_out[i] = ase_in[i]
        power_grid[0, i] = power_in[i]
        ase_grid[0, i] = ase_in[i]

    for step in range(n_steps):
        h = z_m[step + 1] - z_m[step]
        half_h = 0.5 * h
        sixth_h = h / 6.0

        _interp_row_into(
            forward_total, interp_index[step, 0], interp_weight[step, 0], total
        )
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            power_out,
            ase_out,
            total,
            drive,
            gain_bw,
            dp1,
            da1,
        )

        _interp_row_into(
            forward_total, interp_index[step, 1], interp_weight[step, 1], total
        )
        for i in range(n_bw):
            p_tmp[i] = power_out[i] + half_h * dp1[i]
            a_tmp[i] = ase_out[i] + half_h * da1[i]
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            p_tmp,
            a_tmp,
            total,
            drive,
            gain_bw,
            dp2,
            da2,
        )
        for i in range(n_bw):
            p_tmp[i] = power_out[i] + half_h * dp2[i]
            a_tmp[i] = ase_out[i] + half_h * da2[i]
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            p_tmp,
            a_tmp,
            total,
            drive,
            gain_bw,
            dp3,
            da3,
        )

        _interp_row_into(
            forward_total, interp_index[step, 2], interp_weight[step, 2], total
        )
        for i in range(n_bw):
            p_tmp[i] = power_out[i] + h * dp3[i]
            a_tmp[i] = ase_out[i] + h * da3[i]
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            p_tmp,
            a_tmp,
            total,
            drive,
            gain_bw,
            dp4,
            da4,
        )

        for i in range(n_bw):
            p_new = power_out[i] + sixth_h * (
                dp1[i] + 2.0 * dp2[i] + 2.0 * dp3[i] + dp4[i]
            )
            a_new = ase_out[i] + sixth_h * (
                da1[i] + 2.0 * da2[i] + 2.0 * da3[i] + da4[i]
            )
            power_out[i] = p_new
            ase_out[i] = a_new
            power_grid[step + 1, i] = p_new
            ase_grid[step + 1, i] = a_new


@_jit
def _rk4_backward_segment_into(
    coupling_bw: NDArrayFloat,
    bw_slots: NDArrayInt,
    alpha_bw: NDArrayFloat,
    drive_scale: NDArrayFloat,
    z_all: NDArrayFloat,
    z_start: int,
    n_steps: int,
    power_io: NDArrayFloat,
    ase_io: NDArrayFloat,
    forward_total: NDArrayFloat,
    row_offset: int,
    drive_uniform: bool,
    include_ase: bool,
    new_backward: NDArrayFloat,
    total: NDArrayFloat,
    drive: NDArrayFloat,
    gain_bw: NDArrayFloat,
    p_tmp: NDArrayFloat,
    a_tmp: NDArrayFloat,
    dp1: NDArrayFloat,
    da1: NDArrayFloat,
    dp2: NDArrayFloat,
    da2: NDArrayFloat,
    dp3: NDArrayFloat,
    da3: NDArrayFloat,
    dp4: NDArrayFloat,
    da4: NDArrayFloat,
) -> None:
    """In-place backward RK4 on one uniform loss-free segment (decreasing z)."""
    n_bw = power_io.size
    n_waves = total.size
    for i in range(n_bw):
        new_backward[row_offset + n_steps, i] = power_io[i] + ase_io[i]

    for step in range(n_steps, 0, -1):
        h = z_all[z_start + step] - z_all[z_start + step - 1]
        half_h = 0.5 * h
        sixth_h = h / 6.0
        r0 = row_offset + step
        r1 = row_offset + step - 1

        for c in range(n_waves):
            total[c] = forward_total[r0, c]
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            power_io,
            ase_io,
            total,
            drive,
            gain_bw,
            dp1,
            da1,
        )

        for c in range(n_waves):
            total[c] = 0.5 * (forward_total[r0, c] + forward_total[r1, c])
        for i in range(n_bw):
            p_tmp[i] = power_io[i] + half_h * dp1[i]
            a_tmp[i] = ase_io[i] + half_h * da1[i]
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            p_tmp,
            a_tmp,
            total,
            drive,
            gain_bw,
            dp2,
            da2,
        )
        for i in range(n_bw):
            p_tmp[i] = power_io[i] + half_h * dp2[i]
            a_tmp[i] = ase_io[i] + half_h * da2[i]
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            p_tmp,
            a_tmp,
            total,
            drive,
            gain_bw,
            dp3,
            da3,
        )

        for c in range(n_waves):
            total[c] = forward_total[r1, c]
        for i in range(n_bw):
            p_tmp[i] = power_io[i] + h * dp3[i]
            a_tmp[i] = ase_io[i] + h * da3[i]
        _rhs_backward_rows(
            coupling_bw,
            bw_slots,
            alpha_bw,
            drive_scale,
            drive_uniform,
            include_ase,
            p_tmp,
            a_tmp,
            total,
            drive,
            gain_bw,
            dp4,
            da4,
        )

        for i in range(n_bw):
            p_new = power_io[i] + sixth_h * (
                dp1[i] + 2.0 * dp2[i] + 2.0 * dp3[i] + dp4[i]
            )
            a_new = ase_io[i] + sixth_h * (
                da1[i] + 2.0 * da2[i] + 2.0 * da3[i] + da4[i]
            )
            power_io[i] = p_new
            ase_io[i] = a_new
            new_backward[r1, i] = p_new + a_new


@_jit
def _anderson_update_flat(
    current_flat: NDArrayFloat,
    mapped_flat: NDArrayFloat,
    hist_maps: NDArrayFloat,
    hist_res: NDArrayFloat,
    fallback_flat: NDArrayFloat,
    hist_len: int,
    has_prev_norm: bool,
    prev_norm: float,
    has_fallback: bool,
    out_flat: NDArrayFloat,
) -> tuple[int, bool, float, bool]:
    """Exact Walker-Ni type-II Anderson update matching ``BackwardPumpIteration``."""
    n = current_flat.size
    norm = 0.0
    all_finite = True
    for i in range(n):
        diff = mapped_flat[i] - current_flat[i]
        if not np.isfinite(diff):
            all_finite = False
        ad = abs(diff)
        norm = max(norm, ad)

    if has_fallback and (
        (not all_finite) or (has_prev_norm and norm > 2.0 * prev_norm)
    ):
        for i in range(n):
            out_flat[i] = fallback_flat[i]
        return 0, False, 0.0, False

    for i in range(n):
        fallback_flat[i] = 0.5 * mapped_flat[i] + 0.5 * current_flat[i]

    if hist_len == 4:
        for slot in range(3):
            for i in range(n):
                hist_maps[slot, i] = hist_maps[slot + 1, i]
                hist_res[slot, i] = hist_res[slot + 1, i]
        slot_idx = 3
    else:
        slot_idx = hist_len
        hist_len += 1

    for i in range(n):
        hist_maps[slot_idx, i] = mapped_flat[i]
        hist_res[slot_idx, i] = mapped_flat[i] - current_flat[i]

    if hist_len < 2 or norm == 0.0 or not all_finite:
        for i in range(n):
            out_flat[i] = fallback_flat[i]
        return hist_len, True, norm, True

    m = hist_len - 1
    delta_r = np.empty((n, m), dtype=np.float64)
    delta_g = np.empty((n, m), dtype=np.float64)
    scale = norm
    for col in range(m):
        for i in range(n):
            dr = hist_res[col + 1, i] - hist_res[col, i]
            dg = hist_maps[col + 1, i] - hist_maps[col, i]
            delta_r[i, col] = dr
            delta_g[i, col] = dg
            adr = abs(dr)
            scale = max(scale, adr)

    a_mat = np.empty((n, m), dtype=np.float64)
    b_vec = np.empty(n, dtype=np.float64)
    inv_scale = 1.0 / scale
    for i in range(n):
        b_vec[i] = hist_res[slot_idx, i] * inv_scale
        for col in range(m):
            a_mat[i, col] = delta_r[i, col] * inv_scale

    u_mat, s_vec, vt_mat = np.linalg.svd(a_mat, full_matrices=False)
    coeffs = np.zeros(m, dtype=np.float64)
    if s_vec.size > 0 and s_vec[0] > 0.0 and np.isfinite(s_vec[0]):
        cutoff = 1.0e-10 * s_vec[0]
        ut_b = np.zeros(s_vec.size, dtype=np.float64)
        for k in range(s_vec.size):
            if s_vec[k] > cutoff:
                acc = 0.0
                for i in range(n):
                    acc += u_mat[i, k] * b_vec[i]
                ut_b[k] = acc / s_vec[k]
        for col in range(m):
            acc = 0.0
            for k in range(s_vec.size):
                acc += vt_mat[k, col] * ut_b[k]
            coeffs[col] = acc

    max_step = 0.0
    valid_proposal = True
    for i in range(n):
        corr = 0.0
        for col in range(m):
            corr += delta_g[i, col] * coeffs[col]
        val = mapped_flat[i] - corr
        if not np.isfinite(val) or val < 0.0:
            valid_proposal = False
            break
        step = abs(val - current_flat[i])
        max_step = max(max_step, step)
        out_flat[i] = val

    if valid_proposal and max_step <= 4.0 * norm:
        return hist_len, True, norm, True

    for i in range(n):
        out_flat[i] = fallback_flat[i]
    return 0, True, norm, True


@_jit
def rk4_forward(
    coupling: NDArrayFloat,
    fwd_slots: NDArrayInt,
    bw_slots: NDArrayInt,
    alpha_fwd: NDArrayFloat,
    source_fwd: NDArrayFloat,
    ase_source_coeff: NDArrayFloat,
    drive_scale: NDArrayFloat,
    z_m: NDArrayFloat,
    power_in: NDArrayFloat,
    ase_in: NDArrayFloat,
    backward_total: NDArrayFloat,
    drive_uniform: bool,
    ase_source_scale: float,
    include_ase: bool,
) -> tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat]:
    """Fixed-step RK4 integration of the forward waves.

    Parameters
    ----------
    coupling : ndarray
        ``(M, M)`` Raman coupling matrix (or ``(n_fwd, M)`` forward rows).
    fwd_slots : ndarray
        ``(n_fwd,)`` indices of the forward waves in the state.
    bw_slots : ndarray
        ``(n_bw,)`` indices of the backward pumps in the state.
    alpha_fwd : ndarray
        ``(n_fwd,)`` attenuation coefficients (1/m).
    source_fwd : ndarray
        ``(n_fwd, M)`` spontaneous-Raman source rows.
    ase_source_coeff : ndarray
        ``(n_fwd,)`` pre-multiplied ``2 h nu B``.
    drive_scale : ndarray
        ``(M,)`` polarization drive factor per wave.
    z_m : ndarray
        ``(n_steps + 1,)`` integration nodes (m).
    power_in : ndarray
        ``(n_fwd,)`` span-input signal/FW-pump power (W).
    ase_in : ndarray
        ``(n_fwd,)`` span-input ASE (W).
    backward_total : ndarray
        ``(n_steps + 1, n_bw)`` backward pump ``P + A`` (W).
    drive_uniform : bool
        ``True`` when every ``drive_scale`` is exactly ``1.0``.
    ase_source_scale : float
        ``2.0`` (total) or ``1.0`` (per-polarization).
    include_ase : bool
        Whether the ASE state is integrated.

    Returns
    -------
    tuple of ndarray
        ``(power_end, ase_end, power_grid, ase_grid, samples)``; identical
        layout to :meth:`RamanPaperSpanSolver._integrate_forward`.
    """
    n_steps = z_m.size - 1
    n_fwd = power_in.size
    n_bw = bw_slots.size
    n_waves = drive_scale.size

    if coupling.shape[0] == n_fwd:
        coupling_fwd = coupling
    else:
        coupling_fwd = np.empty((n_fwd, n_waves), dtype=np.float64)
        for i in range(n_fwd):
            row = fwd_slots[i]
            for j in range(n_waves):
                coupling_fwd[i, j] = coupling[row, j]

    power = np.empty(n_fwd, dtype=np.float64)
    ase = np.empty(n_fwd, dtype=np.float64)
    power_grid = np.empty((n_steps + 1, n_fwd), dtype=np.float64)
    ase_grid = np.empty((n_steps + 1, n_fwd), dtype=np.float64)
    samples = np.empty((2 * n_steps, n_fwd), dtype=np.float64)

    total = np.empty(n_waves, dtype=np.float64)
    drive = np.empty(n_waves, dtype=np.float64)
    gain_fwd = np.empty(n_fwd, dtype=np.float64)
    src_buf = np.empty(n_fwd, dtype=np.float64)
    bw_mid = np.empty(n_bw, dtype=np.float64)
    p_tmp = np.empty(n_fwd, dtype=np.float64)
    a_tmp = np.empty(n_fwd, dtype=np.float64)
    dp1 = np.empty(n_fwd, dtype=np.float64)
    da1 = np.empty(n_fwd, dtype=np.float64)
    dp2 = np.empty(n_fwd, dtype=np.float64)
    da2 = np.empty(n_fwd, dtype=np.float64)
    dp3 = np.empty(n_fwd, dtype=np.float64)
    da3 = np.empty(n_fwd, dtype=np.float64)
    dp4 = np.empty(n_fwd, dtype=np.float64)
    da4 = np.empty(n_fwd, dtype=np.float64)

    _rk4_forward_into(
        coupling_fwd,
        fwd_slots,
        bw_slots,
        alpha_fwd,
        source_fwd,
        ase_source_coeff,
        drive_scale,
        z_m,
        0,
        n_steps,
        power_in,
        ase_in,
        backward_total,
        0,
        drive_uniform,
        ase_source_scale,
        include_ase,
        power,
        ase,
        power_grid,
        ase_grid,
        0,
        samples,
        0,
        total,
        drive,
        gain_fwd,
        src_buf,
        bw_mid,
        p_tmp,
        a_tmp,
        dp1,
        da1,
        dp2,
        da2,
        dp3,
        da3,
        dp4,
        da4,
    )
    return power, ase, power_grid, ase_grid, samples


@_jit
def rk4_backward(
    coupling_bw: NDArrayFloat,
    bw_slots: NDArrayInt,
    alpha_bw: NDArrayFloat,
    drive_scale: NDArrayFloat,
    z_m: NDArrayFloat,
    interp_index: NDArrayInt,
    interp_weight: NDArrayFloat,
    power_in: NDArrayFloat,
    ase_in: NDArrayFloat,
    forward_total: NDArrayFloat,
    drive_uniform: bool,
    include_ase: bool,
) -> tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat]:
    """Fixed-step RK4 integration of the backward pumps in ``s = L - z``."""
    n_steps = z_m.size - 1
    n_bw = power_in.size
    n_waves = drive_scale.size

    power = np.empty(n_bw, dtype=np.float64)
    ase = np.empty(n_bw, dtype=np.float64)
    power_grid = np.empty((n_steps + 1, n_bw), dtype=np.float64)
    ase_grid = np.empty((n_steps + 1, n_bw), dtype=np.float64)

    total = np.empty(n_waves, dtype=np.float64)
    drive = np.empty(n_waves, dtype=np.float64)
    gain_bw = np.empty(n_bw, dtype=np.float64)
    p_tmp = np.empty(n_bw, dtype=np.float64)
    a_tmp = np.empty(n_bw, dtype=np.float64)
    dp1 = np.empty(n_bw, dtype=np.float64)
    da1 = np.empty(n_bw, dtype=np.float64)
    dp2 = np.empty(n_bw, dtype=np.float64)
    da2 = np.empty(n_bw, dtype=np.float64)
    dp3 = np.empty(n_bw, dtype=np.float64)
    da3 = np.empty(n_bw, dtype=np.float64)
    dp4 = np.empty(n_bw, dtype=np.float64)
    da4 = np.empty(n_bw, dtype=np.float64)

    _rk4_backward_uniform_into(
        coupling_bw,
        bw_slots,
        alpha_bw,
        drive_scale,
        z_m,
        interp_index,
        interp_weight,
        power_in,
        ase_in,
        forward_total,
        drive_uniform,
        include_ase,
        power,
        ase,
        power_grid,
        ase_grid,
        total,
        drive,
        gain_bw,
        p_tmp,
        a_tmp,
        dp1,
        da1,
        dp2,
        da2,
        dp3,
        da3,
        dp4,
        da4,
    )
    return power, ase, power_grid, ase_grid


@_jit
def solve_uniform_numba(
    coupling_fwd: NDArrayFloat,
    coupling_bw: NDArrayFloat,
    fwd_slots: NDArrayInt,
    bw_slots: NDArrayInt,
    alpha_fwd: NDArrayFloat,
    alpha_bw: NDArrayFloat,
    source_fwd: NDArrayFloat,
    ase_source_coeff: NDArrayFloat,
    drive_scale: NDArrayFloat,
    z_m: NDArrayFloat,
    interp_index: NDArrayInt,
    interp_weight: NDArrayFloat,
    power_fw_in: NDArrayFloat,
    ase_fw_in: NDArrayFloat,
    power_bw_in: NDArrayFloat,
    bw_initial_total: NDArrayFloat,
    peak_pump: float,
    n_iterations: int,
    tol: float,
    method_code: int,
    pump_depletion: bool,
    drive_uniform: bool,
    ase_source_scale: float,
    include_ase: bool,
) -> tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat, int, bool]:
    """Run the entire uniform-grid coupled Raman solve in one JIT call."""
    n_steps = z_m.size - 1
    n_fwd = power_fw_in.size
    n_bw = bw_slots.size
    n_waves = drive_scale.size

    backward_total = bw_initial_total.copy()
    power_end = np.empty(n_fwd, dtype=np.float64)
    ase_end = np.empty(n_fwd, dtype=np.float64)
    power_grid = np.empty((n_steps + 1, n_fwd), dtype=np.float64)
    ase_grid = np.empty((n_steps + 1, n_fwd), dtype=np.float64)
    samples = np.empty((2 * n_steps, n_fwd), dtype=np.float64)

    total = np.empty(n_waves, dtype=np.float64)
    drive = np.empty(n_waves, dtype=np.float64)
    gain_fwd = np.empty(n_fwd, dtype=np.float64)
    src_buf = np.empty(n_fwd, dtype=np.float64)
    bw_mid = np.empty(n_bw, dtype=np.float64)
    p_tmp_f = np.empty(n_fwd, dtype=np.float64)
    a_tmp_f = np.empty(n_fwd, dtype=np.float64)
    dp1_f = np.empty(n_fwd, dtype=np.float64)
    da1_f = np.empty(n_fwd, dtype=np.float64)
    dp2_f = np.empty(n_fwd, dtype=np.float64)
    da2_f = np.empty(n_fwd, dtype=np.float64)
    dp3_f = np.empty(n_fwd, dtype=np.float64)
    da3_f = np.empty(n_fwd, dtype=np.float64)
    dp4_f = np.empty(n_fwd, dtype=np.float64)
    da4_f = np.empty(n_fwd, dtype=np.float64)

    iterations = 0
    converged = (n_bw == 0) or (not pump_depletion)

    if n_bw > 0 and pump_depletion:
        ase_bw_in = np.zeros(n_bw, dtype=np.float64)
        power_bw_end = np.empty(n_bw, dtype=np.float64)
        ase_bw_end = np.empty(n_bw, dtype=np.float64)
        power_bw_grid = np.empty((n_steps + 1, n_bw), dtype=np.float64)
        ase_bw_grid = np.empty((n_steps + 1, n_bw), dtype=np.float64)
        forward_total = np.empty((n_steps + 1, n_waves), dtype=np.float64)
        new_backward = np.empty((n_steps + 1, n_bw), dtype=np.float64)

        gain_bw = np.empty(n_bw, dtype=np.float64)
        p_tmp_b = np.empty(n_bw, dtype=np.float64)
        a_tmp_b = np.empty(n_bw, dtype=np.float64)
        dp1_b = np.empty(n_bw, dtype=np.float64)
        da1_b = np.empty(n_bw, dtype=np.float64)
        dp2_b = np.empty(n_bw, dtype=np.float64)
        da2_b = np.empty(n_bw, dtype=np.float64)
        dp3_b = np.empty(n_bw, dtype=np.float64)
        da3_b = np.empty(n_bw, dtype=np.float64)
        dp4_b = np.empty(n_bw, dtype=np.float64)
        da4_b = np.empty(n_bw, dtype=np.float64)

        n_flat = (n_steps + 1) * n_bw
        hist_maps = np.empty((4, n_flat), dtype=np.float64)
        hist_res = np.empty((4, n_flat), dtype=np.float64)
        fallback_flat = np.empty(n_flat, dtype=np.float64)
        next_flat = np.empty(n_flat, dtype=np.float64)
        hist_len = 0
        has_prev_norm = False
        prev_norm = 0.0
        has_fallback = False

        for it in range(n_iterations):
            iterations = it + 1
            _rk4_forward_into(
                coupling_fwd,
                fwd_slots,
                bw_slots,
                alpha_fwd,
                source_fwd,
                ase_source_coeff,
                drive_scale,
                z_m,
                0,
                n_steps,
                power_fw_in,
                ase_fw_in,
                backward_total,
                0,
                drive_uniform,
                ase_source_scale,
                include_ase,
                power_end,
                ase_end,
                power_grid,
                ase_grid,
                0,
                samples,
                0,
                total,
                drive,
                gain_fwd,
                src_buf,
                bw_mid,
                p_tmp_f,
                a_tmp_f,
                dp1_f,
                da1_f,
                dp2_f,
                da2_f,
                dp3_f,
                da3_f,
                dp4_f,
                da4_f,
            )
            for row in range(n_steps + 1):
                for i in range(n_fwd):
                    forward_total[row, fwd_slots[i]] = (
                        power_grid[row, i] + ase_grid[row, i]
                    )
                for i in range(n_bw):
                    forward_total[row, bw_slots[i]] = backward_total[row, i]

            _rk4_backward_uniform_into(
                coupling_bw,
                bw_slots,
                alpha_bw,
                drive_scale,
                z_m,
                interp_index,
                interp_weight,
                power_bw_in,
                ase_bw_in,
                forward_total,
                drive_uniform,
                include_ase,
                power_bw_end,
                ase_bw_end,
                power_bw_grid,
                ase_bw_grid,
                total,
                drive,
                gain_bw,
                p_tmp_b,
                a_tmp_b,
                dp1_b,
                da1_b,
                dp2_b,
                da2_b,
                dp3_b,
                da3_b,
                dp4_b,
                da4_b,
            )

            max_diff = 0.0
            for row in range(n_steps + 1):
                rev = n_steps - row
                for i in range(n_bw):
                    nb = power_bw_grid[rev, i] + ase_bw_grid[rev, i]
                    new_backward[row, i] = nb
                    diff = abs(nb - backward_total[row, i])
                    if diff > max_diff or not np.isfinite(diff):
                        max_diff = diff
            change = max_diff / peak_pump
            if change < tol and method_code != METHOD_RELAXED:
                converged = True
                break
            if method_code == METHOD_RELAXED:
                for row in range(n_steps + 1):
                    for i in range(n_bw):
                        backward_total[row, i] = (
                            0.5 * new_backward[row, i] + 0.5 * backward_total[row, i]
                        )
            elif method_code == METHOD_PICARD:
                for row in range(n_steps + 1):
                    for i in range(n_bw):
                        backward_total[row, i] = new_backward[row, i]
            else:
                hist_len, has_prev_norm, prev_norm, has_fallback = (
                    _anderson_update_flat(
                        backward_total.ravel(),
                        new_backward.ravel(),
                        hist_maps,
                        hist_res,
                        fallback_flat,
                        hist_len,
                        has_prev_norm,
                        prev_norm,
                        has_fallback,
                        next_flat,
                    )
                )
                idx = 0
                for row in range(n_steps + 1):
                    for i in range(n_bw):
                        backward_total[row, i] = next_flat[idx]
                        idx += 1
            if change < tol:
                converged = True
                break

    _rk4_forward_into(
        coupling_fwd,
        fwd_slots,
        bw_slots,
        alpha_fwd,
        source_fwd,
        ase_source_coeff,
        drive_scale,
        z_m,
        0,
        n_steps,
        power_fw_in,
        ase_fw_in,
        backward_total,
        0,
        drive_uniform,
        ase_source_scale,
        include_ase,
        power_end,
        ase_end,
        power_grid,
        ase_grid,
        0,
        samples,
        0,
        total,
        drive,
        gain_fwd,
        src_buf,
        bw_mid,
        p_tmp_f,
        a_tmp_f,
        dp1_f,
        da1_f,
        dp2_f,
        da2_f,
        dp3_f,
        da3_f,
        dp4_f,
        da4_f,
    )
    return power_end, ase_end, samples, backward_total, iterations, converged


@_jit
def solve_segmented_numba(
    coupling_fwd: NDArrayFloat,
    coupling_bw: NDArrayFloat,
    fwd_slots: NDArrayInt,
    bw_slots: NDArrayInt,
    alpha_fwd: NDArrayFloat,
    alpha_bw: NDArrayFloat,
    source_fwd: NDArrayFloat,
    ase_source_coeff: NDArrayFloat,
    drive_scale: NDArrayFloat,
    z_all: NDArrayFloat,
    seg_offsets: NDArrayInt,
    loss_factors: NDArrayFloat,
    power_fw_in: NDArrayFloat,
    ase_fw_in: NDArrayFloat,
    power_bw_in: NDArrayFloat,
    bw_initial_all: NDArrayFloat,
    peak_pump: float,
    n_iterations: int,
    tol: float,
    method_code: int,
    pump_depletion: bool,
    drive_uniform: bool,
    ase_source_scale: float,
    include_ase: bool,
) -> tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat, int, bool]:
    """Run the entire segmented (lumped-loss) coupled Raman solve in one JIT call."""
    n_segments = seg_offsets.size - 1
    n_rows = z_all.size
    n_total_steps = n_rows - n_segments
    n_fwd = power_fw_in.size
    n_bw = bw_slots.size
    n_waves = drive_scale.size

    backward_all = bw_initial_all.copy()
    power_cur = np.empty(n_fwd, dtype=np.float64)
    ase_cur = np.empty(n_fwd, dtype=np.float64)
    power_seg_in = np.empty(n_fwd, dtype=np.float64)
    ase_seg_in = np.empty(n_fwd, dtype=np.float64)
    power_grid = np.empty((n_rows, n_fwd), dtype=np.float64)
    ase_grid = np.empty((n_rows, n_fwd), dtype=np.float64)
    samples = np.empty((2 * n_total_steps, n_fwd), dtype=np.float64)

    total = np.empty(n_waves, dtype=np.float64)
    drive = np.empty(n_waves, dtype=np.float64)
    gain_fwd = np.empty(n_fwd, dtype=np.float64)
    src_buf = np.empty(n_fwd, dtype=np.float64)
    bw_mid = np.empty(n_bw, dtype=np.float64)
    p_tmp_f = np.empty(n_fwd, dtype=np.float64)
    a_tmp_f = np.empty(n_fwd, dtype=np.float64)
    dp1_f = np.empty(n_fwd, dtype=np.float64)
    da1_f = np.empty(n_fwd, dtype=np.float64)
    dp2_f = np.empty(n_fwd, dtype=np.float64)
    da2_f = np.empty(n_fwd, dtype=np.float64)
    dp3_f = np.empty(n_fwd, dtype=np.float64)
    da3_f = np.empty(n_fwd, dtype=np.float64)
    dp4_f = np.empty(n_fwd, dtype=np.float64)
    da4_f = np.empty(n_fwd, dtype=np.float64)

    iterations = 0
    converged = (n_bw == 0) or (not pump_depletion)

    if n_bw > 0 and pump_depletion:
        forward_total = np.empty((n_rows, n_waves), dtype=np.float64)
        new_backward = np.empty((n_rows, n_bw), dtype=np.float64)
        bw_p = np.empty(n_bw, dtype=np.float64)
        bw_a = np.empty(n_bw, dtype=np.float64)

        gain_bw = np.empty(n_bw, dtype=np.float64)
        p_tmp_b = np.empty(n_bw, dtype=np.float64)
        a_tmp_b = np.empty(n_bw, dtype=np.float64)
        dp1_b = np.empty(n_bw, dtype=np.float64)
        da1_b = np.empty(n_bw, dtype=np.float64)
        dp2_b = np.empty(n_bw, dtype=np.float64)
        da2_b = np.empty(n_bw, dtype=np.float64)
        dp3_b = np.empty(n_bw, dtype=np.float64)
        da3_b = np.empty(n_bw, dtype=np.float64)
        dp4_b = np.empty(n_bw, dtype=np.float64)
        da4_b = np.empty(n_bw, dtype=np.float64)

        n_flat = n_rows * n_bw
        hist_maps = np.empty((4, n_flat), dtype=np.float64)
        hist_res = np.empty((4, n_flat), dtype=np.float64)
        fallback_flat = np.empty(n_flat, dtype=np.float64)
        next_flat = np.empty(n_flat, dtype=np.float64)
        hist_len = 0
        has_prev_norm = False
        prev_norm = 0.0
        has_fallback = False

        for it in range(n_iterations):
            iterations = it + 1
            for i in range(n_fwd):
                power_seg_in[i] = power_fw_in[i]
                ase_seg_in[i] = ase_fw_in[i]
            sample_off = 0
            for seg in range(n_segments):
                if seg > 0:
                    fac = loss_factors[seg - 1]
                    for i in range(n_fwd):
                        power_seg_in[i] = power_cur[i] * fac
                        ase_seg_in[i] = ase_cur[i] * fac
                row0 = seg_offsets[seg]
                n_seg_steps = seg_offsets[seg + 1] - row0 - 1
                _rk4_forward_into(
                    coupling_fwd,
                    fwd_slots,
                    bw_slots,
                    alpha_fwd,
                    source_fwd,
                    ase_source_coeff,
                    drive_scale,
                    z_all,
                    row0,
                    n_seg_steps,
                    power_seg_in,
                    ase_seg_in,
                    backward_all,
                    row0,
                    drive_uniform,
                    ase_source_scale,
                    include_ase,
                    power_cur,
                    ase_cur,
                    power_grid,
                    ase_grid,
                    row0,
                    samples,
                    sample_off,
                    total,
                    drive,
                    gain_fwd,
                    src_buf,
                    bw_mid,
                    p_tmp_f,
                    a_tmp_f,
                    dp1_f,
                    da1_f,
                    dp2_f,
                    da2_f,
                    dp3_f,
                    da3_f,
                    dp4_f,
                    da4_f,
                )
                sample_off += 2 * n_seg_steps

            for row in range(n_rows):
                for i in range(n_fwd):
                    forward_total[row, fwd_slots[i]] = (
                        power_grid[row, i] + ase_grid[row, i]
                    )
                for i in range(n_bw):
                    forward_total[row, bw_slots[i]] = backward_all[row, i]

            for i in range(n_bw):
                bw_p[i] = power_bw_in[i]
                bw_a[i] = 0.0
            for seg in range(n_segments - 1, -1, -1):
                row0 = seg_offsets[seg]
                n_seg_steps = seg_offsets[seg + 1] - row0 - 1
                _rk4_backward_segment_into(
                    coupling_bw,
                    bw_slots,
                    alpha_bw,
                    drive_scale,
                    z_all,
                    row0,
                    n_seg_steps,
                    bw_p,
                    bw_a,
                    forward_total,
                    row0,
                    drive_uniform,
                    include_ase,
                    new_backward,
                    total,
                    drive,
                    gain_bw,
                    p_tmp_b,
                    a_tmp_b,
                    dp1_b,
                    da1_b,
                    dp2_b,
                    da2_b,
                    dp3_b,
                    da3_b,
                    dp4_b,
                    da4_b,
                )
                if seg > 0:
                    fac = loss_factors[seg - 1]
                    for i in range(n_bw):
                        bw_p[i] *= fac
                        bw_a[i] *= fac

            max_diff = 0.0
            for row in range(n_rows):
                for i in range(n_bw):
                    diff = abs(new_backward[row, i] - backward_all[row, i])
                    if diff > max_diff or not np.isfinite(diff):
                        max_diff = diff
            change = max_diff / peak_pump
            if change < tol and method_code != METHOD_RELAXED:
                converged = True
                break
            if method_code == METHOD_RELAXED:
                for row in range(n_rows):
                    for i in range(n_bw):
                        backward_all[row, i] = (
                            0.5 * new_backward[row, i] + 0.5 * backward_all[row, i]
                        )
            elif method_code == METHOD_PICARD:
                for row in range(n_rows):
                    for i in range(n_bw):
                        backward_all[row, i] = new_backward[row, i]
            else:
                hist_len, has_prev_norm, prev_norm, has_fallback = (
                    _anderson_update_flat(
                        backward_all.ravel(),
                        new_backward.ravel(),
                        hist_maps,
                        hist_res,
                        fallback_flat,
                        hist_len,
                        has_prev_norm,
                        prev_norm,
                        has_fallback,
                        next_flat,
                    )
                )
                idx = 0
                for row in range(n_rows):
                    for i in range(n_bw):
                        backward_all[row, i] = next_flat[idx]
                        idx += 1
            if change < tol:
                converged = True
                break

    for i in range(n_fwd):
        power_seg_in[i] = power_fw_in[i]
        ase_seg_in[i] = ase_fw_in[i]
    sample_off = 0
    for seg in range(n_segments):
        if seg > 0:
            fac = loss_factors[seg - 1]
            for i in range(n_fwd):
                power_seg_in[i] = power_cur[i] * fac
                ase_seg_in[i] = ase_cur[i] * fac
        row0 = seg_offsets[seg]
        n_seg_steps = seg_offsets[seg + 1] - row0 - 1
        _rk4_forward_into(
            coupling_fwd,
            fwd_slots,
            bw_slots,
            alpha_fwd,
            source_fwd,
            ase_source_coeff,
            drive_scale,
            z_all,
            row0,
            n_seg_steps,
            power_seg_in,
            ase_seg_in,
            backward_all,
            row0,
            drive_uniform,
            ase_source_scale,
            include_ase,
            power_cur,
            ase_cur,
            power_grid,
            ase_grid,
            row0,
            samples,
            sample_off,
            total,
            drive,
            gain_fwd,
            src_buf,
            bw_mid,
            p_tmp_f,
            a_tmp_f,
            dp1_f,
            da1_f,
            dp2_f,
            da2_f,
            dp3_f,
            da3_f,
            dp4_f,
            da4_f,
        )
        sample_off += 2 * n_seg_steps

    return power_cur, ase_cur, samples, backward_all[0].copy(), iterations, converged
