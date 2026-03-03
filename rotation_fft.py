#!/usr/bin/env python3
"""Compute rotation frequency spectrum from centroid coordinate text data.

Input text is assumed to be whitespace-delimited numeric columns.

Expected column map in your 0-based specification:
    00: frame
    01: Ax
    02: X-peak
    03: wx
    04: base-x
    05: Ay
    06: Y-peak
    07: wy
    08: base-y
    09: X-residue
    10: Y-residue
    11: error (0 or 1)

This script uses 1-based column indices in CLI options.
By default, x/y are set to X-peak(3) and Y-peak(7).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class SpectrumResult:
    freq: np.ndarray
    amplitude: np.ndarray
    peak_freq: float
    peak_amp: float


@dataclass
class InputStats:
    total_rows: int
    used_rows: int
    dropped_error: int
    dropped_nonfinite: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Complex FFT of centroid trajectory (x,y) for rotation analysis"
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to txt file")
    parser.add_argument(
        "--x-col",
        type=int,
        default=3,
        help="1-based column index for x coordinate (default: 3 = X-peak)",
    )
    parser.add_argument(
        "--y-col",
        type=int,
        default=7,
        help="1-based column index for y coordinate (default: 7 = Y-peak)",
    )
    parser.add_argument(
        "--frame-col",
        type=int,
        default=1,
        help="1-based frame index column. Ignored when --time-col is given (default: 1)",
    )
    parser.add_argument(
        "--time-col",
        type=int,
        default=None,
        help="1-based time[s] column. If omitted, --fps is required",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Frames per second. Optional if --fps-file is provided",
    )
    parser.add_argument(
        "--fps-file",
        type=Path,
        default=None,
        help="Companion file containing fps value (first numeric token is used)",
    )
    parser.add_argument(
        "--error-col",
        type=int,
        default=12,
        help="1-based error flag column (default: 12)",
    )
    parser.add_argument(
        "--error-ok",
        type=float,
        default=0.0,
        help="Rows with error==this value are used (default: 0)",
    )
    parser.add_argument(
        "--no-error-filter",
        action="store_true",
        help="Disable filtering by error flag",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="Start time [s] for analysis window",
    )
    parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="End time [s] for analysis window",
    )
    parser.add_argument(
        "--min-freq",
        type=float,
        default=0.1,
        help="Lower bound [Hz] for peak search (default: 0.1)",
    )
    parser.add_argument(
        "--max-freq",
        type=float,
        default=None,
        help="Upper bound [Hz] for display and peak search",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Disable Hann windowing before FFT",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("fft_spectrum.png"),
        help="Output image path (default: fft_spectrum.png)",
    )
    return parser.parse_args()


def to_zero_based(col_1based: int) -> int:
    if col_1based < 1:
        raise ValueError(f"Column index must be >= 1: {col_1based}")
    return col_1based - 1


def read_fps_from_file(path: Path) -> float:
    if not path.exists():
        raise ValueError(f"fps file not found: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    if not match:
        raise ValueError(f"No numeric fps value found in file: {path}")

    fps = float(match.group(0))
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps} from file: {path}")
    return fps


def resolve_fps(time_col: int | None, fps: float | None, fps_file: Path | None) -> float | None:
    if time_col is not None:
        return None

    if fps is not None:
        if fps <= 0:
            raise ValueError(f"--fps must be > 0, got {fps}")
        return fps

    if fps_file is not None:
        return read_fps_from_file(fps_file)

    raise ValueError("--fps or --fps-file is required when --time-col is omitted")


def load_columns(
    path: Path,
    x_col: int,
    y_col: int,
    frame_col: int,
    time_col: int | None,
    fps: float | None,
    error_col: int,
    error_ok: float,
    use_error_filter: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, InputStats]:
    data = np.loadtxt(path)
    if data.ndim != 2:
        raise ValueError("Input must be a 2D table")

    nrows, ncols = data.shape
    x_idx = to_zero_based(x_col)
    y_idx = to_zero_based(y_col)
    if x_idx >= ncols or y_idx >= ncols:
        raise ValueError(f"x/y column index out of range. ncols={ncols}")

    x = data[:, x_idx]
    y = data[:, y_idx]

    if time_col is not None:
        t_idx = to_zero_based(time_col)
        if t_idx >= ncols:
            raise ValueError(f"time column index out of range. ncols={ncols}")
        t = data[:, t_idx]
    else:
        if fps is None or fps <= 0:
            raise ValueError("--fps is required and must be > 0 when --time-col is omitted")
        f_idx = to_zero_based(frame_col)
        if f_idx >= ncols:
            raise ValueError(f"frame column index out of range. ncols={ncols}")
        frame = data[:, f_idx]
        t = (frame - frame[0]) / fps

    if use_error_filter:
        e_idx = to_zero_based(error_col)
        if e_idx >= ncols:
            raise ValueError(f"error column index out of range. ncols={ncols}")
        err = data[:, e_idx]
        error_valid = np.isclose(err, error_ok)
        dropped_error = int(np.count_nonzero(~error_valid))
    else:
        error_valid = np.ones(nrows, dtype=bool)
        dropped_error = 0

    finite_valid = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    mask = finite_valid & error_valid
    dropped_nonfinite = int(np.count_nonzero(~finite_valid & error_valid))

    if not np.all(mask):
        t, x, y = t[mask], x[mask], y[mask]

    if len(t) < 8:
        raise ValueError("Too few valid samples for FFT")

    stats = InputStats(
        total_rows=nrows,
        used_rows=len(t),
        dropped_error=dropped_error,
        dropped_nonfinite=dropped_nonfinite,
    )
    return t, x, y, stats


def crop_time_range(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    start: float | None,
    end: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if start is None and end is None:
        return t, x, y

    mask = np.ones_like(t, dtype=bool)
    if start is not None:
        mask &= t >= start
    if end is not None:
        mask &= t <= end

    t2, x2, y2 = t[mask], x[mask], y[mask]
    if len(t2) < 8:
        raise ValueError("Selected time range has too few samples for FFT")
    return t2, x2, y2


def estimate_dt(t: np.ndarray) -> float:
    dt = np.diff(t)
    dt_med = float(np.median(dt))
    if dt_med <= 0:
        raise ValueError("Non-positive sampling interval detected")

    # Warn for irregular sampling where direct FFT can be misleading.
    rel_jitter = float(np.max(np.abs(dt - dt_med)) / dt_med)
    if rel_jitter > 0.05:
        print(
            f"[WARN] Sampling interval irregularity is {rel_jitter:.2%}. "
            "Consider interpolation to a uniform grid."
        )
    return dt_med


def compute_spectrum(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    use_window: bool,
    min_freq: float,
    max_freq: float | None,
) -> SpectrumResult:
    dt = estimate_dt(t)
    n = len(t)

    z = (x - np.mean(x)) + 1j * (y - np.mean(y))

    if use_window:
        w = np.hanning(n)
        coherent_gain = np.mean(w)
        z = z * w
    else:
        coherent_gain = 1.0

    f = np.fft.fftfreq(n, d=dt)
    Z = np.fft.fft(z)

    amp = np.abs(Z) / (n * coherent_gain)

    pos = f > 0
    f_pos = f[pos]
    amp_pos = amp[pos]

    search = f_pos >= min_freq
    if max_freq is not None:
        search &= f_pos <= max_freq
    if not np.any(search):
        raise ValueError("No frequencies left for peak search. Check min/max frequency settings.")

    i_local = np.argmax(amp_pos[search])
    f_candidates = f_pos[search]
    a_candidates = amp_pos[search]

    peak_freq = float(f_candidates[i_local])
    peak_amp = float(a_candidates[i_local])

    return SpectrumResult(freq=f_pos, amplitude=amp_pos, peak_freq=peak_freq, peak_amp=peak_amp)


def plot_spectrum(result: SpectrumResult, out_path: Path, max_freq: float | None) -> None:
    plt.figure(figsize=(9, 5))
    plt.plot(result.freq, result.amplitude, lw=1.2)
    plt.axvline(result.peak_freq, color="red", ls="--", lw=1.0)
    plt.text(
        result.peak_freq,
        result.peak_amp,
        f" peak={result.peak_freq:.4f} Hz",
        va="bottom",
        ha="left",
        fontsize=10,
    )

    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Amplitude")
    plt.title("Rotation Spectrum (Complex FFT)")
    plt.grid(alpha=0.25)

    if max_freq is not None:
        plt.xlim(0, max_freq)
    else:
        plt.xlim(left=0)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    fps = resolve_fps(args.time_col, args.fps, args.fps_file)

    t, x, y, stats = load_columns(
        path=args.input,
        x_col=args.x_col,
        y_col=args.y_col,
        frame_col=args.frame_col,
        time_col=args.time_col,
        fps=fps,
        error_col=args.error_col,
        error_ok=args.error_ok,
        use_error_filter=not args.no_error_filter,
    )
    t, x, y = crop_time_range(t, x, y, args.start, args.end)

    result = compute_spectrum(
        t=t,
        x=x,
        y=y,
        use_window=not args.no_window,
        min_freq=args.min_freq,
        max_freq=args.max_freq,
    )

    plot_spectrum(result, args.output, args.max_freq)

    duration = t[-1] - t[0]
    print(f"Rows used: {stats.used_rows}/{stats.total_rows}")
    if not args.no_error_filter:
        print(f"Dropped by error filter: {stats.dropped_error}")
    print(f"Dropped by NaN/Inf: {stats.dropped_nonfinite}")
    if args.time_col is None and fps is not None:
        print(f"FPS: {fps:.6f}")
    else:
        print(f"Time column: {args.time_col}")
    print(f"Columns (1-based): frame={args.frame_col} x={args.x_col} y={args.y_col}")
    print(f"Samples in FFT window: {len(t)}")
    print(f"Duration: {duration:.3f} s")
    print(f"Estimated peak frequency: {result.peak_freq:.6f} Hz")
    print(f"Saved plot: {args.output}")


if __name__ == "__main__":
    main()
