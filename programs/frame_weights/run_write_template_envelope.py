r"""Write a template envelope file: the default, or matched to a frame weight table.

Usage::

    python run_write_template_envelope.py --dose-end 50 -o template_envelope.csv
    python run_write_template_envelope.py --dose-end 50 \
        --frame-weights frame_weights.json -o template_envelope.csv

A template searched against a frame-weighted sum should carry the sum's signal
envelope. This writes that envelope for sums over ``[--dose-start, --dose-end]``
e-/A^2, with the frame weights of ``--frame-weights`` (a table from
``run_estimate_frame_weights.py``) or, without it, RIPPLE's default curve. The file is
a radial curve, ``frequency,envelope`` rows with the frequency in 1/A, that ttsim3d
applies to a simulated template.
"""

import argparse

from ripple.core.frame_weight_table import (
    ENVELOPE_MAX_FREQUENCY,
    ENVELOPE_N_SAMPLES,
    FrameWeightTable,
    envelope_frequencies,
    matched_envelope,
    template_frame_table,
    write_envelope_csv,
)


def write_template_envelope(  # pylint: disable=too-many-arguments
    output_path: str,
    dose_end: float,
    dose_start: float = 0.0,
    frame_weights: str | None = None,
    dose_per_frame: float = 1.0,
    max_frequency: float = ENVELOPE_MAX_FREQUENCY,
    n_samples: int = ENVELOPE_N_SAMPLES,
) -> None:
    """Write the template envelope for sums over ``[dose_start, dose_end]``.

    Parameters
    ----------
    output_path : str
        The CSV file to write.
    dose_end : float
        Exposure at the end of the sums, in e-/A^2.
    dose_start : float
        Exposure at the start of the sums, in e-/A^2. Default 0.
    frame_weights : str | None
        A frame weight table (JSON). None uses the default curve.
    dose_per_frame : float
        Exposure per frame over which the envelope is computed. Default 1.
    max_frequency : float
        Last frequency written, in 1/A. Default 1 (Nyquist of a 0.5 A template).
    n_samples : int
        Number of frequencies written, from 0 to `max_frequency`.
    """
    table = None if frame_weights is None else FrameWeightTable.from_json(frame_weights)
    frames = template_frame_table(dose_start, dose_end, table, dose_per_frame)
    k = envelope_frequencies(max_frequency, n_samples)
    write_envelope_csv(
        output_path,
        k,
        matched_envelope(k, frames),
        comments={
            "program": "RIPPLE write_template_envelope",
            "frame_weights": frame_weights or "default",
            "dose_range": [dose_start, dose_end],
        },
    )


def main() -> None:
    """Parse the command line and write the envelope."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("-o", "--output", required=True, help="Output CSV path.")
    parser.add_argument("--dose-start", type=float, default=0.0, help="e-/A^2")
    parser.add_argument("--dose-end", type=float, required=True, help="e-/A^2")
    parser.add_argument(
        "--frame-weights",
        default=None,
        help="Frame weight table JSON (default: RIPPLE's default curve).",
    )
    parser.add_argument("--dose-per-frame", type=float, default=1.0, help="e-/A^2")
    parser.add_argument(
        "--max-frequency",
        type=float,
        default=ENVELOPE_MAX_FREQUENCY,
        help="Last frequency written, 1/A.",
    )
    args = parser.parse_args()
    write_template_envelope(
        args.output,
        dose_end=args.dose_end,
        dose_start=args.dose_start,
        frame_weights=args.frame_weights,
        dose_per_frame=args.dose_per_frame,
        max_frequency=args.max_frequency,
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
