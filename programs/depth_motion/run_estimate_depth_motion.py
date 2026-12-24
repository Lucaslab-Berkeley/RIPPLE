r"""Estimate motion that depends on a particle's depth, from particles of known pose.

Usage::

    python run_estimate_depth_motion.py estimate_depth_motion_example_config.yaml
    python run_estimate_depth_motion.py config.yaml \
        --movie-dir ../../example/movies \
        --deformation-field ../../example/output/def_field.csv

The particles are a Leopard-EM particle stack CSV, with each particle's defocus refined
(its defocus is its depth), found on the sums of RIPPLE-aligned movies. Each movie is
prepared and warped with the deformation field its alignment run saved (nothing is
re-aligned), and a shift per unit of depth that changes with the exposure is fitted to
its particles. See README.md for the method, the file and its sign conventions.

With ``--movie-dir``, the ``movies`` list of the config is replaced by every movie in
the directory, each with the field ``<stem>_<name>`` next to ``--deformation-field``
(the naming of ``run_align_movies.py``).

Outputs (in ``output.output_dir``): ``<stem>_depth_motion.json`` for every movie, and
``summary.csv`` with each movie's held-out gain and tilt. With
``template_scale.enabled`` (off by default), also ``template_scale.json``: the
particles' size against the exposure, one line for all the movies.
"""

import argparse
import os
from pathlib import Path

from ripple.config.frame_weights_config import FrameWeightsMovie
from ripple.core.template_scale import TemplateScale
from ripple.managers import EstimateDepthMotionManager
from ripple.utils.data_io import MOVIE_EXTENSIONS

CONFIG_PATH = "estimate_depth_motion_example_config.yaml"


def movies_from_directory(
    movie_dir: str, field_template: str
) -> list[FrameWeightsMovie]:
    """Every movie in `movie_dir` that has a saved deformation field.

    Parameters
    ----------
    movie_dir : str
        Directory of movies (eer, mrc/mrcs, tif/tiff; any case).
    field_template : str
        The alignment config's ``deformation_field_output_path``; each movie's field
        is the same path with the file name prefixed by ``<stem>_``.

    Returns
    -------
    list[FrameWeightsMovie]
        One entry per movie with a field; movies without one are reported and skipped.
    """
    template = Path(field_template)
    movies = []
    for name in sorted(os.listdir(movie_dir)):
        if not name.lower().endswith(MOVIE_EXTENSIONS):
            continue
        field = template.with_name(f"{os.path.splitext(name)[0]}_{template.name}")
        if not field.exists():
            print(f"Skipping {name}: no deformation field at {field}")
            continue
        movies.append(
            FrameWeightsMovie(
                movie_path=os.path.join(movie_dir, name),
                deformation_field_path=str(field),
            )
        )
    return movies


def main() -> None:
    """Run the estimator."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("config_path", nargs="?", default=CONFIG_PATH)
    parser.add_argument(
        "--movie-dir", default=None, help="use every movie in this directory"
    )
    parser.add_argument(
        "--deformation-field",
        default=None,
        help="with --movie-dir: the alignment's deformation_field_output_path",
    )
    args = parser.parse_args()
    manager = EstimateDepthMotionManager.from_yaml(args.config_path)
    if args.movie_dir is not None:
        if args.deformation_field is None:
            parser.error("--movie-dir needs --deformation-field")
        manager.movies = movies_from_directory(args.movie_dir, args.deformation_field)
    for stem, motion in manager.run().items():
        check = motion.held_out
        print(
            f"{stem}: tilt up to {motion.tilt_degrees.max():.2f} degrees; held-out "
            f"score {check['gain_percent']:+.2f} +- {check['gain_percent_se']:.2f} % "
            f"({check['particles']} particles; the halves' gradients agree "
            f"{check['gradient_agreement_of_halves']:.2f})"
        )
    if manager.template_scale.enabled:
        scale = TemplateScale.from_json(manager.output.template_scale_path)
        check = scale.held_out
        print(
            f"Template scale: {scale.intercept:+.3f} {scale.slope:+.4f} +- "
            f"{check['slope_se']:.4f} % per e-/A^2 x exposure; held-out score "
            f"{check['gain_percent']:+.2f} +- {check['gain_percent_se']:.2f} %"
        )
    print(f"Wrote {manager.output.output_dir}")


if __name__ == "__main__":
    main()
