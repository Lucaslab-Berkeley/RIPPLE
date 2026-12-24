# Motion that depends on depth

Frame alignment gives every particle at an image position the same shift. A lamella
that tilts slightly under the beam also moves its particles by an amount proportional to
their depth, and a deformation field over the image cannot represent that. The sum is
then blurred for particles far from the depth the alignment fits best.

`run_estimate_depth_motion.py` measures this motion for each movie, on top of the saved
alignment, from particles that a first 2DTM search found and refined:

```sh
python run_estimate_depth_motion.py estimate_depth_motion_example_config.yaml
```

## What is fitted

In frame group `f`, a particle at defocus `D` is displaced by

```
u_f(D) = shift_f + gradient_f * (D - reference_defocus)
```

`shift` and `gradient` are natural cubic splines of the exposure with a few knots, denser
early, where the motion is fast. They maximise the summed correlation of the movie's
particles with their template projections, at fixed pose and defocus, with a small free
offset for each particle's position. The frames keep the weights and the whitening they
have in the sum.

A mean gradient over the movie only moves each particle to another fixed position, which
cannot be told from the particles' own positions. `shift` and `gradient` are therefore
centred: their weighted mean over the frames is zero, so for any depth the corrected sum
does not move as a whole.

The particles need:

* a refined defocus each (it is their depth), and a spread of depths;
* a large enough number. With a few tens of particles, or a very small tilt, the
  fit can be mostly noise. Check the held-out numbers.

## Output

`<stem>_depth_motion.json` for each movie:

| Key | Meaning |
|---|---|
| `conventions` | the units and signs below, in words |
| `reference_defocus` | absolute defocus at which the displacement is `shift` (Å) |
| `exposure_start`, `exposure_end` | exposure of each frame group (e⁻/Å², with any pre-exposure) |
| `shift_y`, `shift_x` | displacement at `reference_defocus` (Å) |
| `gradient_y`, `gradient_x` | displacement per Å of defocus (dimensionless: the tangent of a tilt) |
| `weight` | each group's share of the sum (sums to 1); the centring uses it |
| `spline` | the knots and the curves' values there, to evaluate the curves at other exposures |
| `held_out` | the check below |
| `provenance` | how the file was made |

**Signs.** The displacement is where the particle *is*: a particle at `p` in the sum is at
`p + u_f` in group `f`, as with RIPPLE's deformation fields. To correct a frame for one
depth, move its content by `-u_f`: `corrected(p) = frame(p + u_f)`, or multiply its
Fourier transform by `exp(+2πi k·u_f)`. y is the slow image axis (rows), and comes first.
Defocus is positive for underfocus: `(defocus_u + defocus_v) / 2` plus the relative
defocus of a Leopard-EM particle table.

`ripple.core.depth_motion.DepthMotion` reads the file. `displacement(defocus, exposure,
weight)` gives `u` at any defocus, for any fractionation of the same exposure, centred
again under that sum's weights.

**Held-out check.** The curves are fitted again on each random half of the particles and
the other half is scored: each particle's best score near its position, with the motion
and without it. `summary.csv` lists this for every movie:

* `gain_percent` ± `gain_percent_se`: mean change in the score of particles that were not
  fitted. The program warns if it is not clearly above zero.
* `gradient_agreement_of_halves`: correlation of the two halves' gradient curves.
* `fitted_gain_percent`: the same change for the particles that were fitted.

## Using it in a search

A search already evaluates planes of defocus, and defocus is depth. So each plane can be
searched on its own sum, corrected for that plane's depth. `run_resum.py`
(`programs/align_movie`) writes those sums from the saved deformation field, with the
frame weights of `output_config.dose_weighting`:

```yaml
depth_sums:
  depth_motion_path: my_movie_depth_motion.json
  defocus: 9500.0                             # the search's (defocus_u + defocus_v) / 2
  defocus_offsets: [-400, -200, 0, 200, 400]  # its relative defocus values
  output_path: my_movie_depth_sum.mrc         # my_movie_depth_sum_dz+0200.mrc, ...
```

`my_movie_depth_sum_planes.csv` lists each file's absolute defocus. A particle is best
corrected in the plane nearest its own depth. The displacements are centred again for the
frames being summed, so no plane moves as a whole. `group_sums` writes the dose-weighted
sum split into groups of frames instead, for a search that shifts them itself.

Both also write `<name>_shares.csv`, each frame's share of the sum at every spatial
frequency. It has one row per summed frame: `exposure_start` and `exposure_end` (e⁻/Å²),
then one column per frequency, headed by the frequency in 1/Å, evenly spaced from 0 to
Nyquist. A share is the frame's squared normalised weight, so each frequency's column sums
to 1, and adding up a group's rows gives the group's share. The displacements are centred
under these shares averaged over 10-3.5 Å (evenly over the band's area, so each frequency
counts in proportion to itself), which is also the `weight` in `<name>_groups.csv`.

If the frame weights match the damage, the shares are also how much of a particle's signal
each frame holds. A particle at defocus `D` then appears in the plane at defocus `d` as
`sum_f share_f(k) exp(-2πi k·(u_f(D) - u_f(d)))` times the transform of its unblurred
image: what the sum would show, at the same place, if the particle had not moved. In the
uncorrected sum, `u_f(d)` is zero.

Two precautions belong to the search, not to RIPPLE:

* **Match the noise level between planes.** Shifting the frames differently in each plane
  smears the specimen's structure and lowers the local spread of the correlations. If one
  spread is pooled over all planes, scores rise everywhere, whichever way the specimen is
  taken to tilt. Scale each plane to the local noise power of the uncorrected sum.
* **Subtract other particles frame by frame.** If particles of another kind are subtracted
  before the search, subtract each from every frame where that frame shows it (at its own
  depth's displacement). Subtracted at their mean position, they reappear in the planes
  of other depths.
