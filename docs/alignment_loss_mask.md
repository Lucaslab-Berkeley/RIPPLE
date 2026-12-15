# Restricting the alignment loss to a mask

RIPPLE can restrict the patch optimizer's loss to part of the field of view. Pixels
outside a mask are ignored when the deformation field is fitted. The movie itself is
not changed: the whole beam, and whatever is outside the mask (for example a noise
fill), still goes into the sum.

For DeCo-LACE, give the **full beam mask**, the same one used to crop and fill the
movie and not shrunk, so the montage keeps the whole beam. RIPPLE shrinks a copy of
it for the motion fit only:

```yaml
alignment_config:
  use_mask_in_loss: true              # reuse the movie's mask (DeCo-LACE: the beam mask)
  # loss_mask_path: beam_mask.mrc     # ...or give the full beam mask separately
  loss_mask_erosion_percent: auto     # default: measure the edge per movie; or a fixed %, e.g. 10
  loss_mask_min_patch_weight: 0.5     # drop patches mostly outside the shrunk mask
output_config:
  loss_mask_output_path: loss_mask.mrc  # the shrunk mask at the sum's pixel size (2DTM search mask)
```

## Why the mask is shrunk

With DeCo-LACE, every frame contains the edge of the beam. Just inside the
illuminated area the beam is darker. Where the area outside the beam is filled with
noise matched to the centre's intensity, that dark ring becomes a sharp step.

The edge is fixed on the camera while the specimen moves. Any alignment patch that
contains it therefore prefers zero motion between frames. A few such patches are
enough to pull the fitted motion of the whole field down. On a DeCo-LACE lamella
dataset (300 kV, K3) it shortened the fitted per-frame path from about 52 Å to 33 Å.

Masking the region outside the beam is not enough, because the ring lies inside the
beam mask. On that dataset it carried 13× the interior's alignment-band variance within
25 Å of the mask edge and was back to normal by about 50 Å. RIPPLE's own Sobel beam
ellipse puts the ring across its edge, and up to about 150 Å inside it, because a
beam is not a perfect ellipse.

The mask is therefore shrunk for the motion fit. By default
(`loss_mask_erosion_percent: auto`) RIPPLE measures how far the edge reaches into
the mask in each movie and shrinks it by that plus a margin, direction by direction
(see [`"auto"`](#auto-measuring-the-edge-in-each-movie) below). A number instead
removes that percentage of the mask's radius, which reduces its diameter by the same
percentage. The radius is that of a disc with the same area as the mask, which is
robust to notches such as contamination at the beam edge. This is the familiar
"6–10 % reduced ellipse" rule, applied only where it matters: the motion
measurement. The sum, and the montage built from it, keep the whole beam.

## Choosing a fixed percentage

Measured on two movies of that dataset (beam ≈ 4.3 µm, Otsu-threshold beam masks):
60S matched-filter SNR relative to the same loss mask shrunk by 6 %.

| Shrink | ≈ distance | movie A | movie B |
|---|---|---|---|
| no loss mask | — | −3.1 % | −3.4 % |
| 0 % | 0 Å | −2.9 % | −2.6 % |
| 1.2 % | 25 Å | −2.2 % | −1.1 % |
| 2.4 % | 50 Å | −0.6 % | −0.1 % |
| **6 %** | **130 Å** | **0** | **0** |
| 10 % | 215 Å | +0.4 % | −0.9 % |

- **6–10 % works for beam masks.** Either clears the dark ring plus a margin much
  wider than the motion between frames; the mask is static, so that margin is
  needed.
  - 10 % also clears the ring for beam masks that follow the edge less closely,
    such as RIPPLE's Sobel ellipse, where the ring reaches about 7 % inside.
  - With masks that trace the edge closely (Otsu thresholds), 6 % was up to 0.9 %
    better on one movie.
  - Which of the two is better depends on the movie; `auto` (the default) avoids
    the choice.
- **0 % ignores only the area outside the mask.** The ring stays in the loss and
  almost all of the gain is lost. Use 0 only for a mask that already excludes the
  beam edge.
- **Much larger values lose patches.** They leave fewer patches near the edge of the
  beam and slowly cost signal.

On the six movies tested, the masked loss beat aligning the full crop by
+1.1 to +3.4 %. It beat a tight crop to the 6 % ellipse's bounding box by +0.3 to
+2.4 %, and it keeps the whole beam in the sum.

## `"auto"`: measuring the edge in each movie

`loss_mask_erosion_percent: auto`, the default, reads how far the edge reaches
inside the mask from the movie itself (`ripple.core.loss_mask.beam_edge_extent`):

- The plain frame sum (the edge is static, so it is sharp there) is band-passed like
  the alignment.
- In each of 36 directions, the signed intensity is averaged along the arc at each
  distance inside the mask edge. The specimen's texture averages out; the edge's dark
  ring and fringes, coherent along the edge, do not.
- The edge's extent is the furthest distance where that average stands out (> 4×)
  from the same averages 700–1300 Å inside.

Each direction is then shrunk by its own extent plus 50 Å, at most 20 % of the radius.
A mask that follows the beam loosely, or contamination at the edge, only costs the
patches in that direction. If the edge cannot be measured in any direction (a mask
too small for the 700–1300 Å reference band), RIPPLE shrinks the mask by 10 % and
logs a warning. On that dataset the edge reached 10–50 Å in most directions.

| Shrink, vs fixed 6 % | movie A | movie B |
|---|---|---|
| fixed 10 % | +0.4 % | −0.9 % |
| `auto` (default) | +0.3 % | +0.5 % |

`auto` matched the best fixed value on each movie without tuning. It takes a few
seconds (one frame sum and one FFT).

## Using the mask in 2DTM

`output_config.loss_mask_output_path` writes the shrunk mask as used, binned to the
sum's pixel size. Pass it to the search as the mask of positions where particles may
lie, so peaks on the beam edge and outside the beam are not picked:

- **Panther-EM:** the micrograph's `mask` entry in the search config.
- **Leopard-EM:** `search_mask_path`.

On that dataset, estimating the whitening from the whole micrograph was as good as
estimating it inside the beam (within about 1 %), so the mask is not needed for
whitening. Refilling the outside of the beam with noise matched to the full,
unshrunk beam mask cost about 1 %, because it keeps the edge inside the noise.

## Notes

- **Mask frame.** A `loss_mask_path` mask, like `movie_config.mask_path`, is in the
  movie file's own pixel order: cut from the movie's array as mrcfile or tifffile
  reads it, in any format. RIPPLE gives it the movie's read flip (TIFF movies are
  read with the Y axis flipped, as IMOD, MotionCor2 and RELION do; MRC and EER movies
  are not). A mask drawn on a RIPPLE, MotionCor2 or RELION sum of a TIFF movie is
  upside down relative to the TIFF file, so flip it back first. The mask is cropped
  together with the movie when crop bounds are used. The `loss_mask_output_path`
  mask is in the sum's frame, for the 2DTM search.
- **Patches.** Each patch's loss is a weighted NCC/CC/MSE over its in-mask pixels.
  Patches whose fraction inside the shrunk mask is below `loss_mask_min_patch_weight`
  are dropped; the others count in proportion to that fraction.
- **XC pre-pass.** The whole-image cross-correlation pre-pass still uses the whole
  frame. It only seeds the optimizer; masking it made no difference in our tests.
- **Dependency.** This needs a torch-motion-correction whose `estimate_local_motion`
  accepts `loss_mask`.
