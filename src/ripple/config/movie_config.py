"""Serialization and validation of movie parameters for 2DTM."""

from pathlib import Path

import torch
from pydantic import PositiveFloat, PositiveInt, field_validator
from teamtomo_basemodel import BaseModelTeamTomo

from ripple.config.crop_bounds_config import CropBoundsConfig
from ripple.core.crop_bounds import CropBounds
from ripple.core.prepare_movie import (
    DEFAULT_HOT_PIXEL_MODE,
    DEFAULT_HOT_PIXEL_THRESHOLD,
    DEFAULT_PREP_CHUNK_SIZE,
    HotPixelMode,
    prepare_movie,
)
from ripple.utils.data_io import (
    DEFAULT_EER_RENDER_CHUNK_SIZE,
    DEFAULT_FRAME_SUM_CHUNK_SIZE,
    count_eer_frames,
    eer_frames_per_frame,
    load_mask_for_movie,
    load_tensor_from_path,
    render_eer_to_tensor,
    sum_movie_frames,
)


class MovieConfig(BaseModelTeamTomo):
    """Serialization and validation of movie parameters for RIPPLE.

    Parameters
    ----------
    movie_path: str
        Path to the movie file (``.eer``, ``.mrc``, ``.mrcs``, ``.tif`` or ``.tiff``;
        case-insensitive).
    pixel_size: float
        Pixel size of the movie, as collected, in Angstroms per pixel.
    super_resolution_factor: int
        Integer factor relating the native `pixel_size` to the desired output pixel
        size of the final micrograph, i.e.
        `output_pixel_size = pixel_size * super_resolution_factor`.
        Default is 1 (no super-resolution).
    fluence: float
        Total fluence in electrons per Angstrom^2.
    fluence_per_frame: float
        Fluence per frame in electrons per Angstrom^2/frame.
    pre_exposure: float
        The total pre-exposure in (e-/A^2) before the first frame of the movie.
    voltage: float
        Accelerating voltage in kilovolts.
        Default is 300.0 kV.
    gain_path: Optional[str]
        Path to the gain map file. If None, the gain map will be initialized to zero.
    dark_path: Optional[str]
        Path to the dark map file. If None, the dark map will be initialized to zero.
    mask_path: Optional[str]
        Path to a (height, width) mask file applied uniformly to every frame during
        preparation. If None (default), no masking is applied. The mask is in the
        movie file's own pixel order (``mask[i, j]`` is the pixel the movie file
        stores at row ``i``, column ``j``, as mrcfile or tifffile read it), whatever
        the mask's file format: RIPPLE gives it the movie's read flip, so a mask cut
        from the movie's array lines up with it. See
        :func:`~ripple.utils.data_io.load_mask_for_movie`.
    mask_fill_noise: bool
        If True (and mask_path is set), pixels where the mask is 0 are replaced with
        per-frame Poisson noise instead of being zeroed out. Default is False.
    crop_bounds_config: CropBoundsConfig
        Auto-cropping config when a mask is provided.
    gain_flip: int
        Flip the gain (and dark) map, after any rotation.
        0: no flip
        1: flipY (upside down)
        2: flipX (left to right)
    gain_rot: int
        Rotate the gain (and dark) map counter-clockwise (with y up, as in IMOD).
        0: no rotation
        1: 90 degrees
        2: 180 degrees
        3: 270 degrees
        `gain_rot` and `gain_flip` mean the same as MotionCor2's ``-RotGain`` and
        ``-FlipGain`` and RELION's ``--gain_rot`` and ``--gain_flip``: TIFF movies
        and gains are read with the Y axis flipped as those programs do, and the
        gain is rotated before it is flipped.
    multiply_gain: bool
        Whether to multiply the movie by the gain map or divide the movie by the
        gain map. Default is True.
    eer_render_chunk_size: int | None
        Number of output frames decoded at a time when rendering an EER movie. Lower
        values use less RAM. None decodes all EER frames at once (fastest, but needs
        tens of GB for a 4K movie). Default is 9. Ignored for other movie formats.
    hot_pixel_mode: Literal["sum", "per_frame", "off"]
        How hot pixels are found and replaced during preparation. ``"sum"``
        (default) detects them once on the gain/dark-corrected sum of all frames and
        replaces the same pixels in every frame, which is safe at any fractionation.
        ``"per_frame"`` is the previous per-frame filter, which removes real counts
        when frames are sparse (e.g. about 2.7 % of all counts at 0.08 counts per
        pixel per frame). ``"off"`` disables the correction. See
        :func:`~ripple.core.prepare_movie.prepare_movie`.
    hot_pixel_threshold: float
        Number of noise standard deviations beyond which a pixel is hot. Default 10.
    """

    movie_path: str | None = None
    pixel_size: float
    super_resolution_factor: PositiveInt = 1
    fluence: float
    fluence_per_frame: float
    pre_exposure: float = 0.0
    voltage: float = 300.0
    gain_path: str | None = None
    gain_flip: int = 0
    gain_rot: int = 0
    multiply_gain: bool = True
    dark_path: str | None = None
    mask_path: str | None = None
    mask_fill_noise: bool = False
    crop_bounds_config: CropBoundsConfig = CropBoundsConfig()
    eer_render_chunk_size: PositiveInt | None = DEFAULT_EER_RENDER_CHUNK_SIZE
    hot_pixel_mode: HotPixelMode = DEFAULT_HOT_PIXEL_MODE
    hot_pixel_threshold: PositiveFloat = DEFAULT_HOT_PIXEL_THRESHOLD

    @field_validator("gain_flip")  # type: ignore[misc]
    @classmethod
    def validate_gain_flip(cls, v: int) -> int:
        """Validate that gain_flip is 0, 1, or 2."""
        if v not in (0, 1, 2):
            raise ValueError(f"gain_flip must be 0, 1, or 2, got {v}")
        return v

    @field_validator("gain_rot")  # type: ignore[misc]
    @classmethod
    def validate_gain_rot(cls, v: int) -> int:
        """Validate that gain_rot is 0, 1, 2, or 3."""
        if v not in (0, 1, 2, 3):
            raise ValueError(f"gain_rot must be 0, 1, 2, or 3, got {v}")
        return v

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def prepare(
        self,
        movie: torch.Tensor,
        gain_map: torch.Tensor | None = None,
        dark_map: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        storage_device: torch.device | str | None = None,
        chunk_size: int = DEFAULT_PREP_CHUNK_SIZE,
        crop_bounds: CropBounds | None = None,
    ) -> torch.Tensor:
        """Apply gain, dark, hot-pixel, mask, and mean-zero corrections to a movie.

        Hot pixels are handled as ``self.hot_pixel_mode`` and
        ``self.hot_pixel_threshold`` say.

        Parameters
        ----------
        movie : torch.Tensor
            Raw movie tensor (frames x height x width), of any real dtype.
        gain_map : torch.Tensor | None
            Gain map tensor. If None, gain correction is skipped.
        dark_map : torch.Tensor | None
            Dark map tensor. If None, dark correction is skipped.
        mask : torch.Tensor | None
            Mask with shape (height, width) applied uniformly to every frame. If None,
            no masking is applied. If ``self.mask_fill_noise`` is True, then masked out
            pixels (``mask == 0``) are replaced with per-frame Poisson. Otherwise, those
            pixel locations are zeroed.
        device : torch.device | str | None
            Device each chunk's gain/dark/hot-pixel/mask compute runs on. If None, uses
            `movie`'s current device.
        storage_device : torch.device | str | None
            Device the returned, fully-prepared movie is stored on. If None, defaults to
            `device`.
        chunk_size : int
            Number of frames to transfer/correct at a time.
        crop_bounds : CropBounds | None
            Inclusive ``(min_y, max_y, min_x, max_x)`` crop bounds applied to `movie`,
            `gain_map`, `dark_map`, and `mask` before any other preparation step. If
            None and `mask` is not None, bounds are computed from `mask` via
            :meth:`compute_crop_bounds`.

        Returns
        -------
        torch.Tensor
            Corrected movie tensor.
        """
        if crop_bounds is None and mask is not None:
            crop_bounds = self.compute_crop_bounds(mask)

        return prepare_movie(
            movie,
            gain_map,
            dark_map,
            self.gain_flip,
            self.gain_rot,
            self.multiply_gain,
            mask=mask,
            mask_fill_noise=self.mask_fill_noise,
            device=device,
            storage_device=storage_device,
            chunk_size=chunk_size,
            crop_bounds=crop_bounds,
            hot_pixel_mode=self.hot_pixel_mode,
            hot_pixel_threshold=self.hot_pixel_threshold,
        )

    def compute_crop_bounds(self, mask: torch.Tensor) -> CropBounds | None:
        """Determine crop bounds for `mask` under `self.crop_bounds_config`.

        Parameters
        ----------
        mask : torch.Tensor
            Boolean mask with shape (height, width).

        Returns
        -------
        CropBounds | None
            Crop bounds per :func:`~ripple.core.crop_bounds.determine_crop_bounds`,
            or None if ``crop_bounds_config.mode == "none"``.
        """
        if self.crop_bounds_config.mode == "none":
            return None
        mask_np = mask.detach().cpu().numpy().astype(bool)
        return self.crop_bounds_config.determine_bounds(mask_np)

    @property
    def output_pixel_size(self) -> float:
        """Pixel size of the final micrograph, after Fourier-crop downsampling."""
        return self.pixel_size * int(self.super_resolution_factor)

    @property
    def is_eer(self) -> bool:
        """Whether the movie is an EER file (any case)."""
        return self.movie_path is not None and self.movie_path.lower().endswith(".eer")

    def eer_grouping(self) -> tuple[int, int]:
        """The EER movie's frame count and how :attr:`movie` groups its frames.

        Reads only the file's page count.

        Returns
        -------
        tuple[int, int]
            ``(n_eer_frames, eer_frames_per_frame)``: EER frames in the file, and
            EER frames summed into each frame of :attr:`movie` (``n_eer_frames //
            eer_frames_per_frame`` frames; a final partial group is dropped).

        Raises
        ------
        ValueError
            If the movie is not an EER file, or `fluence` or `fluence_per_frame` is
            not positive.
        """
        if not self.is_eer:
            raise ValueError(f"Not an EER movie: {self.movie_path}")
        if self.fluence <= 0 or self.fluence_per_frame <= 0:
            raise ValueError(
                "Grouping EER frames needs a positive fluence and fluence_per_frame"
            )
        assert self.movie_path is not None
        n_eer_frames = count_eer_frames(self.movie_path)
        per_frame = eer_frames_per_frame(
            n_eer_frames, self.fluence_per_frame, self.fluence
        )
        return n_eer_frames, per_frame

    def with_eer_grouping(
        self, grouping: int, n_eer_frames: int | None = None
    ) -> "MovieConfig":
        """A copy whose :attr:`movie` sums `grouping` EER frames per frame.

        Its `fluence_per_frame` is the exposure of that many EER frames, ``fluence /
        n_eer_frames`` each (the nominal exposure spread evenly over the EER
        frames), so dose weighting uses the exposure of the frames as rendered.

        Parameters
        ----------
        grouping : int
            EER frames per rendered frame.
        n_eer_frames : int | None
            EER frames in the file, if known; else read from the file.

        Returns
        -------
        MovieConfig
            The copy (same movie, gain, dark, mask and preparation).
        """
        if grouping < 1:
            raise ValueError(f"grouping must be positive, got {grouping}")
        if n_eer_frames is None:
            n_eer_frames, _ = self.eer_grouping()
        fluence_per_frame = grouping * self.fluence / n_eer_frames
        copy: MovieConfig = self.model_copy(
            update={"fluence_per_frame": fluence_per_frame}
        )
        return copy

    @property
    def movie(self) -> torch.Tensor:
        """Get the raw movie tensor, in the file's dtype (e.g. uint16 for EER)."""
        if not self.movie_path:
            raise ValueError("Movie path is not set.")
        if self.is_eer:
            return render_eer_to_tensor(
                self.movie_path,
                self.fluence_per_frame,
                self.fluence,
                chunk_size=self.eer_render_chunk_size,
            )
        return load_tensor_from_path(self.movie_path, expected_ndim=3, dtype=None)

    def frame_sum(self, chunk_size: int = DEFAULT_FRAME_SUM_CHUNK_SIZE) -> torch.Tensor:
        """Sum the movie's frames from disk, a few frames at a time.

        The same as summing :attr:`movie` over frames (float32, same orientation),
        without loading the whole movie; see
        :func:`~ripple.utils.data_io.sum_movie_frames`. For EER, if `fluence` and
        `fluence_per_frame` are both set, the EER frames that rendering would drop
        are left out, as in :attr:`movie`; if either is 0, all are summed.

        Parameters
        ----------
        chunk_size : int
            Number of frames read at a time (MRC and TIFF). Default 8.

        Returns
        -------
        torch.Tensor
            float32 ``(height, width)`` sum, on the CPU.
        """
        if not self.movie_path:
            raise ValueError("Movie path is not set.")
        return sum_movie_frames(
            self.movie_path,
            chunk_size=chunk_size,
            fluence_per_frame=self.fluence_per_frame,
            total_fluence=self.fluence,
        )

    @staticmethod
    def _load_2d(path: str | None) -> torch.Tensor | None:
        """Load a (height, width) tensor from `path`, or None if `path` is unset."""
        if path is None:
            return None
        return load_tensor_from_path(path, expected_ndim=2)

    @property
    def gain(self) -> torch.Tensor | None:
        """Get the gain tensor, in the same orientation as the movie.

        TIFF files, ``.gain`` included, are read with the Y axis flipped (see
        :func:`~ripple.utils.data_io.load_array_from_path`), but EER frames are
        not. As in RELION, an EPU ``.gain`` for an EER movie is flipped back, so it
        matches the frames without any ``gain_flip``.
        """
        gain = self._load_2d(self.gain_path)
        if (
            gain is not None
            and self.gain_path is not None
            and Path(self.gain_path).suffix.lower() == ".gain"
            and self.movie_path is not None
            and Path(self.movie_path).suffix.lower() == ".eer"
        ):
            gain = gain.flip(0)
        return gain

    @property
    def mask(self) -> torch.Tensor | None:
        """Get the mask tensor, in the same orientation as the movie.

        The mask file is read in its own stored row order and then given the movie's
        read flip (TIFF movies are read with the Y axis flipped, MRC and EER movies
        are not), not that of the mask's own format; see
        :func:`~ripple.utils.data_io.load_mask_for_movie`.
        """
        if self.mask_path is None:
            return None
        return load_mask_for_movie(self.mask_path, self.movie_path)

    @property
    def dark(self) -> torch.Tensor | None:
        """Get the dark tensor."""
        return self._load_2d(self.dark_path)
