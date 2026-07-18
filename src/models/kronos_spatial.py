"""Hierarchical spatial tokenizers for bird migration trajectories.

The tokenizer follows the two-stage construction described by Kronos:

1. Continuous trajectory observations are mapped to a spherical feature space.
2. A Transformer autoencoder projects every observation to a binary spherical
   code.
3. The code is split into a coarse subtoken and a fine residual subtoken.
4. A shared decoder is trained with coarse-only and full reconstruction losses.

The learned BSQ implementation is retained for checkpoint compatibility.  The
recommended geography-only mode uses a fitted equal-area hierarchical grid:
S1 identifies a coarse cell and S2 identifies a residual subcell within S1.
With two 8-bit vocabularies this represents 65,536 stable spatial cells without
making a location token depend on trajectory history or neural codebook usage.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

EARTH_RADIUS_KM = 6371.0088

SPATIAL_FEATURE_NAMES = (
    "sphere_x",
    "sphere_y",
    "sphere_z",
    "east_km",
    "north_km",
    "log_distance_km",
    "bearing_sin",
    "bearing_cos",
    "log_delta_hours",
    "log_speed_kmh",
    "stopover",
)


def latlon_to_unit_sphere(latitude: Tensor, longitude: Tensor) -> Tensor:
    """Convert latitude/longitude in degrees to unit-sphere coordinates."""
    lat = torch.deg2rad(latitude)
    lon = torch.deg2rad(longitude)
    cos_lat = torch.cos(lat)
    return torch.stack(
        (cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), torch.sin(lat)),
        dim=-1,
    )


def _shift_previous(values: Tensor) -> Tensor:
    """Shift a ``[..., time]`` tensor while repeating the first item."""
    if values.shape[-1] == 0:
        return values
    return torch.cat((values[..., :1], values[..., :-1]), dim=-1)


def build_spatial_features(
    latitude: Tensor,
    longitude: Tensor,
    delta_hours: Tensor | None = None,
    *,
    stopover_speed_kmh: float = 1.0,
) -> Tensor:
    """Build continuous geography and relative-transition features.

    Args:
        latitude: Latitude in degrees with shape ``[..., time]``.
        longitude: Longitude in degrees with the same shape.
        delta_hours: Time since the previous observation. The first item may be
            zero. If omitted, a one-hour interval is assumed after the first
            item.
        stopover_speed_kmh: Maximum speed classified as a stopover.

    Returns:
        Tensor with shape ``[..., time, 11]``. The first three dimensions are
        the unit-sphere position; the remaining dimensions describe the
        relative transition from the previous observation.
    """
    if latitude.shape != longitude.shape:
        raise ValueError("latitude and longitude must have the same shape")
    if latitude.ndim == 0:
        raise ValueError("latitude and longitude need a time dimension")

    latitude = latitude.to(dtype=torch.float32)
    longitude = longitude.to(dtype=torch.float32)
    if delta_hours is None:
        delta_hours = torch.ones_like(latitude)
        if delta_hours.shape[-1] > 0:
            delta_hours[..., 0] = 0.0
    else:
        if delta_hours.shape != latitude.shape:
            raise ValueError("delta_hours must match latitude and longitude")
        delta_hours = delta_hours.to(dtype=torch.float32)

    sphere = latlon_to_unit_sphere(latitude, longitude)

    lat = torch.deg2rad(latitude)
    lon = torch.deg2rad(longitude)
    prev_lat = _shift_previous(lat)
    prev_lon = _shift_previous(lon)
    d_lat = lat - prev_lat
    d_lon = lon - prev_lon

    haversine = (
        torch.sin(d_lat / 2.0).square()
        + torch.cos(prev_lat) * torch.cos(lat) * torch.sin(d_lon / 2.0).square()
    ).clamp(0.0, 1.0)
    distance_km = 2.0 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(haversine))

    bearing_y = torch.sin(d_lon) * torch.cos(lat)
    bearing_x = torch.cos(prev_lat) * torch.sin(lat) - torch.sin(prev_lat) * torch.cos(
        lat
    ) * torch.cos(d_lon)
    bearing = torch.atan2(bearing_y, bearing_x)
    if bearing.shape[-1] > 0:
        bearing[..., 0] = 0.0

    east_km = distance_km * torch.sin(bearing)
    north_km = distance_km * torch.cos(bearing)
    nonnegative_dt = delta_hours.clamp_min(0.0)
    safe_dt = nonnegative_dt.clamp_min(1e-3)
    speed_kmh = distance_km / safe_dt
    stopover = ((speed_kmh <= stopover_speed_kmh) & (nonnegative_dt > 0.0)).to(
        latitude.dtype
    )

    return torch.stack(
        (
            sphere[..., 0],
            sphere[..., 1],
            sphere[..., 2],
            east_km,
            north_km,
            torch.log1p(distance_km),
            torch.sin(bearing),
            torch.cos(bearing),
            torch.log1p(nonnegative_dt),
            torch.log1p(speed_kmh),
            stopover,
        ),
        dim=-1,
    )


def binary_to_subtoken_ids(codes: Tensor) -> tuple[Tensor, Tensor]:
    """Pack a binary ``{-1, 1}`` code into coarse and fine integer IDs."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError("binary code width must be even")
    half = codes.shape[-1] // 2
    bits = (codes > 0).to(torch.long)
    weights = 2 ** torch.arange(half, device=codes.device, dtype=torch.long)
    coarse_ids = (bits[..., :half] * weights).sum(dim=-1)
    fine_ids = (bits[..., half:] * weights).sum(dim=-1)
    return coarse_ids, fine_ids


def subtoken_ids_to_binary(
    coarse_ids: Tensor,
    fine_ids: Tensor,
    *,
    latent_bits: int = 16,
) -> Tensor:
    """Unpack coarse/fine IDs to a ``{-1, 1}`` binary code."""
    if latent_bits <= 0 or latent_bits % 2 != 0:
        raise ValueError("latent_bits must be a positive even number")
    if coarse_ids.shape != fine_ids.shape:
        raise ValueError("coarse_ids and fine_ids must have the same shape")
    half = latent_bits // 2
    vocabulary_size = 2**half
    if torch.any(coarse_ids < 0) or torch.any(coarse_ids >= vocabulary_size):
        raise ValueError("coarse subtoken ID is outside its vocabulary")
    if torch.any(fine_ids < 0) or torch.any(fine_ids >= vocabulary_size):
        raise ValueError("fine subtoken ID is outside its vocabulary")

    shifts = torch.arange(half, device=coarse_ids.device, dtype=torch.long)
    coarse_bits = ((coarse_ids.long().unsqueeze(-1) >> shifts) & 1).float()
    fine_bits = ((fine_ids.long().unsqueeze(-1) >> shifts) & 1).float()
    return torch.cat((coarse_bits, fine_bits), dim=-1).mul_(2.0).sub_(1.0)


@dataclass
class KronosSpatialTokenizerConfig:
    """Architecture and loss configuration for the spatial tokenizer."""

    input_dim: int = len(SPATIAL_FEATURE_NAMES)
    model_dim: int = 128
    latent_bits: int = 16
    num_layers: int = 2
    num_heads: int = 4
    feedforward_dim: int = 256
    dropout: float = 0.1
    max_sequence_length: int = 512
    fourier_bands: int = 4
    coarse_loss_weight: float = 1.0
    fine_loss_weight: float = 1.0
    commitment_loss_weight: float = 0.25
    geographic_loss_weight: float = 0.0
    causal_attention: bool = False
    token_local_geography: bool = False
    coarse_geographic_fraction: float = 0.5
    fine_residual_scale: float = 0.75
    bit_balance_loss_weight: float = 0.0
    code_decorrelation_loss_weight: float = 0.0
    spatial_code_loss_weight: float = 0.0
    coarse_distance_scale_km: float = 500.0
    fine_distance_scale_km: float = 100.0
    fine_improvement_loss_weight: float = 0.0
    fine_improvement_margin: float = 0.0
    hierarchical_grid_geography: bool = False
    grid_latitude_min: float = -90.0
    grid_latitude_max: float = 90.0
    grid_longitude_min: float = -180.0
    grid_longitude_max: float = 180.0
    grid_coarse_bins_per_axis: int = 16
    grid_fine_bins_per_axis: int = 16

    def __post_init__(self) -> None:
        if self.latent_bits <= 0 or self.latent_bits % 2 != 0:
            raise ValueError("latent_bits must be a positive even number")
        if self.model_dim % self.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if self.input_dim < 3:
            raise ValueError("input_dim must include sphere_x, sphere_y, sphere_z")
        if self.geographic_loss_weight < 0.0:
            raise ValueError("geographic_loss_weight cannot be negative")
        if not 0.0 <= self.coarse_geographic_fraction <= 1.0:
            raise ValueError("coarse_geographic_fraction must be between 0 and 1")
        if self.fine_residual_scale <= 0.0:
            raise ValueError("fine_residual_scale must be positive")
        nonnegative = {
            "bit_balance_loss_weight": self.bit_balance_loss_weight,
            "code_decorrelation_loss_weight": (self.code_decorrelation_loss_weight),
            "spatial_code_loss_weight": self.spatial_code_loss_weight,
            "fine_improvement_loss_weight": self.fine_improvement_loss_weight,
            "fine_improvement_margin": self.fine_improvement_margin,
        }
        for name, value in nonnegative.items():
            if value < 0.0:
                raise ValueError(f"{name} cannot be negative")
        if self.coarse_distance_scale_km <= 0.0:
            raise ValueError("coarse_distance_scale_km must be positive")
        if self.fine_distance_scale_km <= 0.0:
            raise ValueError("fine_distance_scale_km must be positive")
        if self.hierarchical_grid_geography:
            if not self.token_local_geography:
                raise ValueError(
                    "hierarchical_grid_geography requires token_local_geography"
                )
            if not -90.0 <= self.grid_latitude_min < self.grid_latitude_max <= 90.0:
                raise ValueError("grid latitude bounds must lie within [-90, 90]")
            if not (
                -180.0 <= self.grid_longitude_min < self.grid_longitude_max <= 180.0
            ):
                raise ValueError("grid longitude bounds must lie within [-180, 180]")
            if self.grid_coarse_bins_per_axis <= 0:
                raise ValueError("grid_coarse_bins_per_axis must be positive")
            if self.grid_fine_bins_per_axis <= 0:
                raise ValueError("grid_fine_bins_per_axis must be positive")
            expected = self.subtoken_vocabulary_size
            if self.grid_coarse_bins_per_axis**2 != expected:
                raise ValueError(
                    "grid coarse bins squared must equal subtoken vocabulary size"
                )
            if self.grid_fine_bins_per_axis**2 != expected:
                raise ValueError(
                    "grid fine bins squared must equal subtoken vocabulary size"
                )

    @property
    def subtoken_bits(self) -> int:
        return self.latent_bits // 2

    @property
    def subtoken_vocabulary_size(self) -> int:
        return 2**self.subtoken_bits


class FeatureStandardizer(nn.Module):
    """Persisted feature normalization used by both training and inference."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, features: Tensor, padding_mask: Tensor | None = None) -> None:
        if features.shape[-1] != self.mean.numel():
            raise ValueError("feature dimension does not match standardizer")
        flattened = features.reshape(-1, features.shape[-1]).float()
        if padding_mask is not None:
            valid = ~padding_mask.reshape(-1).bool()
            flattened = flattened[valid]
        if flattened.shape[0] == 0:
            raise ValueError("cannot fit standardizer without valid observations")
        self.mean.copy_(flattened.mean(dim=0))
        self.scale.copy_(flattened.std(dim=0, unbiased=False).clamp_min(1e-5))
        self.fitted.fill_(True)

    def forward(self, features: Tensor) -> Tensor:
        return (features - self.mean) / self.scale

    def inverse(self, features: Tensor) -> Tensor:
        return features * self.scale + self.mean


class SphericalFourierFeatures(nn.Module):
    """Fixed multi-scale Fourier features over unit-sphere coordinates."""

    def __init__(self, bands: int) -> None:
        super().__init__()
        frequencies = math.pi * 2 ** torch.arange(bands, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies)

    @property
    def output_dim(self) -> int:
        return 3 * 2 * self.frequencies.numel()

    def forward(self, sphere: Tensor) -> Tensor:
        angles = sphere.unsqueeze(-1) * self.frequencies
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(-2)


@dataclass
class BinarySphericalQuantizerOutput:
    continuous: Tensor
    codes: Tensor
    straight_through: Tensor
    coarse_ids: Tensor
    fine_ids: Tensor
    commitment_loss: Tensor


class BinarySphericalQuantizer(nn.Module):
    """Lookup-free Binary Spherical Quantization with a straight-through path."""

    def __init__(self, input_dim: int, latent_bits: int) -> None:
        super().__init__()
        self.latent_bits = latent_bits
        self.projection = nn.Linear(input_dim, latent_bits)

    def forward(
        self,
        hidden: Tensor,
        padding_mask: Tensor | None = None,
    ) -> BinarySphericalQuantizerOutput:
        latent = self.projection(hidden)
        continuous = F.normalize(
            latent,
            p=2,
            dim=-1,
            eps=1e-4,
        ) * math.sqrt(self.latent_bits)
        codes = torch.where(continuous >= 0.0, 1.0, -1.0)
        straight_through = continuous + (codes - continuous).detach()
        error = (continuous - codes.detach()).square().mean(dim=-1)
        if padding_mask is None:
            commitment_loss = error.mean()
        else:
            valid = (~padding_mask).to(error.dtype)
            commitment_loss = (error * valid).sum() / valid.sum().clamp_min(1.0)
        coarse_ids, fine_ids = binary_to_subtoken_ids(codes)
        return BinarySphericalQuantizerOutput(
            continuous=continuous,
            codes=codes,
            straight_through=straight_through,
            coarse_ids=coarse_ids,
            fine_ids=fine_ids,
            commitment_loss=commitment_loss,
        )


@dataclass
class KronosSpatialTokenizerOutput:
    loss: Tensor
    coarse_loss: Tensor
    fine_loss: Tensor
    commitment_loss: Tensor
    geographic_loss: Tensor
    bit_balance_loss: Tensor
    code_decorrelation_loss: Tensor
    spatial_code_loss: Tensor
    fine_improvement_loss: Tensor
    coarse_ids: Tensor
    fine_ids: Tensor
    binary_codes: Tensor
    coarse_reconstruction: Tensor
    fine_reconstruction: Tensor


def _masked_mse(
    prediction: Tensor,
    target: Tensor,
    padding_mask: Tensor | None,
) -> Tensor:
    error = (prediction - target).square().mean(dim=-1)
    if padding_mask is None:
        return error.mean()
    valid = (~padding_mask).to(error.dtype)
    return (error * valid).sum() / valid.sum().clamp_min(1.0)


def _masked_spherical_loss(
    prediction: Tensor,
    target: Tensor,
    padding_mask: Tensor | None,
) -> Tensor:
    """Cosine loss on decoded unit-sphere coordinates."""
    predicted_sphere = F.normalize(prediction[..., :3], p=2, dim=-1, eps=1e-4)
    target_sphere = F.normalize(target[..., :3], p=2, dim=-1, eps=1e-4)
    error = 0.5 * (predicted_sphere - target_sphere).square().sum(dim=-1)
    if padding_mask is None:
        return error.mean()
    valid = (~padding_mask).to(error.dtype)
    return (error * valid).sum() / valid.sum().clamp_min(1.0)


def _spherical_error(prediction: Tensor, target: Tensor) -> Tensor:
    predicted_sphere = F.normalize(prediction[..., :3], p=2, dim=-1, eps=1e-4)
    target_sphere = F.normalize(target[..., :3], p=2, dim=-1, eps=1e-4)
    return 0.5 * (predicted_sphere - target_sphere).square().sum(dim=-1)


def _masked_mean(values: Tensor, padding_mask: Tensor | None) -> Tensor:
    if padding_mask is None:
        return values.mean()
    valid = (~padding_mask).to(values.dtype)
    return (values * valid).sum() / valid.sum().clamp_min(1.0)


def _valid_rows(values: Tensor, padding_mask: Tensor | None) -> Tensor:
    flattened = values.reshape(-1, values.shape[-1])
    if padding_mask is None:
        return flattened
    return flattened[~padding_mask.reshape(-1)]


def _code_regularizers(
    codes: Tensor,
    padding_mask: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Penalize unused and correlated BSQ bits with straight-through gradients."""
    valid = _valid_rows(codes, padding_mask)
    if valid.shape[0] < 2:
        zero = codes.sum() * 0.0
        return zero, zero
    means = valid.mean(dim=0)
    balance = means.square().mean()
    centered = valid - means
    scale = (centered.square().mean(dim=0) + 1e-4).sqrt()
    normalized = centered / scale
    correlation = normalized.transpose(0, 1) @ normalized / valid.shape[0]
    identity = torch.eye(
        correlation.shape[0],
        dtype=correlation.dtype,
        device=correlation.device,
    )
    decorrelation = (correlation - identity).square().mean()
    return balance, decorrelation


def _spatial_code_structure_loss(
    codes: Tensor,
    target: Tensor,
    padding_mask: Tensor | None,
    *,
    coarse_bits: int,
    coarse_distance_scale_km: float,
    fine_distance_scale_km: float,
    max_points: int = 512,
) -> Tensor:
    """Make Hamming distance reflect coarse and fine geographic distance."""
    valid_codes = _valid_rows(codes, padding_mask)
    valid_sphere = F.normalize(
        _valid_rows(target[..., :3], padding_mask),
        p=2,
        dim=-1,
        eps=1e-4,
    )
    if valid_codes.shape[0] < 2:
        return codes.sum() * 0.0
    if valid_codes.shape[0] > max_points:
        indices = torch.linspace(
            0,
            valid_codes.shape[0] - 1,
            max_points,
            device=valid_codes.device,
        ).long()
        valid_codes = valid_codes[indices]
        valid_sphere = valid_sphere[indices]

    cosine = (
        (valid_sphere.float() @ valid_sphere.float().transpose(0, 1))
        .clamp(-1.0, 1.0)
        .detach()
    )
    distance_km = torch.acos(cosine) * EARTH_RADIUS_KM
    coarse_target = (0.5 * distance_km / coarse_distance_scale_km).clamp(0.0, 0.5)
    fine_target = (0.5 * distance_km / fine_distance_scale_km).clamp(0.0, 0.5)

    coarse = valid_codes[:, :coarse_bits]
    coarse_similarity = coarse @ coarse.transpose(0, 1) / coarse_bits
    fine_similarity = valid_codes @ valid_codes.transpose(0, 1) / valid_codes.shape[-1]
    coarse_hamming = 0.5 * (1.0 - coarse_similarity)
    fine_hamming = 0.5 * (1.0 - fine_similarity)
    off_diagonal = ~torch.eye(
        valid_codes.shape[0],
        dtype=torch.bool,
        device=valid_codes.device,
    )
    coarse_loss = (coarse_hamming - coarse_target).square()[off_diagonal].mean()
    fine_loss = (fine_hamming - fine_target).square()[off_diagonal].mean()
    return 0.5 * (coarse_loss + fine_loss)


class KronosSpatialTokenizer(nn.Module):
    """Compatible learned BSQ and deterministic hierarchical-grid tokenizer."""

    config_name = "spatial_tokenizer_config.json"
    weights_name = "spatial_tokenizer.pt"

    def __init__(self, config: KronosSpatialTokenizerConfig | None = None) -> None:
        super().__init__()
        self.config = config or KronosSpatialTokenizerConfig()
        self.standardizer = FeatureStandardizer(self.config.input_dim)
        self.fourier = SphericalFourierFeatures(self.config.fourier_bands)

        if self.config.hierarchical_grid_geography:
            self.input_projection = None
            self.quantizer = None
            self.local_encoder = None
            self.coarse_position_decoder = None
            self.fine_residual_decoder = None
            self.encoder_position = None
            self.decoder_position = None
            self.encoder = None
            self.code_projection = None
            self.decoder = None
            self.output_projection = None
            return

        encoder_input_dim = (
            3 if self.config.token_local_geography else self.config.input_dim
        ) + self.fourier.output_dim
        self.input_projection = nn.Linear(encoder_input_dim, self.config.model_dim)
        self.quantizer = BinarySphericalQuantizer(
            self.config.model_dim,
            self.config.latent_bits,
        )
        if self.config.token_local_geography:
            local_layers: list[nn.Module] = []
            for _ in range(self.config.num_layers):
                local_layers.extend(
                    (
                        nn.Linear(self.config.model_dim, self.config.model_dim),
                        nn.GELU(),
                        nn.LayerNorm(self.config.model_dim),
                        nn.Dropout(self.config.dropout),
                    )
                )
            self.local_encoder = nn.Sequential(*local_layers)
            half = self.config.subtoken_bits
            self.coarse_position_decoder = self._position_decoder(half)
            self.fine_residual_decoder = self._position_decoder(self.config.latent_bits)
            self.encoder_position = None
            self.decoder_position = None
            self.encoder = None
            self.code_projection = None
            self.decoder = None
            self.output_projection = None
        else:
            self.local_encoder = None
            self.coarse_position_decoder = None
            self.fine_residual_decoder = None
            self.encoder_position = nn.Embedding(
                self.config.max_sequence_length,
                self.config.model_dim,
            )
            self.decoder_position = nn.Embedding(
                self.config.max_sequence_length,
                self.config.model_dim,
            )
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.config.model_dim,
                nhead=self.config.num_heads,
                dim_feedforward=self.config.feedforward_dim,
                dropout=self.config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            decoder_layer = nn.TransformerEncoderLayer(
                d_model=self.config.model_dim,
                nhead=self.config.num_heads,
                dim_feedforward=self.config.feedforward_dim,
                dropout=self.config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=self.config.num_layers,
                enable_nested_tensor=False,
            )
            self.code_projection = nn.Linear(
                self.config.latent_bits,
                self.config.model_dim,
            )
            self.decoder = nn.TransformerEncoder(
                decoder_layer,
                num_layers=self.config.num_layers,
                enable_nested_tensor=False,
            )
            self.output_projection = nn.Linear(
                self.config.model_dim,
                self.config.input_dim,
            )

    def _encode_hierarchical_grid(
        self,
        features: Tensor,
        padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Map coordinates to grid IDs without silently clipping valid rows."""
        if features.ndim != 3:
            raise ValueError("features must have shape [batch, time, feature]")
        if features.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"expected {self.config.input_dim} features, got {features.shape[-1]}"
            )
        if padding_mask is not None and padding_mask.shape != features.shape[:2]:
            raise ValueError("padding_mask must have shape [batch, time]")

        raw_sphere = features.float()[..., :3]
        valid = (
            torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
            if padding_mask is None
            else ~padding_mask.bool()
        )
        invalid_coordinate = (~torch.isfinite(raw_sphere).all(dim=-1)) | (
            raw_sphere.norm(dim=-1) <= 1e-6
        )
        if torch.any(invalid_coordinate & valid):
            count = int((invalid_coordinate & valid).sum().item())
            raise ValueError(
                f"hierarchical geographic tokenizer received {count} invalid "
                "unit-sphere coordinates"
            )

        sphere = F.normalize(raw_sphere, p=2, dim=-1, eps=1e-6)
        latitude_coordinate = sphere[..., 2].clamp(-1.0, 1.0)
        latitude = torch.rad2deg(torch.asin(latitude_coordinate))
        longitude = torch.rad2deg(torch.atan2(sphere[..., 1], sphere[..., 0]))

        outside = (
            (latitude < self.config.grid_latitude_min)
            | (latitude > self.config.grid_latitude_max)
            | (longitude < self.config.grid_longitude_min)
            | (longitude > self.config.grid_longitude_max)
        ) & valid
        if torch.any(outside):
            count = int(outside.sum().item())
            outside_latitude = latitude[outside]
            outside_longitude = longitude[outside]
            raise ValueError(
                "hierarchical geographic tokenizer refuses to clip "
                f"{count} out-of-domain coordinates; observed latitude "
                f"[{float(outside_latitude.min()):.6f}, "
                f"{float(outside_latitude.max()):.6f}], longitude "
                f"[{float(outside_longitude.min()):.6f}, "
                f"{float(outside_longitude.max()):.6f}], configured latitude "
                f"[{self.config.grid_latitude_min:.6f}, "
                f"{self.config.grid_latitude_max:.6f}], longitude "
                f"[{self.config.grid_longitude_min:.6f}, "
                f"{self.config.grid_longitude_max:.6f}]"
            )

        return self._grid_ids_from_coordinates(latitude_coordinate, longitude)

    def _grid_ids_from_coordinates(
        self,
        latitude_coordinate: Tensor,
        longitude: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Map sin(latitude)/longitude coordinates already validated in-domain."""
        latitude_min = math.sin(math.radians(self.config.grid_latitude_min))
        latitude_max = math.sin(math.radians(self.config.grid_latitude_max))
        latitude_fraction = (
            (latitude_coordinate - latitude_min) / (latitude_max - latitude_min)
        ).clamp(0.0, 1.0 - 1e-7)
        longitude_fraction = (
            (longitude - self.config.grid_longitude_min)
            / (self.config.grid_longitude_max - self.config.grid_longitude_min)
        ).clamp(0.0, 1.0 - 1e-7)
        coarse_bins = self.config.grid_coarse_bins_per_axis
        fine_bins = self.config.grid_fine_bins_per_axis
        total_bins = coarse_bins * fine_bins
        latitude_bin = torch.floor(latitude_fraction * total_bins).long()
        longitude_bin = torch.floor(longitude_fraction * total_bins).long()
        coarse_latitude = torch.div(latitude_bin, fine_bins, rounding_mode="floor")
        coarse_longitude = torch.div(longitude_bin, fine_bins, rounding_mode="floor")
        fine_latitude = latitude_bin.remainder(fine_bins)
        fine_longitude = longitude_bin.remainder(fine_bins)
        coarse_ids = coarse_latitude * coarse_bins + coarse_longitude
        fine_ids = fine_latitude * fine_bins + fine_longitude
        return coarse_ids, fine_ids

    def _require_hierarchical_grid(self) -> None:
        if not self.config.hierarchical_grid_geography:
            raise RuntimeError(
                "geographic grid operations require hierarchical_grid_geography"
            )

    @torch.no_grad()
    def encode_latlon(
        self,
        latitude: Tensor,
        longitude: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Encode latitude/longitude as a pure geographic S1/S2 function.

        Inputs may be scalars, vectors, or ``[batch, time]`` matrices. The output
        shape exactly matches the input shape. Coordinates outside the configured
        domain are rejected instead of being silently assigned to an edge cell.
        """
        self._require_hierarchical_grid()
        if latitude.shape != longitude.shape:
            raise ValueError("latitude and longitude must have the same shape")
        if latitude.ndim > 2:
            raise ValueError("latitude and longitude must have at most two dimensions")
        if latitude.device != longitude.device:
            raise ValueError("latitude and longitude must be on the same device")
        if not torch.isfinite(latitude).all() or not torch.isfinite(longitude).all():
            raise ValueError("latitude and longitude must be finite")
        if torch.any((latitude < -90.0) | (latitude > 90.0)):
            raise ValueError("latitude must be in [-90, 90]")
        if torch.any((longitude < -180.0) | (longitude > 180.0)):
            raise ValueError("longitude must be in [-180, 180]")
        outside = (
            (latitude < self.config.grid_latitude_min)
            | (latitude > self.config.grid_latitude_max)
            | (longitude < self.config.grid_longitude_min)
            | (longitude > self.config.grid_longitude_max)
        )
        if torch.any(outside):
            count = int(outside.sum().item())
            raise ValueError(
                "hierarchical geographic tokenizer refuses to clip "
                f"{count} out-of-domain latitude/longitude coordinates"
            )
        latitude = latitude.to(dtype=torch.float64)
        longitude = longitude.to(dtype=torch.float64)
        latitude_coordinate = torch.sin(torch.deg2rad(latitude))
        return self._grid_ids_from_coordinates(latitude_coordinate, longitude)

    @torch.no_grad()
    def decode_latlon(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Decode S1/S2 IDs to the center of their represented geographic cell."""
        self._require_hierarchical_grid()
        sphere = self._decode_hierarchical_grid(coarse_ids, fine_ids)
        latitude = torch.rad2deg(torch.asin(sphere[..., 2].clamp(-1.0, 1.0)))
        longitude = torch.rad2deg(torch.atan2(sphere[..., 1], sphere[..., 0]))
        return latitude, longitude

    @torch.no_grad()
    def geographic_cell_bounds(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return fine-cell bounds for each S1/S2 pair.

        Cells are lower-inclusive and upper-exclusive, except that the global
        maximum domain boundary is accepted into the final bin.
        """
        self._require_hierarchical_grid()
        if coarse_ids.shape != fine_ids.shape:
            raise ValueError("coarse_ids and fine_ids must have the same shape")
        vocabulary_size = self.config.subtoken_vocabulary_size
        if torch.any(coarse_ids < 0) or torch.any(coarse_ids >= vocabulary_size):
            raise ValueError("coarse subtoken ID is outside its vocabulary")
        if torch.any(fine_ids < 0) or torch.any(fine_ids >= vocabulary_size):
            raise ValueError("fine subtoken ID is outside its vocabulary")

        coarse_bins = self.config.grid_coarse_bins_per_axis
        fine_bins = self.config.grid_fine_bins_per_axis
        total_bins = coarse_bins * fine_bins
        coarse_latitude = torch.div(
            coarse_ids.long(), coarse_bins, rounding_mode="floor"
        )
        coarse_longitude = coarse_ids.long().remainder(coarse_bins)
        fine_latitude = torch.div(
            fine_ids.long(), fine_bins, rounding_mode="floor"
        )
        fine_longitude = fine_ids.long().remainder(fine_bins)
        latitude_bin = coarse_latitude * fine_bins + fine_latitude
        longitude_bin = coarse_longitude * fine_bins + fine_longitude

        dtype = torch.float64
        latitude_bin = latitude_bin.to(dtype)
        longitude_bin = longitude_bin.to(dtype)
        latitude_coordinate_min = math.sin(
            math.radians(self.config.grid_latitude_min)
        )
        latitude_coordinate_max = math.sin(
            math.radians(self.config.grid_latitude_max)
        )
        latitude_step = (
            latitude_coordinate_max - latitude_coordinate_min
        ) / total_bins
        latitude_lower = torch.rad2deg(
            torch.asin(
                (latitude_coordinate_min + latitude_bin * latitude_step).clamp(
                    -1.0, 1.0
                )
            )
        )
        latitude_upper = torch.rad2deg(
            torch.asin(
                (
                    latitude_coordinate_min
                    + (latitude_bin + 1.0) * latitude_step
                ).clamp(-1.0, 1.0)
            )
        )
        longitude_step = (
            self.config.grid_longitude_max - self.config.grid_longitude_min
        ) / total_bins
        longitude_lower = (
            self.config.grid_longitude_min + longitude_bin * longitude_step
        )
        longitude_upper = longitude_lower + longitude_step
        return latitude_lower, latitude_upper, longitude_lower, longitude_upper

    @torch.no_grad()
    def geographic_cell_diameter_km(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
    ) -> Tensor:
        """Return the maximum corner-to-corner diameter of each fine cell."""
        lat_lo, lat_hi, lon_lo, lon_hi = self.geographic_cell_bounds(
            coarse_ids, fine_ids
        )
        corner_latitude = torch.stack((lat_lo, lat_lo, lat_hi, lat_hi), dim=-1)
        corner_longitude = torch.stack((lon_lo, lon_hi, lon_lo, lon_hi), dim=-1)
        corners = latlon_to_unit_sphere(corner_latitude, corner_longitude).double()
        cosine = torch.einsum("...id,...jd->...ij", corners, corners).clamp(
            -1.0, 1.0
        )
        return torch.acos(cosine).amax(dim=(-2, -1)) * EARTH_RADIUS_KM

    @torch.no_grad()
    def geographic_cell_center_error_bound_km(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
    ) -> Tensor:
        """Return maximum center-to-corner quantization error for each cell."""
        lat_lo, lat_hi, lon_lo, lon_hi = self.geographic_cell_bounds(
            coarse_ids, fine_ids
        )
        center_latitude, center_longitude = self.decode_latlon(coarse_ids, fine_ids)
        center = latlon_to_unit_sphere(
            center_latitude.double(), center_longitude.double()
        )
        corner_latitude = torch.stack((lat_lo, lat_lo, lat_hi, lat_hi), dim=-1)
        corner_longitude = torch.stack((lon_lo, lon_hi, lon_lo, lon_hi), dim=-1)
        corners = latlon_to_unit_sphere(corner_latitude, corner_longitude).double()
        cosine = torch.einsum("...d,...id->...i", center, corners).clamp(-1.0, 1.0)
        return torch.acos(cosine).amax(dim=-1) * EARTH_RADIUS_KM

    def _decode_hierarchical_grid(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
        *,
        coarse_only: bool = False,
    ) -> Tensor:
        """Decode fitted equal-area grid cells to unit-sphere cell centers."""
        if coarse_ids.shape != fine_ids.shape:
            raise ValueError("coarse_ids and fine_ids must have the same shape")
        vocabulary_size = self.config.subtoken_vocabulary_size
        if torch.any(coarse_ids < 0) or torch.any(coarse_ids >= vocabulary_size):
            raise ValueError("coarse subtoken ID is outside its vocabulary")
        if torch.any(fine_ids < 0) or torch.any(fine_ids >= vocabulary_size):
            raise ValueError("fine subtoken ID is outside its vocabulary")

        coarse_bins = self.config.grid_coarse_bins_per_axis
        fine_bins = self.config.grid_fine_bins_per_axis
        total_bins = coarse_bins * fine_bins
        coarse_latitude = torch.div(
            coarse_ids.long(), coarse_bins, rounding_mode="floor"
        )
        coarse_longitude = coarse_ids.long().remainder(coarse_bins)
        if coarse_only:
            latitude_bin = coarse_latitude.float() * fine_bins + fine_bins / 2.0
            longitude_bin = coarse_longitude.float() * fine_bins + fine_bins / 2.0
        else:
            fine_latitude = torch.div(fine_ids.long(), fine_bins, rounding_mode="floor")
            fine_longitude = fine_ids.long().remainder(fine_bins)
            latitude_bin = (
                coarse_latitude.float() * fine_bins + fine_latitude.float() + 0.5
            )
            longitude_bin = (
                coarse_longitude.float() * fine_bins + fine_longitude.float() + 0.5
            )

        latitude_min = math.sin(math.radians(self.config.grid_latitude_min))
        latitude_max = math.sin(math.radians(self.config.grid_latitude_max))
        latitude_coordinate = latitude_min + (latitude_bin / total_bins) * (
            latitude_max - latitude_min
        )
        longitude = self.config.grid_longitude_min + (longitude_bin / total_bins) * (
            self.config.grid_longitude_max - self.config.grid_longitude_min
        )
        latitude = torch.asin(latitude_coordinate.clamp(-1.0, 1.0))
        longitude = torch.deg2rad(longitude)
        cos_latitude = torch.cos(latitude)
        return torch.stack(
            (
                cos_latitude * torch.cos(longitude),
                cos_latitude * torch.sin(longitude),
                torch.sin(latitude),
            ),
            dim=-1,
        )

    def _position_decoder(self, input_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, self.config.model_dim),
            nn.GELU(),
            nn.Linear(self.config.model_dim, self.config.model_dim),
            nn.GELU(),
            nn.Linear(self.config.model_dim, 3),
        )

    def _positions(self, features: Tensor) -> Tensor:
        sequence_length = features.shape[1]
        if sequence_length > self.config.max_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds configured maximum "
                f"{self.config.max_sequence_length}"
            )
        return torch.arange(sequence_length, device=features.device).unsqueeze(0)

    def _attention_mask(self, features: Tensor) -> Tensor | None:
        if not self.config.causal_attention:
            return None
        sequence_length = features.shape[1]
        return torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=features.device,
            ),
            diagonal=1,
        )

    def _encode_quantized(
        self,
        features: Tensor,
        padding_mask: Tensor | None,
    ) -> tuple[Tensor, BinarySphericalQuantizerOutput]:
        if features.ndim != 3:
            raise ValueError("features must have shape [batch, time, feature]")
        if features.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"expected {self.config.input_dim} features, got {features.shape[-1]}"
            )
        if padding_mask is not None and padding_mask.shape != features.shape[:2]:
            raise ValueError("padding_mask must have shape [batch, time]")

        features = torch.nan_to_num(features.float())
        normalized = self.standardizer(features)
        fourier = self.fourier(features[..., :3])
        if self.config.token_local_geography:
            if self.local_encoder is None:
                raise RuntimeError("token-local encoder is not initialized")
            local_input = torch.cat((normalized[..., :3], fourier), dim=-1)
            hidden = self.local_encoder(self.input_projection(local_input))
            return normalized, self.quantizer(hidden, padding_mask)

        positions = self._positions(features)
        if self.encoder_position is None or self.encoder is None:
            raise RuntimeError("contextual encoder is not initialized")
        hidden = self.input_projection(torch.cat((normalized, fourier), dim=-1))
        hidden = hidden + self.encoder_position(positions)
        hidden = self.encoder(
            hidden,
            mask=self._attention_mask(features),
            src_key_padding_mask=padding_mask,
        )
        return normalized, self.quantizer(hidden, padding_mask)

    def _decode(
        self,
        codes: Tensor,
        positions: Tensor,
        padding_mask: Tensor | None,
    ) -> Tensor:
        if self.code_projection is None or self.decoder_position is None:
            raise RuntimeError("contextual decoder is not initialized")
        if self.decoder is None or self.output_projection is None:
            raise RuntimeError("contextual decoder is not initialized")
        hidden = self.code_projection(codes) + self.decoder_position(positions)
        hidden = self.decoder(
            hidden,
            mask=self._attention_mask(codes),
            src_key_padding_mask=padding_mask,
        )
        return self.output_projection(hidden)

    def _decode_token_local(self, codes: Tensor) -> tuple[Tensor, Tensor]:
        if self.coarse_position_decoder is None:
            raise RuntimeError("token-local decoder is not initialized")
        if self.fine_residual_decoder is None:
            raise RuntimeError("token-local decoder is not initialized")
        half = self.config.subtoken_bits
        coarse = F.normalize(
            self.coarse_position_decoder(codes[..., :half]),
            p=2,
            dim=-1,
            eps=1e-4,
        )
        residual = torch.tanh(self.fine_residual_decoder(codes))
        fine = F.normalize(
            coarse + self.config.fine_residual_scale * residual,
            p=2,
            dim=-1,
            eps=1e-4,
        )
        return coarse, fine

    def _position_features(self, sphere: Tensor, reference: Tensor) -> Tensor:
        result = torch.zeros_like(reference)
        result[..., :3] = sphere
        return result

    def forward(
        self,
        features: Tensor,
        padding_mask: Tensor | None = None,
    ) -> KronosSpatialTokenizerOutput:
        """Compute Kronos coarse/fine reconstructions and tokenizer loss."""
        if self.config.hierarchical_grid_geography:
            coarse_ids, fine_ids = self._encode_hierarchical_grid(
                features, padding_mask
            )
            coarse_sphere = self._decode_hierarchical_grid(
                coarse_ids,
                fine_ids,
                coarse_only=True,
            )
            fine_sphere = self._decode_hierarchical_grid(coarse_ids, fine_ids)
            coarse_features = self._position_features(coarse_sphere, features)
            fine_features = self._position_features(fine_sphere, features)
            coarse_loss = _masked_mean(
                _spherical_error(coarse_features, features), padding_mask
            )
            fine_loss = _masked_mean(
                _spherical_error(fine_features, features), padding_mask
            )
            geographic_loss = (
                self.config.coarse_geographic_fraction * coarse_loss
                + (1.0 - self.config.coarse_geographic_fraction) * fine_loss
            )
            zero = features.sum() * 0.0
            return KronosSpatialTokenizerOutput(
                loss=geographic_loss,
                coarse_loss=coarse_loss,
                fine_loss=fine_loss,
                commitment_loss=zero,
                geographic_loss=geographic_loss,
                bit_balance_loss=zero,
                code_decorrelation_loss=zero,
                spatial_code_loss=zero,
                fine_improvement_loss=zero,
                coarse_ids=coarse_ids,
                fine_ids=fine_ids,
                binary_codes=subtoken_ids_to_binary(
                    coarse_ids,
                    fine_ids,
                    latent_bits=self.config.latent_bits,
                ),
                coarse_reconstruction=coarse_features,
                fine_reconstruction=fine_features,
            )

        normalized, quantized = self._encode_quantized(features, padding_mask)
        zero = quantized.commitment_loss * 0.0
        bit_balance_loss = zero
        code_decorrelation_loss = zero
        spatial_code_loss = zero
        fine_improvement_loss = zero

        if self.config.token_local_geography:
            coarse_sphere, fine_sphere = self._decode_token_local(
                quantized.straight_through
            )
            coarse_features = self._position_features(coarse_sphere, features)
            fine_features = self._position_features(fine_sphere, features)
            coarse_error = _spherical_error(coarse_features, features)
            fine_error = _spherical_error(fine_features, features)
            coarse_loss = _masked_mean(coarse_error, padding_mask)
            fine_loss = _masked_mean(fine_error, padding_mask)
            geographic_loss = (
                self.config.coarse_geographic_fraction * coarse_loss
                + (1.0 - self.config.coarse_geographic_fraction) * fine_loss
            )
            fine_improvement_loss = _masked_mean(
                F.relu(
                    fine_error
                    - coarse_error.detach()
                    + self.config.fine_improvement_margin
                ),
                padding_mask,
            )
            bit_balance_loss, code_decorrelation_loss = _code_regularizers(
                quantized.straight_through,
                padding_mask,
            )
            spatial_code_loss = _spatial_code_structure_loss(
                quantized.straight_through,
                features,
                padding_mask,
                coarse_bits=self.config.subtoken_bits,
                coarse_distance_scale_km=self.config.coarse_distance_scale_km,
                fine_distance_scale_km=self.config.fine_distance_scale_km,
            )
            loss = (
                self.config.geographic_loss_weight * geographic_loss
                + self.config.commitment_loss_weight * quantized.commitment_loss
                + self.config.bit_balance_loss_weight * bit_balance_loss
                + self.config.code_decorrelation_loss_weight * code_decorrelation_loss
                + self.config.spatial_code_loss_weight * spatial_code_loss
                + self.config.fine_improvement_loss_weight * fine_improvement_loss
            )
            return KronosSpatialTokenizerOutput(
                loss=loss,
                coarse_loss=coarse_loss,
                fine_loss=fine_loss,
                commitment_loss=quantized.commitment_loss,
                geographic_loss=geographic_loss,
                bit_balance_loss=bit_balance_loss,
                code_decorrelation_loss=code_decorrelation_loss,
                spatial_code_loss=spatial_code_loss,
                fine_improvement_loss=fine_improvement_loss,
                coarse_ids=quantized.coarse_ids,
                fine_ids=quantized.fine_ids,
                binary_codes=quantized.codes,
                coarse_reconstruction=coarse_features,
                fine_reconstruction=fine_features,
            )

        positions = self._positions(features)
        half = self.config.subtoken_bits
        coarse_codes = torch.cat(
            (
                quantized.straight_through[..., :half],
                torch.zeros_like(quantized.straight_through[..., half:]),
            ),
            dim=-1,
        )
        coarse_normalized = self._decode(coarse_codes, positions, padding_mask)
        fine_normalized = self._decode(
            quantized.straight_through,
            positions,
            padding_mask,
        )

        coarse_loss = _masked_mse(coarse_normalized, normalized, padding_mask)
        fine_loss = _masked_mse(fine_normalized, normalized, padding_mask)
        coarse_features = self.standardizer.inverse(coarse_normalized)
        fine_features = self.standardizer.inverse(fine_normalized)
        geographic_loss = 0.5 * (
            _masked_spherical_loss(coarse_features, features, padding_mask)
            + _masked_spherical_loss(fine_features, features, padding_mask)
        )
        loss = (
            self.config.coarse_loss_weight * coarse_loss
            + self.config.fine_loss_weight * fine_loss
            + self.config.commitment_loss_weight * quantized.commitment_loss
            + self.config.geographic_loss_weight * geographic_loss
        )

        return KronosSpatialTokenizerOutput(
            loss=loss,
            coarse_loss=coarse_loss,
            fine_loss=fine_loss,
            commitment_loss=quantized.commitment_loss,
            geographic_loss=geographic_loss,
            bit_balance_loss=bit_balance_loss,
            code_decorrelation_loss=code_decorrelation_loss,
            spatial_code_loss=spatial_code_loss,
            fine_improvement_loss=fine_improvement_loss,
            coarse_ids=quantized.coarse_ids,
            fine_ids=quantized.fine_ids,
            binary_codes=quantized.codes,
            coarse_reconstruction=coarse_features,
            fine_reconstruction=fine_features,
        )

    @torch.no_grad()
    def encode(
        self,
        features: Tensor,
        padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Encode continuous observations to coarse and fine subtoken IDs."""
        if self.config.hierarchical_grid_geography:
            return self._encode_hierarchical_grid(features, padding_mask)
        was_training = self.training
        self.eval()
        _, quantized = self._encode_quantized(features, padding_mask)
        if was_training:
            self.train()
        return quantized.coarse_ids, quantized.fine_ids

    @torch.no_grad()
    def decode_ids(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Decode hierarchical subtoken IDs back to continuous features."""
        if self.config.hierarchical_grid_geography:
            if coarse_ids.ndim == 1:
                coarse_ids = coarse_ids.unsqueeze(0)
                fine_ids = fine_ids.unsqueeze(0)
            fine_sphere = self._decode_hierarchical_grid(coarse_ids, fine_ids)
            reference = torch.zeros(
                *fine_sphere.shape[:-1],
                self.config.input_dim,
                dtype=fine_sphere.dtype,
                device=fine_sphere.device,
            )
            return self._position_features(fine_sphere, reference)
        codes = subtoken_ids_to_binary(
            coarse_ids,
            fine_ids,
            latent_bits=self.config.latent_bits,
        ).to(next(self.parameters()).device)
        if codes.ndim == 2:
            codes = codes.unsqueeze(0)
        if self.config.token_local_geography:
            _, fine_sphere = self._decode_token_local(codes)
            reference = torch.zeros(
                *fine_sphere.shape[:-1],
                self.config.input_dim,
                dtype=fine_sphere.dtype,
                device=fine_sphere.device,
            )
            return self._position_features(fine_sphere, reference)
        positions = self._positions(codes)
        reconstruction = self._decode(codes, positions, padding_mask)
        return self.standardizer.inverse(reconstruction)

    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save configuration, weights, and fitted feature statistics."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / self.config_name).write_text(
            json.dumps(asdict(self.config), indent=2),
            encoding="utf-8",
        )
        torch.save(self.state_dict(), output_dir / self.weights_name)
        return output_dir

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> KronosSpatialTokenizer:
        """Load a saved spatial tokenizer."""
        model_dir = Path(model_dir)
        config = KronosSpatialTokenizerConfig(
            **json.loads((model_dir / cls.config_name).read_text(encoding="utf-8"))
        )
        model = cls(config)
        state_dict = torch.load(
            model_dir / cls.weights_name,
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        return model


__all__ = [
    "EARTH_RADIUS_KM",
    "SPATIAL_FEATURE_NAMES",
    "KronosSpatialTokenizerConfig",
    "KronosSpatialTokenizerOutput",
    "KronosSpatialTokenizer",
    "BinarySphericalQuantizer",
    "FeatureStandardizer",
    "latlon_to_unit_sphere",
    "build_spatial_features",
    "binary_to_subtoken_ids",
    "subtoken_ids_to_binary",
]
