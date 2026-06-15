from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class TSCNNConfig:
    num_classes: int
    manual_in_channels: int = 3
    head_in_channels: int = 1
    spatial_feature_dim: int = 1024
    separate_channels: int = 1024
    joint_channels: int = 256
    temporal_entities: int = 3
    temporal_kernel_size: int = 3
    blstm_hidden_size: int = 512
    blstm_layers: int = 1
    dropout: float = 0.5
    blank_id: int = 0
    fem_weight: float = 1.0


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SpatialEncoder(nn.Module):
    """VGG11-style frame encoder used for each TS-CNN stream."""

    def __init__(self, in_channels: int, output_dim: int, dropout: float = 0.5):
        super().__init__()
        channels = [64, 128, 256, 256, 512, 512, 512, 512]
        layers: list[nn.Module] = []
        current = in_channels
        for idx, out_channels in enumerate(channels, start=1):
            layers.append(ConvBNReLU(current, out_channels))
            current = out_channels
            if idx % 2 == 0:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels[-1], output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, frames: Tensor) -> Tensor:
        if frames.ndim != 5:
            raise ValueError(f"Expected [B,T,C,H,W], got shape {tuple(frames.shape)}")
        batch, time, channels, height, width = frames.shape
        flat = frames.reshape(batch * time, channels, height, width)
        encoded = self.features(flat)
        encoded = self.pool(encoded).flatten(1)
        encoded = self.proj(encoded)
        return encoded.reshape(batch, time, -1)


class TemporalEntity(nn.Module):
    def __init__(
        self,
        num_modalities: int,
        separate_channels: int,
        joint_channels: int,
        kernel_size: int = 3,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.separate = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(separate_channels, separate_channels, kernel_size, padding=padding, bias=False),
                    nn.BatchNorm1d(separate_channels),
                )
                for _ in range(num_modalities)
            ]
        )
        self.joint_to_separate = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(joint_channels, separate_channels, kernel_size=1, bias=False),
                    nn.BatchNorm1d(separate_channels),
                )
                for _ in range(num_modalities)
            ]
        )
        self.joint_temporal = nn.Sequential(
            nn.Conv1d(joint_channels, joint_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(joint_channels),
        )
        self.separate_to_joint = nn.Sequential(
            nn.Conv1d(num_modalities * separate_channels, joint_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(joint_channels),
        )
        self.joint_fuse = nn.Sequential(
            nn.Conv1d(joint_channels * 2, joint_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(joint_channels),
        )
        self.separate_activation = nn.ReLU(inplace=True)
        self.joint_activation = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)

    def forward(self, separate: Sequence[Tensor], joint: Tensor) -> tuple[list[Tensor], Tensor]:
        separate_out = [
            self.separate_activation(layer(x) + feedback(joint))
            for layer, feedback, x in zip(self.separate, self.joint_to_separate, separate)
        ]
        separate_cat = torch.cat(separate_out, dim=1)
        joint_out = self.joint_activation(
            self.joint_fuse(torch.cat([self.joint_temporal(joint), self.separate_to_joint(separate_cat)], dim=1))
        )
        separate_out = [self.pool(x) for x in separate_out]
        joint_out = self.pool(joint_out)
        return separate_out, joint_out


class TemporalModeling(nn.Module):
    """Stacked TS-CNN temporal modeling entities with separate and joint branches."""

    def __init__(
        self,
        input_dims: Iterable[int],
        separate_channels: int = 1024,
        joint_channels: int = 256,
        entities: int = 3,
        kernel_size: int = 3,
    ):
        super().__init__()
        input_dims = list(input_dims)
        self.num_modalities = len(input_dims)
        self.input_projection = nn.ModuleList(
            [nn.Conv1d(dim, separate_channels, kernel_size=1) for dim in input_dims]
        )
        self.initial_joint = nn.Conv1d(self.num_modalities * separate_channels, joint_channels, kernel_size=1)
        self.entities = nn.ModuleList(
            [
                TemporalEntity(self.num_modalities, separate_channels, joint_channels, kernel_size)
                for _ in range(entities)
            ]
        )
        self.output_dim = self.num_modalities * separate_channels

    def forward(self, modalities: Sequence[Tensor]) -> Tensor:
        if len(modalities) != self.num_modalities:
            raise ValueError(f"Expected {self.num_modalities} modalities, got {len(modalities)}")
        separate = []
        for projection, modality in zip(self.input_projection, modalities):
            separate.append(projection(modality.transpose(1, 2)))
        joint = self.initial_joint(torch.cat(separate, dim=1))
        for entity in self.entities:
            separate, joint = entity(separate, joint)
        return torch.cat(separate, dim=1).transpose(1, 2)


class FeatureEnhancementModule(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: Tensor) -> Tensor:
        return self.classifier(features)

    @staticmethod
    def loss(logits: Tensor, targets: Tensor, blank_id: int = 0) -> Tensor:
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        non_blank = flat_targets.ne(blank_id)
        blank_scale = non_blank.float().mean().clamp_min(1.0 / flat_targets.numel())
        weights = torch.ones_like(flat_targets, dtype=flat_logits.dtype)
        weights = torch.where(non_blank, weights, weights * blank_scale)
        per_item = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        return (per_item * weights).sum() / weights.sum().clamp_min(1.0)


class TSCNN(nn.Module):
    def __init__(self, config: TSCNNConfig):
        super().__init__()
        self.config = config
        self.manual_stream = SpatialEncoder(config.manual_in_channels, config.spatial_feature_dim, config.dropout)
        self.head_stream = SpatialEncoder(config.head_in_channels, config.spatial_feature_dim, config.dropout)
        self.temporal = TemporalModeling(
            input_dims=[config.spatial_feature_dim, config.spatial_feature_dim],
            separate_channels=config.separate_channels,
            joint_channels=config.joint_channels,
            entities=config.temporal_entities,
            kernel_size=config.temporal_kernel_size,
        )
        self.blstm = nn.LSTM(
            input_size=self.temporal.output_dim,
            hidden_size=config.blstm_hidden_size,
            num_layers=config.blstm_layers,
            dropout=config.dropout if config.blstm_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        sequence_dim = config.blstm_hidden_size * 2
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(sequence_dim, config.num_classes)
        self.fem = FeatureEnhancementModule(sequence_dim, config.num_classes)

    def forward(self, manual: Tensor, head: Tensor) -> dict[str, Tensor]:
        manual_features = self.manual_stream(manual)
        head_features = self.head_stream(head)
        temporal_features = self.temporal([manual_features, head_features])
        sequence_features, _ = self.blstm(temporal_features)
        sequence_features = self.dropout(sequence_features)
        logits = self.classifier(sequence_features)
        fem_logits = self.fem(sequence_features)
        return {
            "logits": logits,
            "log_probs": logits.log_softmax(-1),
            "features": sequence_features,
            "fem_logits": fem_logits,
        }

    def output_lengths(self, input_lengths: Tensor) -> Tensor:
        lengths = input_lengths.clone()
        for _ in range(self.config.temporal_entities):
            lengths = torch.div(lengths + 1, 2, rounding_mode="floor")
        return lengths.clamp_min(1)


def greedy_ctc_paths(log_probs: Tensor) -> Tensor:
    """Frame-level labels from the CTC prediction map for FEM supervision."""

    return log_probs.argmax(dim=-1)


def collapse_ctc_path(path: Sequence[int], blank_id: int = 0) -> list[int]:
    result: list[int] = []
    previous = blank_id
    for token in path:
        if token != blank_id and token != previous:
            result.append(int(token))
        previous = int(token)
    return result
