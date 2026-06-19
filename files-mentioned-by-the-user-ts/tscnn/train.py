from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .data import SignManifestDataset, collate_sign_batch
from .metrics import word_error_rate
from .model import TSCNN, TSCNNConfig, collapse_ctc_path, greedy_ctc_paths

logger = logging.getLogger(__name__)


class RandomSmokeDataset(Dataset):
    def __init__(self, samples: int = 4, classes: int = 32):
        self.samples = samples
        self.classes = classes

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        time = 16 + index
        target = torch.randint(1, self.classes, (4,), dtype=torch.long)
        return {
            "manual": torch.randn(time, 3, 64, 64),
            "head": torch.randn(time, 1, 64, 64),
            "gloss": target,
            "input_length": torch.tensor(time, dtype=torch.long),
            "target_length": torch.tensor(target.numel(), dtype=torch.long),
        }


def make_model(args: argparse.Namespace) -> TSCNN:
    config = TSCNNConfig(
        num_classes=args.num_classes,
        manual_in_channels=args.manual_channels,
        head_in_channels=args.head_channels,
        spatial_feature_dim=args.spatial_feature_dim,
        separate_channels=args.separate_channels,
        joint_channels=args.joint_channels,
        temporal_entities=args.temporal_entities,
        temporal_kernel_size=args.temporal_kernel_size,
        blstm_hidden_size=args.blstm_hidden_size,
        dropout=args.dropout,
        fem_weight=args.fem_weight,
    )
    return TSCNN(config)


def training_step(
    model: TSCNN,
    batch: dict[str, Tensor],
    ctc_loss: nn.CTCLoss,
    device: torch.device,
) -> tuple[Tensor, dict[str, float]]:
    manual = batch["manual"].to(device)
    head = batch["head"].to(device)
    targets = batch["targets"].to(device)
    input_lengths = batch["input_lengths"].to(device)
    target_lengths = batch["target_lengths"].to(device)

    output = model(manual, head)
    log_probs = output["log_probs"]
    output_lengths = model.output_lengths(input_lengths)

    # Warn when temporal downsampling makes CTC infeasible (output < target length).
    # CTCLoss with zero_infinity=True silently returns 0 in this case, masking training failures.
    if (output_lengths < target_lengths).any():
        logger.warning(
            "Some output_lengths (%s) are shorter than target_lengths (%s). "
            "CTC loss will be zeroed for those samples (zero_infinity=True). "
            "Consider reducing --temporal-entities or using longer input sequences.",
            output_lengths.tolist(),
            target_lengths.tolist(),
        )

    ctc = ctc_loss(log_probs.transpose(0, 1), targets, output_lengths, target_lengths)
    fem_targets = greedy_ctc_paths(log_probs.detach())
    fem = model.fem.loss(output["fem_logits"], fem_targets, blank_id=model.config.blank_id)
    loss = ctc + model.config.fem_weight * fem
    return loss, {"ctc": float(ctc.detach()), "fem": float(fem.detach())}


@torch.no_grad()
def evaluate(model: TSCNN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    references: list[list[int]] = []
    hypotheses: list[list[int]] = []
    for batch in loader:
        input_lengths = batch["input_lengths"].to(device)
        output = model(batch["manual"].to(device), batch["head"].to(device))
        # Compute valid output lengths so padded timesteps are excluded from decoding.
        output_lengths = model.output_lengths(input_lengths).cpu()
        paths = greedy_ctc_paths(output["log_probs"]).cpu()
        offset = 0
        for idx, target_length in enumerate(batch["target_lengths"].tolist()):
            references.append(batch["targets"][offset : offset + target_length].tolist())
            offset += target_length
            # Trim path to valid frames only before CTC collapse to avoid decoding padding.
            valid_len = int(output_lengths[idx])
            hypotheses.append(
                collapse_ctc_path(paths[idx, :valid_len].tolist(), blank_id=model.config.blank_id)
            )
    return word_error_rate(references, hypotheses)


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader | None]:
    if args.smoke_test:
        train_data = RandomSmokeDataset(classes=args.num_classes)
        val_data = RandomSmokeDataset(samples=2, classes=args.num_classes)
    else:
        if not args.train_manifest:
            raise ValueError("--train-manifest is required unless --smoke-test is used")
        train_data = SignManifestDataset(args.train_manifest, args.data_root)
        val_data = SignManifestDataset(args.val_manifest, args.data_root) if args.val_manifest else None
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_sign_batch,
    )
    val_loader = (
        DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_sign_batch)
        if val_data is not None
        else None
    )
    return train_loader, val_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TS-CNN for continuous sign language recognition")
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/tscnn.pt"))
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--manual-channels", type=int, default=3)
    parser.add_argument("--head-channels", type=int, default=1)
    parser.add_argument("--spatial-feature-dim", type=int, default=1024)
    parser.add_argument("--separate-channels", type=int, default=1024)
    parser.add_argument("--joint-channels", type=int, default=256)
    parser.add_argument("--temporal-entities", type=int, default=3)
    parser.add_argument("--temporal-kernel-size", type=int, default=3)
    parser.add_argument("--blstm-hidden-size", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--fem-weight", type=float, default=1.0)
    parser.add_argument("--clip-grad-norm", type=float, default=5.0,
                        help="Max gradient norm for clipping (0 to disable).")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    device = torch.device(args.device)
    model = make_model(args).to(device)
    train_loader, val_loader = build_loaders(args)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 40], gamma=0.25)
    ctc_loss = nn.CTCLoss(blank=model.config.blank_id, zero_infinity=True)

    best_wer = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        total_loss = 0.0
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            loss, parts = training_step(model, batch, ctc_loss, device)
            loss.backward()
            # Gradient clipping prevents LSTM exploding gradients during CTC training.
            if args.clip_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            optimizer.step()
            total_loss += float(loss.detach())
            progress.set_postfix(loss=f"{float(loss.detach()):.3f}", ctc=f"{parts['ctc']:.3f}", fem=f"{parts['fem']:.3f}")
        scheduler.step()

        mean_loss = total_loss / max(len(train_loader), 1)
        if val_loader is not None:
            wer = evaluate(model, val_loader, device)
            print(f"epoch={epoch} train_loss={mean_loss:.4f} val_wer={wer:.4f}")
            if wer < best_wer:
                best_wer = wer
                torch.save({"model": model.state_dict(), "config": model.config}, args.output)
        else:
            print(f"epoch={epoch} train_loss={mean_loss:.4f}")
            torch.save({"model": model.state_dict(), "config": model.config}, args.output)


if __name__ == "__main__":
    main()

