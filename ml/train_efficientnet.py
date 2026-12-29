"""Resumable EfficientNetB0 5-fold dev CV training engine (Milestone M3).

Strictly designed for Google Colab GPU training while keeping all training logic
reusable and testable outside notebooks:
- Checks CUDA availability explicitly when ``require_gpu=True`` and aborts with
  a clear error instead of silently running a huge CPU job.
- Builds EfficientNetB0 with a single ``GAP -> Dropout -> Linear(1280, 6)`` head
  so exact GAP-CAM == Grad-CAM equivalence holds for M5.
- Reads ONLY ``outer_split == 'dev'`` rows via ``ml.data_loading.load_dev_fold_records``;
  the frozen outer ``test`` split is never loaded, evaluated, or touched.
- Saves atomic checkpoints after EVERY epoch (model, optimizer, scheduler, AMP scaler,
  RNG states, history, config fingerprint) for safe Colab interruption recovery.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml.data_loading import (
    DEFAULT_INPUT_SIZE,
    EXPECTED_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LETTERBOX_FILL_RGB,
    NUM_CLASSES,
    ZipImageReader,
    compute_class_weights,
    compute_classification_metrics,
    letterbox_resize_pil,
    load_dev_fold_records,
    normalize_rgb_to_chw_float32,
    rebuild_cv_summary,
    sha256_file,
    verify_m2_manifests,
)

AUGMENTATION_VERSION = "pad_ufes_m3_aug_v1"


@dataclass(frozen=True)
class TrainingConfig:
    model_variant: str = "efficientnet_b0_finetuned"  # "efficientnet_b0_frozen" | "efficientnet_b0_finetuned"
    seed: int = 42
    num_folds: int = 5
    input_size: int = DEFAULT_INPUT_SIZE
    batch_size: int = 32
    num_workers: int = 0  # 0 keeps cached ZipFile handles strictly single-process & safe
    dropout: float = 0.3
    pretrained: bool = True
    # Stage 1 (frozen head warm-up)
    stage1_epochs: int = 6
    stage1_lr: float = 1e-3
    # Stage 2 (fine-tuning; ignored when model_variant == "efficientnet_b0_frozen")
    stage2_epochs: int = 24
    stage2_backbone_lr: float = 1e-4
    stage2_head_lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 8
    use_amp: bool = True
    require_gpu: bool = True

    def total_epochs(self) -> int:
        if self.model_variant == "efficientnet_b0_frozen":
            return self.stage1_epochs
        if self.model_variant == "efficientnet_b0_finetuned":
            return self.stage1_epochs + self.stage2_epochs
        raise ValueError(f"Unsupported model_variant: {self.model_variant!r}")

    def fingerprint(
        self,
        *,
        fold: int,
        manifest_sha256: str | None = None,
        class_weights: list[float] | None = None,
        augmentation_version: str = AUGMENTATION_VERSION,
    ) -> str:
        payload = json.dumps(
            {
                "fold": fold,
                "manifest_sha256": manifest_sha256,
                "class_weights": [round(float(w), 6) for w in class_weights] if class_weights is not None else None,
                "augmentation_version": augmentation_version,
                **asdict(self),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def detect_and_validate_device(*, require_gpu: bool = True) -> dict[str, Any]:
    """Detect CUDA device and abort cleanly if GPU was required but unavailable."""
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return {
            "device": f"cuda:{idx}",
            "cuda_available": True,
            "gpu_name": str(props.name),
            "vram_gb": round(float(props.total_memory) / (1024 ** 3), 2),
        }
    if require_gpu:
        raise RuntimeError(
            "GPU training was requested (require_gpu=True), but no CUDA GPU is available. "
            "In Google Colab, select Runtime -> Change runtime type -> T4 GPU (or set "
            "require_gpu=False only for tiny local synthetic tests)."
        )
    return {
        "device": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": 0.0,
    }


def build_efficientnet_b0(
    *,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build EfficientNetB0 with a single GAP -> Dropout -> Linear head (exact GAP-CAM == Grad-CAM)."""
    from torchvision import models  # Lazy import so CPU unit tests without torchvision run cleanly.

    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = int(model.classifier[1].in_features)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=False),
        nn.Linear(in_features, num_classes),
    )
    if freeze_backbone:
        set_backbone_trainable(model, trainable=False)
    return model


def _is_classifier_name(name: str) -> bool:
    return (
        name == "classifier"
        or name.startswith("classifier.")
        or name == "head"
        or name.startswith("head.")
        or name == "fc"
        or name.startswith("fc.")
    )


def set_backbone_trainable(model: nn.Module, *, trainable: bool) -> None:
    """Freeze/unfreeze convolutional feature extractor while always keeping classifier trainable."""
    for name, param in model.named_parameters():
        if _is_classifier_name(name):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def set_stage_train_mode(model: nn.Module, *, backbone_trainable: bool) -> None:
    """Put model into training mode while keeping frozen backbone BatchNorm/Dropout in eval mode.

    In PyTorch, ``nn.BatchNorm2d`` layers continue mutating ``running_mean`` and
    ``running_var`` whenever ``module.training`` is True, even if ``requires_grad=False``.
    Calling this helper instead of bare ``model.train()`` prevents BatchNorm drift in
    ``efficientnet_b0_frozen`` and Stage 1 of ``efficientnet_b0_finetuned`` while keeping
    the classifier head (and its Dropout) in training mode.
    """
    model.train()
    if backbone_trainable:
        return
    for mod_name, module in model.named_modules():
        if not mod_name or _is_classifier_name(mod_name):
            continue
        if len(list(module.children())) == 0:
            module.eval()


class PadUfesDevDataset(Dataset):
    """Pixel-only dataset reading dev records from M2 ZIP archives (never test, never metadata)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        reader: ZipImageReader,
        *,
        input_size: int = DEFAULT_INPUT_SIZE,
        is_train: bool = False,
        augment_transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.records = list(records)
        self.reader = reader
        self.input_size = input_size
        self.is_train = is_train
        self.augment_transform = augment_transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str, str]:
        rec = self.records[idx]
        img = self.reader.read_rgb_pil(rec["source_location"])
        img = letterbox_resize_pil(img, target_size=self.input_size, fill_rgb=LETTERBOX_FILL_RGB)
        if self.is_train and self.augment_transform is not None:
            img = self.augment_transform(img)
        chw = normalize_rgb_to_chw_float32(img, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return torch.from_numpy(chw), int(rec["label"]), str(rec["img_id"]), str(rec["patient_id"])


def build_default_train_augmentation() -> Callable[[Any], Any]:
    """Smartphone-appropriate mild augmentations (tight hue shift to preserve pigment cues)."""
    from torchvision import transforms  # Lazy import

    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomAffine(degrees=25, translate=(0.05, 0.05), scale=(0.88, 1.12), fill=LETTERBOX_FILL_RGB),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
        ]
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda_all"]])


def _build_optimizer_and_scheduler(
    model: nn.Module,
    config: TrainingConfig,
    *,
    stage: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    if stage == 1:
        set_backbone_trainable(model, trainable=False)
        head_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(head_params, lr=config.stage1_lr, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.stage1_epochs))
        return optimizer, scheduler

    set_backbone_trainable(model, trainable=True)
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_classifier_name(name):
            head_params.append(param)
        else:
            backbone_params.append(param)
    param_groups = [
        {"params": backbone_params, "lr": config.stage2_backbone_lr},
        {"params": head_params, "lr": config.stage2_head_lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.stage2_epochs))
    return optimizer, scheduler


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
) -> tuple[float, dict[str, Any], np.ndarray, list[int], list[str], list[str]]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    logits_list: list[np.ndarray] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    img_ids: list[str] = []
    patient_ids: list[str] = []

    amp_enabled = use_amp and device.type == "cuda"
    with torch.no_grad():
        for x, y, batch_img_ids, batch_pat_ids in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)
            bs = int(y.size(0))
            total_loss += float(loss.item()) * bs
            total_n += bs
            logits_np = logits.detach().float().cpu().numpy()
            logits_list.append(logits_np)
            y_true.extend(y.detach().cpu().tolist())
            y_pred.extend(np.argmax(logits_np, axis=1).tolist())
            img_ids.extend(list(batch_img_ids))
            patient_ids.extend(list(batch_pat_ids))

    avg_loss = total_loss / max(1, total_n)
    metrics = compute_classification_metrics(y_true, y_pred)
    all_logits = np.concatenate(logits_list, axis=0) if logits_list else np.zeros((0, NUM_CLASSES), dtype=np.float32)
    return avg_loss, metrics, all_logits, y_true, img_ids, patient_ids


def train_single_fold(
    *,
    fold: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: list[float],
    config: TrainingConfig,
    output_dir: Path,
    model_factory: Callable[[], nn.Module],
    manifest_sha256: str | None = None,
    augmentation_version: str = AUGMENTATION_VERSION,
    epoch_callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train or safely resume a single CV fold with atomic per-epoch checkpointing.

    Accepts injected ``DataLoader``s and ``model_factory`` so the full resume,
    checkpointing, optimizer/scheduler persistence, BatchNorm freeze behavior,
    early-stopping crash recovery, and OOF logit logic can be unit-tested locally
    on CPU with tiny synthetic models.
    """
    device_info = detect_and_validate_device(require_gpu=config.require_gpu)
    device = torch.device(device_info["device"])
    amp_enabled = config.use_amp and device.type == "cuda"

    fold_dir = Path(output_dir) / config.model_variant / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = fold_dir / "last_checkpoint.pt"
    best_ckpt_path = fold_dir / "best_checkpoint.pt"
    history_path = fold_dir / "history.json"
    config_path = fold_dir / "fold_config.json"
    metrics_path = fold_dir / "fold_metrics.json"
    oof_path = fold_dir / "val_oof_logits.npz"

    fingerprint = config.fingerprint(
        fold=fold,
        manifest_sha256=manifest_sha256,
        class_weights=class_weights,
        augmentation_version=augmentation_version,
    )
    total_epochs = config.total_epochs()

    seed_everything(config.seed + fold)
    model = model_factory().to(device)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled) if device.type == "cuda" else None

    start_epoch = 0
    current_stage = 1
    best_val_macro_f1 = -1.0
    best_val_bal_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    resumed = False
    stopped_early = False

    optimizer, scheduler = _build_optimizer_and_scheduler(model, config, stage=1)

    if last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("config_fingerprint") != fingerprint:
            raise ValueError(
                f"Checkpoint config mismatch in {last_ckpt_path}: "
                f"expected {fingerprint}, found {ckpt.get('config_fingerprint')}."
            )

        is_completed = bool(ckpt.get("completed"))
        if is_completed:
            if not best_ckpt_path.is_file():
                raise RuntimeError(
                    f"Inconsistent completed fold state in {fold_dir}: "
                    "last_checkpoint.pt reports completed=True, but best_checkpoint.pt is missing. "
                    "Refusing to overwrite or restart training silently."
                )
            if metrics_path.is_file() and oof_path.is_file():
                existing_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                if existing_metrics.get("config_fingerprint") != fingerprint:
                    raise ValueError(
                        f"Completed fold_metrics.json fingerprint mismatch in {metrics_path}: "
                        f"expected {fingerprint}, found {existing_metrics.get('config_fingerprint')}."
                    )
                return existing_metrics

            # Crash window recovery: fold already completed (including early stopping),
            # but OOF logits and/or metrics JSON were not finished yet. Skip epoch loop
            # and regenerate missing final artifacts directly from best_checkpoint.pt.
            resumed = True
            current_stage = int(ckpt["stage"])
            start_epoch = total_epochs
            best_val_macro_f1 = float(ckpt["best_val_macro_f1"])
            best_val_bal_acc = float(ckpt["best_val_bal_acc"])
            best_val_loss = float(ckpt["best_val_loss"])
            best_epoch = int(ckpt["best_epoch"])
            epochs_no_improve = int(ckpt["epochs_no_improve"])
            history = list(ckpt["history"])
            stopped_early = bool(ckpt.get("stopped_early", int(ckpt["epoch"]) + 1 < total_epochs))
        else:
            if not best_ckpt_path.is_file():
                raise RuntimeError(
                    f"Inconsistent in-progress fold state in {fold_dir}: "
                    "last_checkpoint.pt exists, but best_checkpoint.pt is missing. "
                    "Refusing to continue silently."
                )
            resumed = True
            current_stage = int(ckpt["stage"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_macro_f1 = float(ckpt["best_val_macro_f1"])
            best_val_bal_acc = float(ckpt["best_val_bal_acc"])
            best_val_loss = float(ckpt["best_val_loss"])
            best_epoch = int(ckpt["best_epoch"])
            epochs_no_improve = int(ckpt["epochs_no_improve"])
            history = list(ckpt["history"])
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer, scheduler = _build_optimizer_and_scheduler(model, config, stage=current_stage)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if scaler is not None and ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            _restore_rng_state(ckpt.get("rng_state"))
    else:
        stray_artifacts = [
            p.name for p in (best_ckpt_path, metrics_path, oof_path, history_path) if p.exists()
        ]
        if stray_artifacts:
            raise RuntimeError(
                f"Inconsistent artifact state in {fold_dir}: last_checkpoint.pt is missing, "
                f"while existing fold artifact(s) remain ({', '.join(stray_artifacts)}). "
                "Refusing to overwrite valid artifacts silently."
            )
        _atomic_write_json(
            config_path,
            {
                "fold": fold,
                "config_fingerprint": fingerprint,
                "manifest_sha256": manifest_sha256,
                "augmentation_version": augmentation_version,
                "config": asdict(config),
                "class_names": list(EXPECTED_CLASSES),
                "class_weights": class_weights,
                "device_info": device_info,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )

    for epoch in range(start_epoch, total_epochs):
        epoch_start = time.perf_counter()
        target_stage = 1 if epoch < config.stage1_epochs else 2
        if target_stage != current_stage:
            current_stage = target_stage
            optimizer, scheduler = _build_optimizer_and_scheduler(model, config, stage=current_stage)
            epochs_no_improve = 0  # fresh patience window when entering fine-tuning

        epoch_lrs = [round(float(pg["lr"]), 8) for pg in optimizer.param_groups]
        set_stage_train_mode(model, backbone_trainable=(current_stage == 2))
        train_loss_sum = 0.0
        train_n = 0
        for x, y, _img_ids, _pat_ids in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                optimizer.step()
            bs = int(y.size(0))
            train_loss_sum += float(loss.item()) * bs
            train_n += bs

        scheduler.step()
        train_loss = train_loss_sum / max(1, train_n)

        val_loss, val_metrics, _val_logits, _y_true, _img_ids, _pat_ids = _evaluate_loader(
            model, val_loader, criterion, device, use_amp=config.use_amp
        )
        val_macro_f1 = float(val_metrics["macro_f1"])
        val_bal_acc = float(val_metrics["balanced_accuracy"])

        is_best = (
            (val_macro_f1 > best_val_macro_f1 + 1e-8)
            or (abs(val_macro_f1 - best_val_macro_f1) <= 1e-8 and val_bal_acc > best_val_bal_acc + 1e-8)
            or (
                abs(val_macro_f1 - best_val_macro_f1) <= 1e-8
                and abs(val_bal_acc - best_val_bal_acc) <= 1e-8
                and val_loss < best_val_loss - 1e-8
            )
        )

        if is_best:
            best_val_macro_f1 = val_macro_f1
            best_val_bal_acc = val_bal_acc
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            _atomic_torch_save(
                best_ckpt_path,
                {
                    "fold": fold,
                    "epoch": epoch,
                    "stage": current_stage,
                    "config_fingerprint": fingerprint,
                    "manifest_sha256": manifest_sha256,
                    "augmentation_version": augmentation_version,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_metrics": val_metrics,
                    "class_names": list(EXPECTED_CLASSES),
                },
            )
        else:
            epochs_no_improve += 1

        epoch_record = {
            "epoch": epoch,
            "stage": current_stage,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_macro_f1": val_macro_f1,
            "val_balanced_accuracy": val_bal_acc,
            "val_accuracy": float(val_metrics["accuracy"]),
            "lr": epoch_lrs,
            "is_best": is_best,
            "duration_sec": round(time.perf_counter() - epoch_start, 2),
        }
        history.append(epoch_record)
        _atomic_write_json(history_path, {"fold": fold, "epochs": history})

        # Early stopping allowed in final stage only (always complete Stage 1 warm-up).
        in_final_stage = current_stage == (1 if config.model_variant == "efficientnet_b0_frozen" else 2)
        if in_final_stage and epochs_no_improve >= config.early_stopping_patience:
            stopped_early = True

        completed_now = stopped_early or (epoch + 1 >= total_epochs)
        _atomic_torch_save(
            last_ckpt_path,
            {
                "fold": fold,
                "epoch": epoch,
                "stage": current_stage,
                "config_fingerprint": fingerprint,
                "manifest_sha256": manifest_sha256,
                "augmentation_version": augmentation_version,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "rng_state": _capture_rng_state(),
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_bal_acc": best_val_bal_acc,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
                "stopped_early": stopped_early,
                "completed": completed_now,
            },
        )

        if epoch_callback is not None:
            epoch_callback(epoch, epoch_record)
        if stopped_early:
            break

    # Reload best checkpoint and save DEV-ONLY out-of-fold validation logits for M4 calibration
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    if best_ckpt.get("config_fingerprint") != fingerprint:
        raise ValueError(
            f"Best checkpoint config mismatch in {best_ckpt_path}: "
            f"expected {fingerprint}, found {best_ckpt.get('config_fingerprint')}."
        )
    model.load_state_dict(best_ckpt["model_state_dict"])
    best_loss, best_metrics, oof_logits, y_true, img_ids, patient_ids = _evaluate_loader(
        model, val_loader, criterion, device, use_amp=config.use_amp
    )
    oof_tmp = oof_path.with_suffix(".tmp.npz")
    with oof_tmp.open("wb") as fh:
        np.savez_compressed(
            fh,
            logits=oof_logits.astype(np.float32),
            y_true=np.asarray(y_true, dtype=np.int64),
            img_ids=np.asarray(img_ids, dtype=object),
            patient_ids=np.asarray(patient_ids, dtype=object),
        )
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(oof_tmp, oof_path)

    fold_summary = {
        "fold": fold,
        "model_variant": config.model_variant,
        "config_fingerprint": fingerprint,
        "manifest_sha256": manifest_sha256,
        "augmentation_version": augmentation_version,
        "resumed": resumed,
        "stopped_early": stopped_early,
        "epochs_completed": len(history),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_loss), 6),
        "best_val_metrics": best_metrics,
        "class_weights": class_weights,
        "device_info": device_info,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(metrics_path, fold_summary)
    return fold_summary


def run_cv_training(
    *,
    dataset_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    config: TrainingConfig,
    folds: list[int] | None = None,
) -> dict[str, Any]:
    """Run resumable 5-fold dev CV for EfficientNetB0 (frozen or fine-tuned)."""
    detect_and_validate_device(require_gpu=config.require_gpu)
    manifest_file = Path(manifest_path)
    verify_m2_manifests(manifest_file.parent)
    manifest_sha256 = sha256_file(manifest_file)

    target_folds = list(range(config.num_folds)) if folds is None else list(folds)
    train_aug = build_default_train_augmentation()

    with ZipImageReader(dataset_dir) as reader:
        for fold in target_folds:
            train_recs, val_recs = load_dev_fold_records(
                manifest_file, val_fold=fold, num_folds=config.num_folds
            )
            class_weights = compute_class_weights(train_recs)
            train_ds = PadUfesDevDataset(
                train_recs, reader, input_size=config.input_size, is_train=True, augment_transform=train_aug
            )
            val_ds = PadUfesDevDataset(
                val_recs, reader, input_size=config.input_size, is_train=False
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=torch.cuda.is_available(),
            )

            def _make_model() -> nn.Module:
                return build_efficientnet_b0(
                    num_classes=NUM_CLASSES,
                    pretrained=config.pretrained,
                    dropout=config.dropout,
                    freeze_backbone=(config.model_variant == "efficientnet_b0_frozen"),
                )

            print(f"=== [{config.model_variant}] Fold {fold} | train={len(train_recs)} val={len(val_recs)} ===")
            train_single_fold(
                fold=fold,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=class_weights,
                config=config,
                output_dir=output_dir,
                model_factory=_make_model,
                manifest_sha256=manifest_sha256,
                augmentation_version=AUGMENTATION_VERSION,
                epoch_callback=lambda ep, rec: print(
                    f"  ep {ep:02d} (s{rec['stage']}) | tr_loss={rec['train_loss']:.4f} "
                    f"va_loss={rec['val_loss']:.4f} macro_f1={rec['val_macro_f1']:.4f} "
                    f"bal_acc={rec['val_balanced_accuracy']:.4f}{' *BEST*' if rec['is_best'] else ''}"
                ),
            )

    # Reconstruct merged CV summary strictly from all persisted complete fold artifacts
    # so partial-fold runs never erase results from previously completed folds.
    return rebuild_cv_summary(
        output_dir,
        config.model_variant,
        expected_num_folds=config.num_folds,
        write=True,
    )
