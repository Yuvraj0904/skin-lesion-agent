"""CPU unit tests for M3 PyTorch resumable training, GPU guard, and OOF isolation.

Runnable either via:
- ``python ml/tests/test_m3_training_resume.py`` (using global Python with CPU PyTorch), OR
- ``pytest ml/tests/test_m3_training_resume.py`` (skips cleanly if torch is absent in venv).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from ml.data_loading import NUM_CLASSES, rebuild_cv_summary
    from ml.train_efficientnet import (
        TrainingConfig,
        detect_and_validate_device,
        set_backbone_trainable,
        set_stage_train_mode,
        train_single_fold,
    )

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class _SyntheticTinyDataset(torch.utils.data.Dataset if TORCH_AVAILABLE else object):
    def __init__(self, n: int, seed: int, pat_prefix: str) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 3, 16, 16, generator=g)
        self.y = torch.tensor([i % NUM_CLASSES for i in range(n)], dtype=torch.long)
        self.img_ids = [f"{pat_prefix}_{i}.png" for i in range(n)]
        self.pat_ids = [f"{pat_prefix}_{i // 2}" for i in range(n)]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], int(self.y[idx].item()), self.img_ids[idx], self.pat_ids[idx]


class _TinyCnn(nn.Module if TORCH_AVAILABLE else object):
    """Minimal stand-in matching EfficientNetB0's BatchNorm backbone + GAP -> Dropout -> Linear head."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(p=0.1), nn.Linear(8, num_classes))

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x).flatten(1)
        return self.classifier(x)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestM3TrainingAndResume(unittest.TestCase):
    def test_gpu_required_guard_fails_loudly_without_cuda(self) -> None:
        if torch.cuda.is_available():
            info = detect_and_validate_device(require_gpu=True)
            self.assertTrue(info["cuda_available"])
        else:
            with self.assertRaisesRegex(RuntimeError, "no CUDA GPU is available"):
                detect_and_validate_device(require_gpu=True)
            cpu_info = detect_and_validate_device(require_gpu=False)
            self.assertEqual(cpu_info["device"], "cpu")

    def test_interrupt_after_epoch_1_resumes_safely_and_skips_when_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            train_loader = DataLoader(_SyntheticTinyDataset(18, seed=1, pat_prefix="DEV_TR"), batch_size=6, shuffle=True)
            val_loader = DataLoader(_SyntheticTinyDataset(12, seed=2, pat_prefix="DEV_VA"), batch_size=6, shuffle=False)
            cfg = TrainingConfig(
                model_variant="efficientnet_b0_finetuned",
                seed=42,
                stage1_epochs=2,
                stage2_epochs=2,
                early_stopping_patience=10,
                use_amp=False,
                require_gpu=False,
                pretrained=False,
            )
            weights = [1.0] * NUM_CLASSES

            # Simulate interruption right after epoch 1 completes
            seen_epochs_run1 = []

            def _interrupt(ep: int, _rec: dict) -> None:
                seen_epochs_run1.append(ep)
                if ep == 1:
                    raise KeyboardInterrupt("Simulated Colab disconnect")

            with self.assertRaises(KeyboardInterrupt):
                train_single_fold(
                    fold=0,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    class_weights=weights,
                    config=cfg,
                    output_dir=out_dir,
                    model_factory=lambda: _TinyCnn(NUM_CLASSES),
                    epoch_callback=_interrupt,
                )

            self.assertEqual(seen_epochs_run1, [0, 1])
            fold_dir = out_dir / cfg.model_variant / "fold_0"
            self.assertTrue((fold_dir / "last_checkpoint.pt").is_file())
            self.assertTrue((fold_dir / "best_checkpoint.pt").is_file())
            self.assertTrue((fold_dir / "history.json").is_file())

            # Resume should continue cleanly at epoch 2 and finish at epoch 3 (total 4 epochs)
            seen_epochs_run2 = []
            summary = train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=cfg,
                output_dir=out_dir,
                model_factory=lambda: _TinyCnn(NUM_CLASSES),
                epoch_callback=lambda ep, _rec: seen_epochs_run2.append(ep),
            )
            self.assertEqual(seen_epochs_run2, [2, 3])
            self.assertTrue(summary["resumed"])
            self.assertEqual(summary["epochs_completed"], 4)

            history = json.loads((fold_dir / "history.json").read_text(encoding="utf-8"))
            self.assertEqual([e["epoch"] for e in history["epochs"]], [0, 1, 2, 3])
            self.assertEqual([e["stage"] for e in history["epochs"]], [1, 1, 2, 2])

            # Check DEV-only OOF logits artifact (close handle cleanly for Windows)
            with np.load(fold_dir / "val_oof_logits.npz", allow_pickle=True) as oof:
                self.assertEqual(oof["logits"].shape, (12, NUM_CLASSES))
                self.assertTrue(all(str(p).startswith("DEV_VA_") for p in oof["patient_ids"]))

            # Third call skips completed fold without running any epoch
            seen_epochs_run3 = []
            summary3 = train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=cfg,
                output_dir=out_dir,
                model_factory=lambda: _TinyCnn(NUM_CLASSES),
                epoch_callback=lambda ep, _rec: seen_epochs_run3.append(ep),
            )
            self.assertEqual(seen_epochs_run3, [])
            self.assertEqual(summary3["epochs_completed"], 4)

            # Mismatched config fingerprint fails explicitly
            bad_cfg = TrainingConfig(
                model_variant="efficientnet_b0_finetuned",
                seed=999,
                stage1_epochs=2,
                stage2_epochs=2,
                use_amp=False,
                require_gpu=False,
                pretrained=False,
            )
            with self.assertRaisesRegex(ValueError, "Checkpoint config mismatch"):
                train_single_fold(
                    fold=0,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    class_weights=weights,
                    config=bad_cfg,
                    output_dir=out_dir,
                    model_factory=lambda: _TinyCnn(NUM_CLASSES),
                )

    def test_frozen_backbone_bn_invariance_stage1_head_train_and_stage2_trainability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            train_loader = DataLoader(_SyntheticTinyDataset(16, seed=11, pat_prefix="DEV_TR"), batch_size=8, shuffle=True)
            val_loader = DataLoader(_SyntheticTinyDataset(12, seed=12, pat_prefix="DEV_VA"), batch_size=6, shuffle=False)
            weights = [1.0] * NUM_CLASSES

            # 1) Direct unit verification of set_stage_train_mode (frozen vs unfrozen)
            m = _TinyCnn(NUM_CLASSES)
            set_backbone_trainable(m, trainable=False)
            set_stage_train_mode(m, backbone_trainable=False)
            self.assertFalse(m.features[1].training)        # BatchNorm2d stays in eval
            self.assertTrue(m.classifier[0].training)       # Head Dropout stays in train
            self.assertTrue(m.classifier[1].training)       # Head Linear stays in train
            self.assertFalse(m.features[0].weight.requires_grad)
            self.assertTrue(m.classifier[1].weight.requires_grad)

            rm_before = m.features[1].running_mean.clone()
            rv_before = m.features[1].running_var.clone()
            x_shift = torch.randn(8, 3, 16, 16) * 5.0 + 10.0
            _ = m(x_shift)
            self.assertTrue(torch.equal(rm_before, m.features[1].running_mean))
            self.assertTrue(torch.equal(rv_before, m.features[1].running_var))

            # Stage 2 puts backbone & BN back in training mode and unfreezes weights
            set_backbone_trainable(m, trainable=True)
            set_stage_train_mode(m, backbone_trainable=True)
            self.assertTrue(m.features[1].training)
            self.assertTrue(m.classifier[0].training)
            self.assertTrue(m.features[0].weight.requires_grad)

            # 2) Full frozen model training run: BN running stats & conv weights stay invariant,
            #    while classifier head weights genuinely update.
            init_model_holder: dict[str, _TinyCnn] = {}
            init_snap: dict[str, torch.Tensor] = {}

            def _make_tracked_model() -> _TinyCnn:
                inst = _TinyCnn(NUM_CLASSES)
                init_model_holder["m"] = inst
                init_snap["conv"] = inst.features[0].weight.detach().clone()
                init_snap["rm"] = inst.features[1].running_mean.detach().clone()
                init_snap["rv"] = inst.features[1].running_var.detach().clone()
                init_snap["head"] = inst.classifier[1].weight.detach().clone()
                return inst

            frozen_cfg = TrainingConfig(
                model_variant="efficientnet_b0_frozen",
                seed=42,
                stage1_epochs=2,
                stage2_epochs=0,
                early_stopping_patience=5,
                use_amp=False,
                require_gpu=False,
                pretrained=False,
            )
            train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=frozen_cfg,
                output_dir=out_dir,
                model_factory=_make_tracked_model,
            )
            trained = init_model_holder["m"]
            self.assertTrue(torch.equal(init_snap["conv"], trained.features[0].weight.detach()))
            self.assertTrue(torch.equal(init_snap["rm"], trained.features[1].running_mean.detach()))
            self.assertTrue(torch.equal(init_snap["rv"], trained.features[1].running_var.detach()))
            self.assertFalse(torch.equal(init_snap["head"], trained.classifier[1].weight.detach()))

            # 3) Stage 2 fine-tuned run DOES update backbone conv weights and BN stats
            ft_holder: dict[str, _TinyCnn] = {}
            ft_snap: dict[str, torch.Tensor] = {}

            def _make_ft_model() -> _TinyCnn:
                inst = _TinyCnn(NUM_CLASSES)
                ft_holder["m"] = inst
                ft_snap["conv"] = inst.features[0].weight.detach().clone()
                ft_snap["rm"] = inst.features[1].running_mean.detach().clone()
                return inst

            ft_cfg = TrainingConfig(
                model_variant="efficientnet_b0_finetuned",
                seed=42,
                stage1_epochs=1,
                stage2_epochs=2,
                early_stopping_patience=5,
                use_amp=False,
                require_gpu=False,
                pretrained=False,
            )
            train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=ft_cfg,
                output_dir=out_dir,
                model_factory=_make_ft_model,
            )
            ft_model = ft_holder["m"]
            self.assertFalse(torch.equal(ft_snap["conv"], ft_model.features[0].weight.detach()))
            self.assertFalse(torch.equal(ft_snap["rm"], ft_model.features[1].running_mean.detach()))

    def test_early_stopping_crash_recovery_and_missing_final_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            train_loader = DataLoader(_SyntheticTinyDataset(18, seed=21, pat_prefix="DEV_TR"), batch_size=6, shuffle=True)
            val_loader = DataLoader(_SyntheticTinyDataset(12, seed=22, pat_prefix="DEV_VA"), batch_size=6, shuffle=False)
            weights = [1.0] * NUM_CLASSES
            cfg = TrainingConfig(
                model_variant="efficientnet_b0_finetuned",
                seed=7,
                stage1_epochs=1,
                stage2_epochs=8,
                early_stopping_patience=1,
                use_amp=False,
                require_gpu=False,
                pretrained=False,
            )
            summary_initial = train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=cfg,
                output_dir=out_dir,
                model_factory=lambda: _TinyCnn(NUM_CLASSES),
            )
            fold_dir = out_dir / cfg.model_variant / "fold_0"
            best_bytes_before = (fold_dir / "best_checkpoint.pt").read_bytes()

            # Simulate exact crash window: last_checkpoint.pt saved completed=True & stopped_early=True,
            # while val_oof_logits.npz and fold_metrics.json were not yet written.
            ckpt = torch.load(fold_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
            ckpt["completed"] = True
            ckpt["stopped_early"] = True
            ckpt["epoch"] = 2  # strictly < total_epochs - 1 (8)
            torch.save(ckpt, fold_dir / "last_checkpoint.pt")
            (fold_dir / "val_oof_logits.npz").unlink()
            (fold_dir / "fold_metrics.json").unlink()

            epochs_executed: list[int] = []
            recovered = train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=cfg,
                output_dir=out_dir,
                model_factory=lambda: _TinyCnn(NUM_CLASSES),
                epoch_callback=lambda ep, _rec: epochs_executed.append(ep),
            )
            self.assertEqual(epochs_executed, [])
            self.assertTrue(recovered["resumed"])
            self.assertTrue(recovered["stopped_early"])
            self.assertTrue((fold_dir / "val_oof_logits.npz").is_file())
            self.assertTrue((fold_dir / "fold_metrics.json").is_file())
            self.assertEqual((fold_dir / "best_checkpoint.pt").read_bytes(), best_bytes_before)
            self.assertEqual(recovered["best_epoch"], summary_initial["best_epoch"])

            # Missing ONLY val_oof_logits.npz also regenerates cleanly without retraining
            (fold_dir / "val_oof_logits.npz").unlink()
            epochs_executed.clear()
            recovered2 = train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=cfg,
                output_dir=out_dir,
                model_factory=lambda: _TinyCnn(NUM_CLASSES),
                epoch_callback=lambda ep, _rec: epochs_executed.append(ep),
            )
            self.assertEqual(epochs_executed, [])
            self.assertTrue((fold_dir / "val_oof_logits.npz").is_file())
            self.assertEqual(recovered2["best_epoch"], summary_initial["best_epoch"])

    def test_inconsistent_artifact_state_and_fingerprint_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            train_loader = DataLoader(_SyntheticTinyDataset(12, seed=31, pat_prefix="DEV_TR"), batch_size=6, shuffle=True)
            val_loader = DataLoader(_SyntheticTinyDataset(12, seed=32, pat_prefix="DEV_VA"), batch_size=6, shuffle=False)
            weights = [1.0] * NUM_CLASSES
            manifest_hash = "a" * 64
            cfg = TrainingConfig(
                model_variant="efficientnet_b0_frozen",
                seed=42,
                stage1_epochs=1,
                stage2_epochs=0,
                use_amp=False,
                require_gpu=False,
                pretrained=False,
            )
            train_single_fold(
                fold=0,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=weights,
                config=cfg,
                output_dir=out_dir,
                model_factory=lambda: _TinyCnn(NUM_CLASSES),
                manifest_sha256=manifest_hash,
            )
            fold_dir = out_dir / cfg.model_variant / "fold_0"

            # Manifest SHA-256 mismatch rejected
            with self.assertRaisesRegex(ValueError, "Checkpoint config mismatch"):
                train_single_fold(
                    fold=0,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    class_weights=weights,
                    config=cfg,
                    output_dir=out_dir,
                    model_factory=lambda: _TinyCnn(NUM_CLASSES),
                    manifest_sha256="b" * 64,
                )

            # Class-weight mismatch rejected
            with self.assertRaisesRegex(ValueError, "Checkpoint config mismatch"):
                train_single_fold(
                    fold=0,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    class_weights=[2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    config=cfg,
                    output_dir=out_dir,
                    model_factory=lambda: _TinyCnn(NUM_CLASSES),
                    manifest_sha256=manifest_hash,
                )

            # Completed fold missing best_checkpoint.pt refuses silent overwrite
            best_backup = (fold_dir / "best_checkpoint.pt").read_bytes()
            (fold_dir / "best_checkpoint.pt").unlink()
            with self.assertRaisesRegex(RuntimeError, "best_checkpoint.pt is missing"):
                train_single_fold(
                    fold=0,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    class_weights=weights,
                    config=cfg,
                    output_dir=out_dir,
                    model_factory=lambda: _TinyCnn(NUM_CLASSES),
                    manifest_sha256=manifest_hash,
                )
            (fold_dir / "best_checkpoint.pt").write_bytes(best_backup)

            # Missing last_checkpoint.pt while valid artifacts exist refuses silent overwrite
            (fold_dir / "last_checkpoint.pt").unlink()
            with self.assertRaisesRegex(RuntimeError, "last_checkpoint.pt is missing"):
                train_single_fold(
                    fold=0,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    class_weights=weights,
                    config=cfg,
                    output_dir=out_dir,
                    model_factory=lambda: _TinyCnn(NUM_CLASSES),
                    manifest_sha256=manifest_hash,
                )

            # rebuild_cv_summary reflects completed fold 0 cleanly
            summary = rebuild_cv_summary(out_dir, cfg.model_variant, expected_num_folds=5, write=True)
            self.assertEqual(summary["folds_completed"], [0])
            self.assertEqual(summary["missing_folds"], [1, 2, 3, 4])
            self.assertFalse(summary["complete"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
