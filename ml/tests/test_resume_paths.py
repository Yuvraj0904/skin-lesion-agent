"""CPU-only reproduction of a changed artifact root and interrupted fold."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from ml.tests.test_m3_training_resume import _SyntheticTinyDataset, _TinyCnn
from ml.train_efficientnet import TrainingConfig, train_single_fold


def test_fold_two_root_and_history_recovery(tmp_path):
    cfg = TrainingConfig(model_variant="efficientnet_b0_finetuned", stage1_epochs=2,
                         stage2_epochs=1, require_gpu=False, use_amp=False, pretrained=False)
    train = torch.utils.data.DataLoader(_SyntheticTinyDataset(6, 1, "TR"), batch_size=6)
    val = torch.utils.data.DataLoader(_SyntheticTinyDataset(6, 2, "VA"), batch_size=6)

    def run(root, callback):
        return train_single_fold(fold=2, train_loader=train, val_loader=val,
                                 class_weights=[1.] * 6, config=cfg, output_dir=root,
                                 model_factory=_TinyCnn, epoch_callback=callback)

    def interrupt(epoch, record):
        if epoch == 1:
            raise KeyboardInterrupt

    original = tmp_path / "original"
    with pytest.raises(KeyboardInterrupt):
        run(original, interrupt)
    folder = original / cfg.model_variant / "fold_2"
    last = folder / "last_checkpoint.pt"
    saved = last.read_bytes()
    seen = []
    run(tmp_path / "different", lambda epoch, rec: seen.append((epoch, rec["stage"])))
    assert seen[:2] == [(0, 1), (1, 1)]
    assert last.read_bytes() == saved
    seen.clear()
    run(original, lambda epoch, rec: seen.append((epoch, rec["stage"])))
    assert seen == [(2, 2)]

    # A partial directory with history alone must never silently restart.
    partial = tmp_path / "partial"
    dest = partial / cfg.model_variant / "fold_2"
    dest.mkdir(parents=True)
    history = dest / "history.json"
    history.write_text(json.dumps({"fold": 2, "epochs": [{"epoch": 1}]}))
    with pytest.raises(RuntimeError, match="last_checkpoint"):
        run(partial, lambda *_: None)
    assert json.loads(history.read_text())["epochs"] == [{"epoch": 1}]
