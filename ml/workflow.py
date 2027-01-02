"""Read M3 progress, capture a verified local snapshot and run development M4 only."""
import argparse
import json
import os
import pickletools
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from ml.data_loading import sha256_file

VARIANTS = ("efficientnet_b0_frozen", "efficientnet_b0_finetuned")
REQUIRED = ("fold_config.json", "fold_metrics.json", "val_oof_logits.npz", "best_checkpoint.pt")
LOCAL = Path(__file__).resolve().parents[1] / "artifacts" / "workflow"


def checkpoint_progress(path):
    """Inspect M3's leading scalar fields without executing pickle or reading tensor storage."""
    with zipfile.ZipFile(path) as archive:
        member, = [i for i in archive.infolist() if i.filename.endswith("/data.pkl")]
        if member.file_size > 8 * 1024 * 1024:
            raise ValueError("Unexpected checkpoint metadata size")
        fields = {}
        key = None
        for op, value, _ in pickletools.genops(archive.read(member)):
            if op.name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
                continue
            if value == "model_state_dict":
                break
            if key and type(value) is int:
                fields[key] = value
            key = value if value in ("epoch", "fold") else None
        return fields["fold"], fields["epoch"] + 1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fold_status(folder, variant, index):
    limit = 6 if variant == VARIANTS[0] else 30
    if not folder.is_dir():
        return False, "waiting"
    try:
        summary = folder / "fold_metrics.json"
        if summary.is_file():
            m = read_json(summary)
            count = m["epochs_completed"]
            if (m["model_variant"] != variant or m["fold"] != index or type(count) is not int
                    or not 0 <= m["best_epoch"] < count <= limit
                    or not (count == limit or (limit == 30 and m["stopped_early"] is True
                            and count == max(6, m["best_epoch"] + 1) + 8))):
                return False, "inconsistent summary"
            missing = [n for n in REQUIRED if not (folder / n).is_file() or not (folder / n).stat().st_size]
            if missing:
                return False, f"epoch {count}, awaiting {', '.join(missing)}"
            cfg = read_json(folder / "fold_config.json")
            if cfg["fold"] != index or cfg["config_fingerprint"] != m["config_fingerprint"]:
                return False, "config mismatch"
            return True, f"complete at epoch {count}/{limit}"
        history = folder / "history.json"
        if history.is_file():
            h = read_json(history)
            if h["fold"] != index:
                return False, "history mismatch"
            if h["epochs"]:
                return False, f"epoch {h['epochs'][-1]['epoch'] + 1}/{limit} (history)"
        for name in ("last_checkpoint.pt", "best_checkpoint.pt"):
            if (folder / name).is_file():
                fold, epoch = checkpoint_progress(folder / name)
                if fold != index:
                    return False, "checkpoint mismatch"
                return False, f"epoch {epoch}/{limit} ({name})"
        return False, "awaiting first epoch"
    except (OSError, ValueError, TypeError, KeyError, IndexError, zipfile.BadZipFile, EOFError) as exc:
        return False, f"unreadable or syncing ({type(exc).__name__})"


def progress(root):
    total = 0
    for variant in VARIANTS:
        remaining = []
        for i in range(5):
            done, description = fold_status(root / variant / f"fold_{i}", variant, i)
            print(f"{variant} fold {i}: {description}")
            total += done
            if not done:
                remaining.append(i)
        print(f"  {5-len(remaining)}/5 complete; remaining folds {remaining}")
    print(f"Training {'complete' if total == 10 else 'pending'}: {total}/10 persisted, "
          f"{10-total} remaining. Verification {'next' if total == 10 else 'pending'}.")
    return total == 10


def inventory(root):
    files = {}
    baseline = root / "majority_baseline_cv.json"
    if baseline.is_file():
        files[baseline.name] = sha256_file(baseline)
    for variant in VARIANTS:
        directory = root / variant
        paths = [directory / "cv_summary.json"]
        for i in range(5):
            fold = directory / f"fold_{i}"
            paths.extend(fold / n for n in (*REQUIRED, "history.json", "last_checkpoint.pt"))
        for path in paths:
            if path.name in REQUIRED or path.is_file():
                files[path.relative_to(root).as_posix()] = sha256_file(path)
    return files


def evaluate_snapshot(source, local=LOCAL):
    """Write new directories only. Publish a completion pointer after all checks pass."""
    from ml import evaluate

    if source.resolve().is_relative_to(local.resolve()) or local.resolve().is_relative_to(source.resolve()):
        raise ValueError("Drive and local workspace overlap")
    print("Checking Drive SHA-256 inventory ...")
    hashes = inventory(source)
    code = {n: sha256_file(Path(__file__).with_name(n + ".py"))
            for n in ("workflow", "evaluate", "artifacts", "evidence", "train_efficientnet", "data_loading")}
    local.mkdir(parents=True, exist_ok=True)
    latest = local / "latest.json"
    if latest.exists():
        previous = read_json(latest)
        run = (local / previous["run"]).resolve()
        if (run.parent == local.resolve() and previous["files"] == hashes and previous["code"] == code
                and all((run / "m3_full_cv" / k).is_file() and sha256_file(run / "m3_full_cv" / k) == v
                        for k, v in hashes.items())
                and all((run / "m4" / k).is_file() and sha256_file(run / "m4" / k) == v
                        for k, v in previous["reports"].items())):
            evaluate.development()
            print(f"Already evaluated. Review {run / 'm4' / 'README.md'}")
            return run
    run = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=local))
    snapshot = run / "m3_full_cv"
    for name, expected in hashes.items():
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with (source / name).open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if sha256_file(target) != expected:
            raise ValueError(f"Transfer mismatch for {name}")
    if inventory(source) != hashes:
        raise ValueError("Drive contents changed during copy. Wait for synchronization and rerun.")
    print(f"Verified {len(hashes)} copies. Running strict M4 development evaluation ...")
    report = evaluate.evaluate(snapshot)
    for variant in VARIANTS:
        for i, digests in enumerate(report["artifacts"][variant]):
            if any(hashes[f"{variant}/fold_{i}/{k}"] != v for k, v in digests.items()):
                raise ValueError("Evaluation inputs changed")
    output = run / "m4"
    evaluate.write_report(report, output)
    index = dict(run=run.name, files=hashes, code=code,
                 reports={p.name: sha256_file(p) for p in output.iterdir()})
    record = json.dumps(index, indent=2)
    (run / "verified.json").write_text(record, encoding="utf8")
    pointer = run / "pointer.tmp"
    pointer.write_text(record, encoding="utf8")
    os.replace(pointer, latest)
    print(f"M4 development evaluation complete. Review {output / 'README.md'}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), args.source)
        complete = progress(args.source)
        if args.status:
            return 10
        if complete:
            evaluate_snapshot(args.source)
            return 0
        if args.once:
            return 10
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
