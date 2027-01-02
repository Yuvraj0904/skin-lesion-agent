"""M4 v1 trust boundary. Authenticate the original T4 JSONL out of band.

A digest supplied by the reviewer pins the transcript, not the identity of its
producer. Only accept it after checking the original Colab output and source.
"""
import hashlib
import inspect
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ml import data_loading as data

SCHEMA = "dermaguard.m4.t4.v1"
VARIANTS = ("efficientnet_b0_frozen", "efficientnet_b0_finetuned")
KEYS = {(v, i) for v in VARIANTS for i in range(5)}
FILES = ("fold_config.json", "fold_metrics.json", "best_checkpoint.pt",
         "last_checkpoint.pt", "val_oof_logits.npz")
SIZES = (387, 386, 384, 388, 384)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-5, abs_tol=2e-6)


def unique(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, "Repeated evidence key")
        result[key] = value
    return result


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def events(raw):
    check(0 < len(raw) <= 2_000_000, "Invalid evidence size")
    rows = [json.loads(line, object_pairs_hook=unique,
                       parse_constant=lambda _: check(False, "Non-finite evidence"))
            for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    expected = (["runtime", "environment_comparison", "verified_inputs"] +
                ["preflight"] * 10 + ["identity"] + ["fold"] * 10 + ["summary"])
    check([row["event"] for row in rows] == expected, "Incomplete or unexpected T4 transcript")
    return rows


def indexed(rows):
    result = {}
    for row in rows:
        key = (row["variant"], row["fold"])
        check(type(key[1]) is int and key in KEYS and key not in result, "Invalid fold identity")
        result[key] = row
    check(result.keys() == KEYS, "Missing fold")
    return result


def validate_row(row, size):
    check(type(row["n"]) is int and row["n"] == size and row["batches"] == math.ceil(size/32)
          and row["last_batch"] == (size % 32 or 32), "Wrong validation batches")
    check(row["exact_logits"] is True and row["metrics_match"] is True
          and row["summary_rounding_exact"] is True and row["changed_top1"] == 0
          and row["changes"] == [] and row["different_values"] == 0
          and row["rms"] == row["max_abs"] == 0, "Replay did not reproduce predictions")
    check(row["autocast"] is True and row["gradients"] is False
          and row["model_output"] == row["autocast_dtype"] == "torch.float16"
          and row["loss_output"] == row["cuda_saved_loss_dtype"] == row["cpu_loss_dtype"]
          == "torch.float32", "Unexpected replay precision")
    losses = row["losses"]
    check(set(losses) == {"selection", "final_summary", "saved_oof", "cuda_replay",
                          "cpu32_saved", "cuda_amp_saved", "replay_oof"}
          and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in losses.values()),
          "Invalid loss evidence")
    s, f, z = (losses[k] for k in ("selection", "final_summary", "saved_oof"))
    cuda, replay = losses["cuda_amp_saved"], losses["cuda_replay"]
    check(s == cuda == replay and round(replay, 6) == f, "CUDA loss or summary mismatch")
    check(z == losses["replay_oof"] and close(z, losses["cpu32_saved"]), "Reconstruction mismatch")
    expected = dict(saved_vs_selection=close(z,s), saved_vs_summary=close(z,f),
                    cpu_vs_saved=close(losses["cpu32_saved"],z), cuda_saved_vs_saved=close(cuda,z),
                    cuda_saved_vs_selection=close(cuda,s), cuda_saved_vs_summary=close(cuda,f),
                    replay_vs_selection=close(replay,s), replay_vs_summary=close(replay,f),
                    replay_vs_reconstructed=close(replay,z))
    check(all(type(v) is bool for v in row["strict"].values()), "Invalid strict comparison flags")
    check(row["strict"] == expected and row["delta_from_saved"] == {k:x-z for k,x in losses.items()},
          "Inconsistent loss diagnostics")
    status = "exact_logits_and_consistent_losses" if all(expected.values()) else "unresolved"
    check(row["status"] == status, "Inconsistent original diagnostic status")


@dataclass(frozen=True)
class Evidence:
    raw: bytes
    approved_sha256: str

    def validate(self):
        check(digest(self.approved_sha256) and hashlib.sha256(self.raw).hexdigest() == self.approved_sha256,
              "Original transcript SHA-256 pin required")
        rows = events(self.raw)
        env, inputs, summary = rows[0], rows[2], rows[-1]
        check("T4" in env["gpu"] and env["capability"] == [7,5] and env["cudnn_deterministic"] is True
              and env["cudnn_benchmark"] is False and env["autocast_dtype"] == "torch.float16"
              and all(env[k] for k in ("torch","torchvision","cuda_build","cudnn","numpy")),
              "Unexpected T4 environment")
        sources = env["sources"]
        check(all(digest(x) for x in sources.values()) and
              {"ml/train_efficientnet.py","ml/data_loading.py","ml/artifacts.py","validation_function"}
              <= sources.keys(), "Missing diagnostic source hashes")
        from ml import train_efficientnet as trainer
        function = inspect.getsource(trainer._evaluate_loader).encode()
        check(sources["validation_function"] == hashlib.sha256(function).hexdigest(),
              "Validation source differs from T4 replay")
        check(rows[1]["original_environment_verified"] is False, "Unexpected historical identity claim")
        identity = rows[13]
        count = identity["prior_hashes_matched"]
        check(type(count) is int and 0 <= count <= 50 and identity["all_independently_pinned"] is (count == 50),
              "Invalid prior hash count")
        check(inputs["manifests"] == data.EXPECTED_MANIFEST_SHA256
              and inputs["dataset"] == data.EXPECTED_DATASET_SHA256 and inputs["dev_counts"] == list(SIZES),
              "Wrong diagnostic inputs")
        pre, folds = indexed(rows[3:13]), indexed(rows[14:24])
        check(list(pre) == list(folds), "Inconsistent run order")
        for (v,i), row in folds.items():
            p = pre[v,i]
            check("T4" in p["original_device"]["gpu_name"] and p["original_device"]["cuda_available"] is True,
                  "Original device metadata mismatch")
            check(p["completed"] is True and re.fullmatch("[0-9a-f]{16}",p["fingerprint"])
                  and set(p["hashes"]) == {f"{v}/fold_{i}/{n}" for n in FILES}
                  and all(digest(x) for x in p["hashes"].values()), "Invalid preflight evidence")
            validate_row(row,SIZES[i])
        unresolved = [tuple(x) for x in summary["unresolved"]]
        check(summary["folds"] == 10 and summary["images"] == 2*sum(SIZES)
              and summary["changed_top1"] == 0 and summary["failed"] == []
              and summary["hashes_unchanged"] is True
              and unresolved == [k for k,row in folds.items() if row["status"] == "unresolved"],
              "Inconsistent diagnostic summary")
        return pre, folds

    def verify_sources(self, source_root):
        """Compare historical diagnostic modules to the reviewed source snapshot."""
        self.validate()
        sources = events(self.raw)[0]["sources"]
        for name in ("ml/train_efficientnet.py", "ml/data_loading.py", "ml/artifacts.py"):
            check(data.sha256_file(Path(source_root)/name) == sources[name],
                  f"T4 source hash mismatch: {name}")

    def verify_files(self, folder, variant, index):
        pre, _ = self.validate()
        hashes = {n:data.sha256_file(Path(folder)/n) for n in FILES}
        check({f"{variant}/fold_{index}/{k}":v for k,v in hashes.items()} == pre[variant,index]["hashes"],
              "Artifact hash differs from T4 preflight")
        return hashes

    def bind(self, hashes, variant, index, fingerprint, selection, summary, loss, cpu):
        pre, folds = self.validate()
        key = (variant,index)
        row, source = folds[key], pre[key]
        check(source["fingerprint"] == fingerprint, "Evidence fingerprint mismatch")
        values = row["losses"]
        check(values["selection"] == selection and values["final_summary"] == summary
              and close(values["saved_oof"],loss) and close(cpu,loss)
              and close(cpu,values["cpu32_saved"]), "Current losses differ from evidence")
        return dict(schema=SCHEMA, transcript_sha256=self.approved_sha256, hashes=hashes,
                    historical_selection=selection, historical_cuda_final=summary,
                    reconstructed_weighted=loss, cpu_float32=cpu, replay=values,
                    original_strict=row["strict"], cross_precision=not (close(loss,selection) and close(loss,summary)))
