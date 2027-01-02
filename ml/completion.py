"""Single M4 run, local staging only. No activation or frozen evaluation."""
import json
import os
import re
import tempfile
from pathlib import Path

from ml import artifacts, data_loading as data, evaluate, export, release_checks
from ml.evidence import Evidence, SCHEMA, events, check, digest


def inventory(folder):
    return {f.relative_to(folder).as_posix(): data.sha256_file(f)
            for f in sorted(folder.rglob("*")) if f.is_file()}


def publish(staging, dest):
    check(not dest.exists(), "Output exists. Choose a new version.")
    (staging / "checksums.json").write_text(json.dumps(inventory(staging), indent=2), encoding="utf8")
    os.rename(staging, dest)


def run(root, dataset, transcript, trusted_digest, output, version, *, approval=None):
    """Resume a verified evaluation by digest. Only export after explicit approval."""
    root, dataset, output = map(Path, (root, dataset, output))
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version), "Invalid version")
    check(not any(output.resolve().is_relative_to(p.resolve()) for p in (root,dataset,artifacts.REPORTS)),
          "Output cannot be inside a source directory")
    evidence = Evidence(Path(transcript).read_bytes(), trusted_digest)
    print("Checking pinned T4 transcript and development manifests", flush=True)
    pre, rows = evidence.validate()
    artifacts.development()
    output.mkdir(parents=True, exist_ok=True)
    evaluation = output / (version + "-evaluation")
    report_file = evaluation / "evaluation.json"
    release = output / (version + "-verified")
    if not evaluation.exists():
        check(approval is None, "Review the completed evaluation before authorizing export")
        print("Evaluating ten folds and 2,000 patient bootstrap replicates", flush=True)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            staged = Path(temp) / "evaluation"
            report = evaluate.evaluate(root, evidence=evidence)
            report["integrity"]["diagnostic_sources"] = events(evidence.raw)[0]["sources"]
            evaluate.write_report(report, staged)
            (staged / "evidence.jsonl").write_bytes(evidence.raw)
            publish(staged, evaluation)
    else:
        print("Checking existing evaluation", flush=True)
        saved = json.loads((evaluation / "checksums.json").read_text())
        actual = inventory(evaluation)
        actual.pop("checksums.json")
        check(saved == actual, "Evaluation output changed")
        report = json.loads(report_file.read_text(encoding="utf8"))
    check(data.sha256_file(evaluation / "evidence.jsonl") == trusted_digest,
          "Archived transcript changed")
    check(report["integrity"]["schema"] == SCHEMA and
          report["integrity"]["transcript_sha256"] == trusted_digest, "Evaluation evidence mismatch")
    for (variant,i), item in pre.items():
        record = report["integrity"]["folds"][variant][i]
        folder = root / variant / f"fold_{i}"
        check(record["schema"] == SCHEMA and record["transcript_sha256"] == trusted_digest
              and record["replay"] == rows[variant,i]["losses"] and
              record["hashes"] == {k.split("/")[-1]:v for k,v in item["hashes"].items()} and
              all(data.sha256_file(folder / n) == h for n,h in record["hashes"].items()),
              "Evaluation or source binding changed")
    candidate = release_checks.review_candidate(report)
    report_hash = data.sha256_file(report_file)
    print("Review candidate", candidate, "evaluation SHA-256", report_hash, flush=True)
    if approval is None:
        print("Stopped before export. Review the evaluation and authorize its exact digest.", flush=True)
        return evaluation
    check(digest(approval) and approval == report_hash, "Export approval digest mismatch")
    check(not release.exists(), "Release already exists. Preserve it and use a new version.")
    data.verify_dataset_files(dataset)
    print("Exporting approved research candidate to temporary storage", flush=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / "release"
        staged.mkdir()
        bundle = staged / "bundle"
        pin = export.export(root, report_file, bundle, version, evidence=evidence,
                            approved_report_sha256=approval)
        print("Checking ONNX signatures, parity and Grad-CAM on development inputs", flush=True)
        parity = release_checks.parity(root, report_file, bundle, pin, dataset, evidence=evidence, dataset_verified=True)
        check(data.sha256_file(report_file) == approval, "Evaluation changed during export")
        result = dict(schema=SCHEMA, candidate=candidate, version=version, evaluation_sha256=approval,
                      evidence_sha256=trusted_digest, metadata_sha256=pin, parity=parity,
                      calibration="raw only", deployment="inactive", frozen_test="closed",
                      limitations=report["limitations"])
        (staged / "verification.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
        (staged / "README.md").write_text(
            "# Research bundle\n\nDevelopment only. No clinical diagnostic or localization use. "
            "Activation requires separate review. Scores use raw mean logits without calibration.\n"
            f"Evaluation SHA-256 {approval}\nMetadata SHA-256 {pin}\n"
            "See verification.json for parity and attribution evidence.\n", encoding="utf8")
        publish(staged, release)
    print("Verified research bundle", release, "metadata SHA-256", pin, flush=True)
    return release
