"""Read-only dg-v1 identity checks and isolated, atomic staging."""
import hashlib
import json
import math
import os
import stat
import tempfile
import zipfile
from pathlib import Path

from ml import runtime

VERSION = "dg-v1"
METADATA = "2056833771a5527f4a59e539980c37cb70f37910eaff3f151acf315219626690"
EVALUATION = "4bcdad05f2378ff755af4ea1aa16975c2e54ceacc7f58fe52f3cb5fb514c209e"
ARCHIVE = "5b6b1124a219173c289f9733ae82fdbafae405792ff507bce91d461cef53d7d1"
MEMBERS = tuple(f"bundle/fold_{i}.onnx" for i in range(5))
FILES = (*MEMBERS, "bundle/metadata.json", "verification.json", "README.md")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_payload(payload):
    checks = json.loads(payload["checksums.json"])
    require(set(checks) == set(FILES), "Checksum inventory mismatch")
    for name in FILES:
        require(hashlib.sha256(payload[name]).hexdigest() == checks[name], f"Checksum mismatch: {name}")
    require(checks["bundle/metadata.json"] == METADATA, "Incorrect metadata pin")
    meta = json.loads(payload["bundle/metadata.json"])
    record = json.loads(payload["verification.json"])
    require(all(meta[k] == v for k,v in runtime.CONTRACT.items()) and
            meta["version"] == record["version"] == VERSION and
            meta["variant"] == record["candidate"] == "efficientnet_b0_finetuned" and
            meta["report_sha256"] == record["evaluation_sha256"] == EVALUATION and
            meta["evidence_sha256"] == record["evidence_sha256"] and
            record["metadata_sha256"] == METADATA and meta["temperature"] is None and
            record["calibration"] == "raw only" and record["deployment"] == "inactive" and
            record["frozen_test"] == "closed", "Release linkage or locked policy mismatch")
    require(len(meta["members"]) == 5, "Expected five members")
    for i, member in enumerate(meta["members"]):
        require(member["fold"] == i and member["sha256"] == checks[MEMBERS[i]], "Member mismatch")
    parity = record["parity"]
    require(parity["probes"] == 30 and len(parity["max_logit_errors"]) == 5 and
            all(math.isfinite(x) and x >= 0 for x in parity["max_logit_errors"]) and
            parity["attribution"]["signed_gradient_checks"] == 150 and
            parity["attribution"]["visible"] + parity["attribution"]["omitted"] == 30,
            "Incomplete development verification")
    return record


def stage(archive, destination):
    """Only extract known regular files. Existing staging directories are never overwritten."""
    archive, destination = Path(archive), Path(destination)
    require(runtime.data.sha256_file(archive) == ARCHIVE, "Unexpected archive digest")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and set(names) == {*FILES, "checksums.json", "bundle/"},
                "Unexpected archive entries")
        for entry in z.infolist():
            require(not stat.S_ISLNK(entry.external_attr >> 16) and entry.file_size <= 32*1024**2,
                    "Invalid entry type or size")
        payload = {name:z.read(name) for name in (*FILES,"checksums.json")}
    verify_payload(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        require(not destination.is_symlink() and all(
            (destination/name).is_file() and (destination/name).resolve().is_relative_to(destination.resolve())
            and (destination/name).read_bytes() == blob for name,blob in payload.items()),
            "Staged files differ. Use an empty destination.")
    else:
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            folder = Path(temp)/"staging"
            (folder/"bundle").mkdir(parents=True)
            for name, blob in payload.items():
                (folder/name).write_bytes(blob)
            require(not destination.exists(), "Destination already exists")
            os.rename(folder,destination)
    predictor = runtime.Predictor(destination/"bundle", METADATA)
    require(all([v.name for v in session.get_outputs()] == ["logits","cam"] and
                session.get_providers() == ["CPUExecutionProvider"] for session in predictor.models),
            "Missing signed maps or unexpected provider")
    return predictor
