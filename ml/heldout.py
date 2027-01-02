"""One authorized evaluation of dg-v1. Only aggregate results leave the runtime."""
import csv
from contextlib import ExitStack
import hashlib
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from ml import data_loading as data, runtime
from ml.evaluate import bootstrap, matrix_svg, scores
from ml.verified_bundle import VERSION, EVALUATION, METADATA, ARCHIVE, require, stage

AUTHORIZATION = f"AUTHORIZE FROZEN TEST {VERSION} {METADATA}"


def locked_partition(reports):
    data.verify_m2_manifests(reports)
    with (Path(reports)/"split_manifest.csv").open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    require(len(rows)==2269 and all(row["outer_split"] in {"dev","test"} for row in rows),
            "Unexpected partition")
    dev = [r for r in rows if r["outer_split"]=="dev"]
    heldout = [r for r in rows if r["outer_split"]=="test"]
    require(len(dev)==1929 and len(heldout)==340, "Unexpected split counts")
    for field in ("img_id","patient_id","composite_lesion_key","original_file_sha256","decoded_rgb_sha256"):
        left, right = ({r[field] for r in group} for group in (dev,heldout))
        require("" not in left|right and left.isdisjoint(right), "Partition leakage: "+field)
        if field in ("img_id","original_file_sha256","decoded_rgb_sha256"):
            require(len(left|right)==len(rows), "Duplicate image identity")
    require(all(r["diagnostic"] in data.CLASS_TO_INDEX for r in heldout), "Unexpected class")
    require(len({r["source_location"] for r in rows}) == len(rows), "Duplicate source locations")
    require(all(not r["dev_fold"].strip() and r["assigned_split"]=="test" for r in heldout),
            "Unexpected held-out assignments")
    return heldout


def aggregate(labels, logits, patients, repeats=2000):
    y = np.asarray(labels, dtype=np.int64)
    z = np.asarray(logits,dtype=np.float64)
    require(z.shape==(len(y),6) and np.isfinite(z).all() and len(y)==len(patients), "Invalid predictions")
    logp = log_softmax(z, axis=1)
    require(repeats > 0 and len(y) > 0, "Empty evaluation")
    metrics = scores(y,logp,detailed=True)
    groups = np.asarray(patients)
    for i, name in enumerate(data.EXPECTED_CLASSES):
        row = metrics["per_class"][name]
        row["patients"] = len(set(groups[y==i]))
        if not row["support"]:
            row.update(recall=None, f1=None)
    metrics["patient_ci95"] = bootstrap(y,logp,groups,repeats,seed=42)
    confidence = np.exp(logp).max(axis=1)
    correct = z.argmax(1)==y
    bins = np.minimum(14,(confidence*15).astype(int))
    metrics["reliability_bins"] = [
        dict(bin=i,count=int(mask.sum()),mean_score=float(confidence[mask].mean()),
             accuracy=float(correct[mask].mean()))
        for i in range(15) if (mask := bins==i).any()]
    cm = np.array(metrics["confusion_matrix"])
    errors = [dict(actual=data.EXPECTED_CLASSES[i],predicted=data.EXPECTED_CLASSES[j],count=int(cm[i,j]))
              for i,j in zip(*np.nonzero(cm)) if i!=j]
    errors.sort(key=lambda x:-x["count"])
    return dict(metrics=metrics,errors=errors,images=len(y),patients=len(set(groups)),
                classes=list(data.EXPECTED_CLASSES),bootstrap_repeats=repeats,bootstrap_seed=42,
                ties=int(np.sum((z==z.max(axis=1,keepdims=True)).sum(axis=1)>1)))


def evaluate_locked(authorization, archive, reports, dataset, output):
    # This must be the first operation, before any file or partition access.
    require(authorization == AUTHORIZATION, "Explicit frozen-test authorization required")
    output = Path(output)
    require(not output.exists(), "Preserve the existing report. Do not repeat the frozen run.")
    require(not any(output.resolve().is_relative_to(Path(p).resolve()) for p in (reports,dataset)),
            "Output must be outside the sources")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        import resource  # Linux Colab reports ru_maxrss in KiB
        start = time.perf_counter()
        predictor = stage(archive, root/"staging")
        data.verify_dataset_files(Path(dataset))
        rows = locked_partition(reports)
        labels, patients, logits, latencies = [], [], [], []
        cpu = time.process_time()
        with zipfile.ZipFile(root/"result.zip","w",compression=zipfile.ZIP_DEFLATED) as package:
            with ExitStack() as stack:
                sources = {}
                for index, row in enumerate(rows):
                    name, member = row["source_location"].split("::",1)
                    require(name in data.EXPECTED_DATASET_SHA256 and name.endswith(".zip"),"Unexpected archive")
                    if name not in sources:
                        sources[name] = stack.enter_context(zipfile.ZipFile(Path(dataset)/name))
                    z = sources[name]
                    require(z.getinfo(member).file_size <= data.MAX_UNCOMPRESSED_IMAGE_BYTES,"Oversize input")
                    raw = z.read(member)
                    require(hashlib.sha256(raw).hexdigest()==row["original_file_sha256"],"Image hash mismatch")
                    t = time.perf_counter()
                    x = runtime.preprocess(raw)
                    prediction = runtime.predict_logits(predictor.models,x)
                    latencies.append((time.perf_counter()-t)*1000)
                    logits.append(prediction)
                    labels.append(data.CLASS_TO_INDEX[row["diagnostic"]])
                    patients.append(row["patient_id"])
                    if (index+1)%50==0:
                        print("Completed",index+1,"of",len(rows),flush=True)
            elapsed = time.process_time()-cpu
            result = aggregate(labels,logits,patients)
            import platform
            import onnxruntime
            result.update(partition="frozen test",version=VERSION,metadata_sha256=METADATA,
                          evaluation_sha256=EVALUATION,archive_sha256=ARCHIVE,
                          manifests=data.EXPECTED_MANIFEST_SHA256,calibration="raw only",
                          runtime=dict(provider="CPUExecutionProvider",threads_per_session=1,
                                       python=platform.python_version(),onnxruntime=onnxruntime.__version__,
                                       platform=platform.platform(),logical_cpus=os.cpu_count(),
                                       latency_ms=dict(mean=float(np.mean(latencies)),
                                                       p50=float(np.percentile(latencies,50)),
                                                       p95=float(np.percentile(latencies,95))),
                                       cpu_seconds=elapsed,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                       total_seconds=time.perf_counter()-start,
                                       timing_scope="preprocessing and five-member inference, excluding I/O and CAM"),
                          limitations=["Single-region smartphone dataset with uneven class and phototype coverage.",
                                       "Small melanoma and SCC support can make class estimates unstable.",
                                       "Calibration describes raw scores only. No threshold was tuned.",
                                       "Patient-level resampling preserves within-patient clustering.",
                                       "Research only. No clinical diagnosis or localization validity.",
                                       "Development OOF estimates came from individual held-out members."])
            package.writestr("heldout.json",json.dumps(result,indent=2,allow_nan=False))
            package.writestr("confusion.svg",matrix_svg("dg-v1 frozen test",result["metrics"]["confusion_matrix"]))
            package.writestr("README.md","# dg-v1 independent held-out evaluation\n\n"
                             "Aggregate results only. Rows are true classes and columns are predictions. "
                             "See heldout.json for patient intervals, calibration, errors and resources. "
                             "No model revision or selection is permitted from these results.\n")
        os.rename(root/"result.zip",output)
    return output
