"""Read-only development score audit and independently approved A/B diagnostic."""
import argparse
import base64
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_native_prefix_verification as l

PINS = {
    "receipts/replay.json": "83971c2a2e1b60b870342f8bcf7bd42eebfbe97bd0f2e694ee052114f7f314f9",
    "receipts/resources.json": "8029577481c51e4f378e4761eb66a0118df5415a670d6a8375857a7c17a3d21b",
    "receipts/checkpoint.json": "5a40261949b400f2b12a0a8520b07bea017eae9d74777bcb2084ea746da28351",
    "replay-comparison/graphcodebert-code.comparison.json": "d16799d8fa72fe4afc8cbb9724a5c5b931e192f1f3a9f2a5e12840869dfd4648",
    "native-reference/reference.json": "bcf0dc7f65d79209686bf27421fefe6ad356b40af8e010d06d8709b6e8a8f5d8",
    "reviewed/inventory.json": "7fa3222be4873e0691ddc7ebe5d053943a8b3979796c258c7b409e3ddd82e10a",
    "reviewed/semantic.json": "fbb589e7de2f0c16c89eb375c054eaa98d77f2bbbb73f3a0434a231904269e8f",
}
BASE_SOURCE = "cda358de629b3f806aa9eaf2a71656a3a8aa173737c368cfb6e946ef7ba03b06"
WORKER = l.RUNTIME / "numerical_diagnostic_worker.py"
PATHS = ("historical", "platform", "repeat")


def comparison(actual, expected):
    if not actual or len(actual) != len(expected) or any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
        for group in (actual, expected) for v in group
    ):
        raise ValueError("invalid_diagnostic_probabilities")
    signed = [a - b for a, b in zip(actual, expected, strict=True)]
    absolute = sorted(map(abs, signed))
    p95_index = (len(absolute) - 1) * 0.95
    lower, upper = math.floor(p95_index), math.ceil(p95_index)
    return {
        "rows": len(signed), "mean_signed": statistics.fmean(signed),
        "negative": sum(v < 0 for v in signed), "positive": sum(v > 0 for v in signed),
        "equal": sum(v == 0 for v in signed), "mean_absolute": statistics.fmean(absolute),
        "median_absolute": statistics.median(absolute), "median_signed": statistics.median(signed),
        "p95_absolute": absolute[lower] + (p95_index-lower)*(absolute[upper]-absolute[lower]),
        "max_absolute": absolute[-1], "outside_tolerance": sum(v > l.TOLERANCE for v in absolute),
        "classification_disagreements": sum((a >= l.THRESHOLD) != (b >= l.THRESHOLD)
                                            for a, b in zip(actual, expected, strict=True)),
        "min_actual_threshold_margin": min(abs(v-l.THRESHOLD) for v in actual),
        "min_reference_threshold_margin": min(abs(v-l.THRESHOLD) for v in expected),
    }


def analyze(keys, actual, expected, lengths):
    report = comparison(actual, expected)
    for name, values in (
        ("by_batch", [i // 4 + 1 for i in range(len(actual))]),
        ("by_length", lengths),
        ("by_reference_probability_decile", [min(9, int(v * 10)) for v in expected]),
    ):
        groups = {}
        for index, value in enumerate(values):
            groups.setdefault(value, []).append(index)
        report[name] = {str(value): comparison([actual[i] for i in ix], [expected[i] for i in ix])
                        for value, ix in groups.items()}
    report["differences"] = [
        {"repo": repo, "commit_id": commit, "batch": i // 4 + 1, "input_tokens": lengths[i],
         "local_probability": a, "frozen_probability": b, "signed_difference": a-b,
         "absolute_difference": abs(a-b), "frozen_threshold_margin": abs(b-l.THRESHOLD),
         "local_threshold_margin": abs(a-l.THRESHOLD)}
        for i, ((repo, commit), a, b) in enumerate(zip(keys, actual, expected, strict=True))
    ]
    return report


def write_evidence(path, payload):
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        l.read_pinned(path, l.sha(raw), len(raw))
    else:
        with l.no_redirect(path).open("xb") as stream:
            stream.write(raw)
    return l.sha(raw)


def load_evidence(args):
    if l.source_digest() != BASE_SOURCE:
        raise ValueError("pinned_platform_source_changed")
    run = l.external(args.run_root)
    files = {name: l.read_pinned(run / name, digest, 32 * 1024**2) for name, digest in PINS.items()}
    evidence = {name: l.parse_json(raw) for name, raw in files.items()}
    registry = l.load_scientific_registry()
    item = registry.find("graphcodebert_code")
    validation = l.frozen_allocations(registry)["validation"]
    keys = sorted(validation)
    inv = l.load_operator_inventory(files["reviewed/inventory.json"],
        trusted_sha256=PINS["reviewed/inventory.json"], record=item, canonical_identities=keys)
    l.validate_semantic(files["reviewed/semantic.json"], inv)
    artifact = l.destination(args.root, item)
    checkpoint = l.verify_runtime_mount(artifact / "runtime", inv)
    replay = evidence["receipts/replay.json"]
    if (replay["status"] != "failed" or replay["result"]["numerical_acceptance"]
        or not replay["result"]["native_token_and_mask_parity"] or not replay["result"]["identity_and_order_verified"]
        or not l.resource_passed(evidence["receipts/resources.json"]["result"], replay["binding"]["resource_envelope"])):
        raise ValueError("unexpected_preserved_run_status")
    actual = l.ordered_probabilities(replay["result"]["candidate_predictions"], keys)
    pin, = (pin for pin in item.files if pin.destination == "development/validation_predictions.csv")
    with l.safe_open(artifact / pin.destination) as stream:
        frozen = stream.read(pin.size + 1)
    l.verify_predictions(frozen, pin, validation)
    expected = [float(row["probability_positive"]) for row in l.rows(frozen, {"probability_positive"})]
    transcript = evidence["native-reference/reference.json"]
    if ([tuple(key) for batch in transcript for key in batch["identities"]] != keys
        or len(transcript) != 81 or any(len(batch["identities"]) != (3 if i == 80 else 4)
                                      for i,batch in enumerate(transcript))):
        raise ValueError("unexpected_diagnostic_token_reference_order")
    ids = [seq for batch in transcript for seq in batch["pre_pad_ids"]]
    source = subprocess.check_output(["git", "show", f"{l.PINNED['transformers'][0]}:src/codejit_e12_transformer_replay.py"],
                                     cwd=l.ROOT)
    if l.sha(source) != l.REPLAY_SHA:
        raise ValueError("historical_replay_source_mismatch")
    policy = {
        "schema_version": 1, "scope": "development_validation_numerical_diagnostic",
        "candidate": item.candidate, "model_version": item.version, "image": l.IMAGE,
        "base_source_sha256": BASE_SOURCE,
        "diagnostic_sources": {path.name:l.sha(path.read_bytes()) for path in (Path(__file__),WORKER)},
        "evidence_sha256": PINS, "frozen_predictions_sha256": pin.sha256,
        "historical_replay_sha256": l.REPLAY_SHA, "runtime_sha256": dict(inv.runtime_sha256),
        "paths": list(PATHS), "rows": 323, "batch_size": 4, "precision": "cuda_fp16_autocast_fp32_softmax",
        "resource_envelope": replay["binding"]["resource_envelope"],
        "tolerance": l.TOLERANCE, "historical_threshold": l.THRESHOLD,
    }
    return policy, checkpoint, keys, actual, expected, transcript, ids, inv, validation, source


def execute(args, root, loaded):
    policy, checkpoint, keys, saved, expected, transcript, ids, inv, validation, source = loaded
    if l.parse_json(l.read_pinned(args.approval, args.approval_sha256, 65536)) != policy:
        raise ValueError("diagnostic_approval_binding_mismatch")
    if any((root / f"{name}.json").exists() for name in (*PATHS, "diagnostic-comparison", "failure")):
        raise ValueError("diagnostic_run_already_started")
    job = {"stage":"replay","candidate":inv.candidate,"model_version":inv.version,
           "runtime_sha256":inv.runtime_sha256,"inputs":[asdict(row) for row in inv.inputs],
           "device":l.DEVICE["local"],"sources":l.historical_sources(),"records":l.input_records(validation,inv),
           "token_reference_sha256":PINS["native-reference/reference.json"],
           "historical_source":base64.b64encode(source).decode(),
           "unpadded_id_sha256":[l.digest_json(seq) for seq in ids],
           "padded_batch_sha256":[l.digest_json({key:batch[key] for key in ("input_ids","attention_mask")})
                                   for batch in transcript]}
    mounts = tuple((path, "/phase/platform_worker.py" if target == "/phase/native_prefix_worker.py" else target)
                   for path,target in l.mounts_for(checkpoint)) + ((WORKER,"/phase/native_prefix_worker.py"),)
    output, hashes = {}, {}
    for name in PATHS:
        started = time.perf_counter()
        try:
            result = l.docker_worker(policy["image"],json.dumps({"path":name,"job":job}).encode(),mounts,
                                     timeout=policy["resource_envelope"]["timeout_seconds"])
            if result["path"]!=name or l.digest_json(result["predictions"])!=result["predictions_sha256"]:
                raise ValueError("worker_diagnostic_binding_mismatch")
            output[name]=l.ordered_probabilities(result["predictions"],keys)
            comparison(output[name],expected)
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
            write_evidence(root/"failure.json",{"path":name,"failure_type":type(exc).__name__,"completed_receipts":hashes})
            raise
        hashes[name]=write_evidence(root/f"{name}.json",{**result,"approval_sha256":args.approval_sha256,
            "elapsed_seconds":time.perf_counter()-started,"source_fingerprints":policy["diagnostic_sources"]})
    report={"receipts":hashes,"historical_vs_platform":comparison(output["historical"],output["platform"]),
            "platform_vs_repeat":comparison(output["platform"],output["repeat"]),
            "platform_vs_preserved_local":comparison(output["platform"],saved),
            "vs_frozen":{name:comparison(scores,expected) for name,scores in output.items()}}
    digest=write_evidence(root/"diagnostic-comparison.json",report)
    print(json.dumps({"comparison_sha256":digest,**report},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","execute"))
    for name in ("root","run-root","diagnostic-root"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--approval",type=Path)
    parser.add_argument("--approval-sha256")
    args=parser.parse_args()
    try:
        root=l.external(args.diagnostic_root)
        loaded=load_evidence(args)
        if args.mode=="execute":
            if args.approval is None or not l.hash_string(args.approval_sha256):
                raise ValueError("explicit_diagnostic_policy_approval_required")
            execute(args,root,loaded)
            return
        root.mkdir(exist_ok=True)
        policy,_,keys,actual,expected,_,ids,*_=loaded
        report=analyze(keys,actual,expected,list(map(len,ids)))
        audit_sha=write_evidence(root/"preserved-output-analysis.json",report)
        policy_sha=write_evidence(root/"diagnostic-policy.final-for-review.json",policy)
        print(json.dumps({"policy_sha256":policy_sha,"analysis_sha256":audit_sha,
                          "distribution":{k:v for k,v in report.items() if k not in {"differences","by_batch","by_length"}}},indent=2))
    except (ValueError,OSError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        parser.exit(2,f"Numerical diagnostic stopped ({type(exc).__name__}).\n")


if __name__=="__main__":
    main()
