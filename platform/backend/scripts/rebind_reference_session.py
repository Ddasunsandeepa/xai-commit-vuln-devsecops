"""Reissue reference-only controls after independent capture verification."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import prepare_candidate_replay_v2 as host
from rotate_candidate_session import review_capture

r = host.replay
POLICY = "execution-policy.final-for-approval.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "root", "bundle"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("bundle-sha256", "k1", "k2", "k3", "gpu-uuid"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    base = host.l.external(args.base)
    previous = base / "graphcodebert_message/replay-v2/session3"
    _, old = r.load_approval(previous / POLICY,
                             "4c702e8d95018470343b5196a0c4b86ba99c29736cda18d54d53463caeeb8163", previous)
    pins = dict(zip(r.EVIDENCE, (args.k1, args.k2, args.k3), strict=True))
    capture = review_capture(args.bundle, args.bundle_sha256, pins, old, args.gpu_uuid)
    matrix = base / "session3-reference-readiness.json"
    rows = r.parse(host.l.read_pinned(matrix, "52b8a66bec16f2e1c410ce762ce9b9fea79c30750dd3fef61b7ead6921058ccf",
                                      65536))
    prepared = []
    for row in rows:
        candidate = row["candidate"]
        folder = base / candidate / "reference-v2"
        original, _ = r.load_approval(folder / "session3" / POLICY, row["policy_sha256"], previous)
        archive = folder / (candidate + "-tokenizer_reference_only.zip")
        manifest = r.verify_archive(archive, original)
        _, _, runtime, frozen = host.authority(args.root, candidate)
        r.require(original["scope"] == r.REFERENCE and original["candidate"] == candidate
                  and original["archive_sha256"] == row["archive_sha256"]
                  and runtime == manifest["runtime_sha256"] and runtime["runtime/model.safetensors"] == row["checkpoint_sha256"]
                  and frozen.sha256 == manifest["host_only_pins"]["frozen_validation_predictions_sha256"]
                  and r.file_sha(folder / "semantic-review-evidence.json") == row["semantic_sha256"]
                  == manifest["host_only_pins"]["semantic_evidence_sha256"], "reference_binding_mismatch")
        policy = r.policy_template(manifest, row["archive_sha256"], original["manifest_sha256"])
        policy.update(gpu_uuid=args.gpu_uuid, environment_sha256=pins,
                      review_reference=f"{candidate} tokenizer_reference_only session 4 capture {args.bundle_sha256}")
        r.validate_bindings(policy, manifest)
        files = {POLICY: r.canonical(policy), **{k: capture[k] for k in r.EVIDENCE}}
        for name, key in ((Path(r.__file__).name, "orchestration_sha256"), (r.SHARED, "shared_runner_sha256"),
                          (r.PROBE, "environment_probe_sha256")):
            files[name] = (r.HERE / name).read_bytes()
            r.require(r.sha(files[name]) == policy[key], "source_changed")
        prepared.append((folder / "session4", row, files))
    result = []
    for output, row, files in prepared:
        output.mkdir()
        for name, raw in {**files, "review-index.json": capture["review-index.json"]}.items():
            with (output / name).open("xb") as stream:
                stream.write(raw)
        policy_pin = r.sha(files[POLICY])
        r.load_approval(output / POLICY, policy_pin, output)
        controls = output / "reference-controls.zip"
        with ZipFile(controls, "x") as zipped:
            for name, raw in files.items():
                zipped.writestr(name, raw)
        with ZipFile(controls) as zipped:
            r.require(zipped.testzip() is None and zipped.namelist() == list(files)
                      and all(zipped.read(k) == data for k, data in files.items()), "controls_invalid")
        transport = output / (row["candidate"].replace("_", "-") + "-session4-reference-controls.zip.bin")
        with transport.open("xb") as stream:
            stream.write(controls.read_bytes())
        digest = r.file_sha(controls)
        r.require(r.file_sha(transport) == digest, "transport_mismatch")
        result.append({**row, "policy_sha256": policy_pin, "controls_sha256": digest,
                       "controls_bytes": controls.stat().st_size, "transport": transport.name})
    print(r.write_json(base / "session4-reference-readiness.json", result))
    print(r.canonical(result).decode())


if __name__ == "__main__":
    main()
