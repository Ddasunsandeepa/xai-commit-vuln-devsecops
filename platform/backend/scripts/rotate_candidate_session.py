"""Rebind a verified candidate replay to a reviewed GPU without rebuilding its archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from prepare_candidate_replay_v2 import replay as r


def review_capture(bundle, digest, pins, old, uuid):
    r.require(r.file_sha(bundle) == digest, "capture_digest_mismatch")
    with ZipFile(bundle) as zipped:
        names = [*r.EVIDENCE, "review-index.json"]
        r.require(sorted(zipped.namelist()) == sorted(names)
                  and all(i.orig_filename == i.filename and i.file_size < 1024**2 for i in zipped.infolist())
                  and zipped.testzip() is None, "invalid_capture_archive")
        files = {name: zipped.read(name) for name in names}
    r.require({name: r.sha(files[name]) for name in r.EVIDENCE} == pins, "capture_member_mismatch")
    index = r.parse(files["review-index.json"])
    k1, k2, k3 = (r.parse(files[name]) for name in r.EVIDENCE)
    sources = {r.SHARED: r.SHARED_SHA, r.PROBE: r.file_sha(r.HERE / r.PROBE)}
    r.require(index == {"schema_version": 1, "evidence_chain": "4B.3.3-H.2", "gpu_uuid": uuid,
                       "source_sha256": sources, "files_sha256": pins,
                       "bootstrap_sha256": r.file_sha(r.HERE / "kaggle_h2_bootstrap.py")}, "invalid_capture_index")
    previous = old["K1.json"]
    devices = k1["visible_gpus"]
    r.require(k1 == {**previous, "selected_gpu_uuid": uuid, "visible_gpus": devices}
              and previous["source_sha256"] == sources and len(devices) == 2
              and len({row[0] for row in devices}) == 2 and uuid in {row[0] for row in devices}
              and all(row[1:] == ["Tesla T4", "580.178.04"] for row in devices), "gpu_inventory_changed")
    r.require(r.stable(k2) == r.stable(old["K2.json"]) and k3 == {**old["K3.json"], "gpu_uuid": uuid},
              "runtime_or_capability_changed")
    def hardware(probe):
        driver = probe["driver"]
        r.require(driver["exit_code"] == 0, "driver_probe_failed")
        return ([{k: v for k, v in device.items() if k != "free_bytes"} for device in probe["devices"]],
                [row.rsplit(",", 1)[0] for row in driver["rows_mib"]])
    r.require(hardware(k2) == hardware(old["K2.json"]), "device_configuration_changed")
    print("Previous GPU inventory", previous["visible_gpus"])
    print("Current GPU inventory", devices)
    print("K2 unchanged", k2 == old["K2.json"])
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "policy", "evidence", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("bundle-sha256", "policy-sha256", "gpu-uuid", "k1", "k2", "k3"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    policy, old = r.load_approval(args.policy, args.policy_sha256, args.evidence)
    r.require(policy["scope"] == r.REPLAY, "replay_policy_required")
    manifest = r.verify_archive(args.archive, policy)
    pins = dict(zip(r.EVIDENCE, (args.k1, args.k2, args.k3), strict=True))
    files = review_capture(args.bundle, args.bundle_sha256, pins, old, args.gpu_uuid)
    policy.update(gpu_uuid=args.gpu_uuid, environment_sha256=pins,
                  review_reference=f"H.2 session recovery {args.bundle_sha256} from {args.policy_sha256}")
    r.validate_bindings(policy, manifest)
    name = "execution-policy.final-for-approval.json"
    files[name] = r.canonical(policy)
    for source, key in ((Path(r.__file__).name, "orchestration_sha256"), (r.SHARED, "shared_runner_sha256"),
                        (r.PROBE, "environment_probe_sha256")):
        files[source] = (r.HERE / source).read_bytes()
        r.require(r.sha(files[source]) == policy[key], "source_digest_mismatch")
    args.output.mkdir()
    for member, raw in files.items():
        with (args.output / member).open("xb") as stream:
            stream.write(raw)
    pin = r.sha(files[name])
    r.load_approval(args.output / name, pin, args.output)
    controls = args.output / "replay-controls.zip"
    with ZipFile(controls, "x") as zipped:
        for member, raw in files.items():
            if member != "review-index.json":
                zipped.writestr(member, raw)
    with ZipFile(controls) as zipped:
        r.require(zipped.testzip() is None and all(zipped.read(k) == files[k] for k in zipped.namelist()),
                  "controls_verification_failed")
    print("Unapproved policy SHA-256", pin)
    print("Controls SHA-256", r.file_sha(controls))


if __name__ == "__main__":
    main()
