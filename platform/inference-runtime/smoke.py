"""Launch the existing diagnostic image with scoped read-only mounts."""
import argparse
import base64
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys

IMAGE = "sha256:4caf01339dd868c2376b173d75e7a8fc2a589e477de2bf05746303db53a4f855"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", choices=("cpu", "cuda"))
    mode.add_argument("--tokenizer-parity", action="store_true")
    args = parser.parse_args()
    runtime = Path(__file__).absolute().parent
    backend = runtime.parent / "backend"
    recovery = backend / "app/intelligence/recovery"
    sys.path.insert(0, str(backend))
    from app.intelligence.recovery.archive import RecoveryError, STAGE_PATTERN, no_redirect
    from offline import FILES
    from app.intelligence.recovery.verification import read_json
    from tokenizer_parity import SOURCE_PATHS

    try:
        if ".." in args.checkpoint.parts:
            raise RecoveryError("invalid_mount_path")
        checkpoint = no_redirect(args.checkpoint)
        no_redirect(runtime)
        no_redirect(recovery)
        for name in ("archive.py", "verification.py", "__init__.py"):
            no_redirect(recovery / name)
        for name in ("offline.py", "tokenizer_parity.py", "trusted-evidence.v2.json", "label-attestation.v1.json"):
            no_redirect(runtime / name)
        repository = runtime.parents[1]
        staging = repository / "platform/.recovery-staging"
        if checkpoint.is_relative_to(repository) and (
            checkpoint.parent != staging or not STAGE_PATTERN.fullmatch(checkpoint.name)
        ):
            raise RecoveryError("unapproved_repository_source")
        if {entry.name for entry in islice(checkpoint.iterdir(), len(FILES) + 1)} != FILES:
            raise RecoveryError("unexpected_checkpoint_layout")
        for name in FILES:
            if not no_redirect(checkpoint / name).is_file():
                raise RecoveryError("not_regular_file")
        if any("," in str(path) for path in (runtime, recovery, checkpoint)):
            raise RecoveryError("invalid_mount_path")
    except RecoveryError as exc:
        parser.error(exc.code)
    except OSError:
        parser.error("checkpoint_directory_unavailable")

    command = [
        "docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only",
        "--memory", "4g", "--cpus", "2", "--pids-limit", "128",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--tmpfs", "/tmp:rw,size=64m",
        "-e", "PYTHONPATH=/libphase", "-e", "HF_HOME=/tmp/hf", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", f"VULNINTEL_DIAGNOSTIC_IMAGE={IMAGE}",
    ]
    for source, target in (
        (runtime, "/phase"), (recovery, "/libphase/app/intelligence/recovery"), (checkpoint, "/checkpoint"),
    ):
        command.extend(("--mount", f"type=bind,source={source},target={target},readonly"))
    if args.device == "cuda":
        command.extend(("--gpus", "device=0"))
    if args.tokenizer_parity:
        policy = read_json(runtime / "trusted-evidence.v2.json")
        commit = policy["training_evidence_commit"]
        try:
            sources = {name: base64.b64encode(subprocess.check_output(
                ["git", "show", f"{commit}:{name}"], cwd=repository,
            )).decode("ascii") for name in SOURCE_PATHS}
        except (OSError, subprocess.CalledProcessError):
            parser.error("historical_git_sources_unavailable")
        command.extend(("-i", "--entrypoint", "python", IMAGE, "/phase/tokenizer_parity.py"))
        return subprocess.run(command, input=json.dumps(sources).encode("ascii"), check=False).returncode
    command.extend(("--entrypoint", "python", IMAGE, "/phase/offline.py", "--device", args.device))
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
