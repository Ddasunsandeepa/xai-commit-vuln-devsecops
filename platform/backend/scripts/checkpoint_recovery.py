"""Operator CLI. Inputs must be explicitly supplied; output remains in ignored platform roots."""
import argparse
import json
import sys
import uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.intelligence.recovery.archive import RecoveryError, no_redirect, inspect_archive, stage_archive, stage_directory, stage_path
from app.intelligence.recovery.verification import read_json, verify_directory, sha256_file
from app.intelligence.recovery.environment import environment_report

PLATFORM=Path(__file__).resolve().parents[2]
REPO=PLATFORM.parent
STAGING=PLATFORM/".recovery-staging"
REPORTS=PLATFORM/".recovery-reports"
REFERENCE=PLATFORM/"backend/app/intelligence/recovery/trusted-evidence.v1.json"
APPROVED_ORIGINAL=REPO/"reports/codejit_graphcodebert_v3/code/code/best_model"

def approved_source(path,is_directory=False):
    source=no_redirect(path)
    # Never inspect arbitrary in-repository datasets/reports, even if mistakenly supplied.
    if source.is_relative_to(REPO):
        if not source.is_relative_to(PLATFORM/".recovery-inputs") and not (is_directory and source==APPROVED_ORIGINAL):
            raise RecoveryError("unapproved_repository_source")
    return source

def save_report(report):
    root=no_redirect(REPORTS);root.mkdir(parents=True,exist_ok=True)
    target=root/("report-"+uuid.uuid4().hex+".json")
    with target.open("x",encoding="utf-8") as stream:json.dump(report,stream,indent=2);stream.write("\n")
    return target.name

def main(argv=None):
    parser=argparse.ArgumentParser(description="Offline GraphCodeBERT code-only recovery; never promotes readiness")
    commands=parser.add_subparsers(dest="command",required=True)
    for name in ("inspect-zip","stage-zip"):
        sub=commands.add_parser(name);sub.add_argument("--archive",required=True);sub.add_argument("--member-prefix",default="")
    sub=commands.add_parser("stage-directory");sub.add_argument("--source",required=True)
    for name in ("verify","hashes"):
        sub=commands.add_parser(name);sub.add_argument("--stage-id",required=True)
    sub=commands.add_parser("environment");sub.add_argument("--probe-torch",action="store_true")
    commands.add_parser("status")
    args=parser.parse_args(argv)
    exit_code=0
    try:
        if args.command=="status":
            reference=read_json(REFERENCE)
            report={"schema_version":"1","status":"blocked_no_operator_checkpoint_supplied","model_id":reference["model_id"],"expected_weights_sha256":reference["expected_weights_sha256"],"observed_weights_sha256":None,"inference_loadable":"not_tested","development_replay_verified":False,"platform_inference_approved":False}
        elif args.command=="inspect-zip":report=inspect_archive(approved_source(args.archive),args.member_prefix)
        elif args.command=="stage-zip":report=stage_archive(approved_source(args.archive),STAGING,args.member_prefix)
        elif args.command=="stage-directory":report=stage_directory(approved_source(args.source,True),STAGING)
        elif args.command=="environment":report=environment_report(args.probe_torch)
        else:
            stage=stage_path(STAGING,args.stage_id)
            report=verify_directory(stage,read_json(REFERENCE))
            if args.command=="hashes":
                report={"schema_version":"1","status":"hashes_computed_not_approved","model_id":report["model_id"],"stage_id":stage.name,"hashes":report["observed_hashes"]}
            else:
                report["stage_id"]=stage.name
                exit_code=2  # No Phase 4B.1 verification is an inference approval.
    except RecoveryError as exc:
        report={"schema_version":"1","status":"rejected","reason_code":exc.code};exit_code=2
    except Exception:
        report={"schema_version":"1","status":"rejected","reason_code":"operation_failed_details_suppressed"};exit_code=2
    report["operation"]=args.command
    try:report_id=save_report(report)
    except Exception:
        print(json.dumps({"status":"rejected","reason_code":"report_write_failed"}));return 2
    summary={"status":report.get("status","environment_reported"),"report_id":report_id}
    if "stage_id" in report:summary["stage_id"]=report["stage_id"]
    if "reason_code" in report:summary["reason_code"]=report["reason_code"]
    print(json.dumps(summary))
    return exit_code

if __name__=="__main__":raise SystemExit(main())
