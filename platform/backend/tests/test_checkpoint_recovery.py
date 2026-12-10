"""Synthetic ZIPs/headers only; never uses authentic weights or research records."""
import hashlib
import json
import stat
import struct
import zipfile
from pathlib import Path
import pytest
from app.intelligence.recovery.archive import RecoveryError, Limits, inspect_members, inspect_archive, stage_archive, stage_directory
from app.intelligence.recovery.verification import verify_directory, validate_configuration, reject_promotion, inspect_safetensors

@pytest.fixture
def synthetic(tmp_path):
    source=tmp_path/"source";source.mkdir()
    header={"classifier.out_proj.weight":{"dtype":"F32","shape":[2,768],"data_offsets":[0,6144]}}
    raw=json.dumps(header).encode();weight=struct.pack("<Q",len(raw))+raw+b"x"*6144
    (source/"model.safetensors").write_bytes(weight)
    config={"architectures":["RobertaForSequenceClassification"],"model_type":"roberta","hidden_size":768,"num_hidden_layers":12,"num_attention_heads":12,"vocab_size":50265,"num_labels":2,"id2label":{"0":"negative_label","1":"positive_label"},"bos_token_id":0,"pad_token_id":1,"eos_token_id":2}
    tokenizer_config={"tokenizer_class":"RobertaTokenizer","add_prefix_space":False,"model_max_length":512}
    vocab={"<s>":0,"<pad>":1,"</s>":2}|{f"synthetic-{i}":i for i in range(3,50265)}
    tokenizer={"model":{"type":"BPE","vocab":vocab,"merges":[["synthetic-3","synthetic-4"]]}}
    for name,obj in (("config.json",config),("tokenizer_config.json",tokenizer_config),("tokenizer.json",tokenizer)):
        (source/name).write_text(json.dumps(obj))
    reference={"model_id":"synthetic-not-a-model","positive_class_index":1,"baseline_threshold":0.5,"development_tuned_threshold":0.24,"expected_weights_sha256":hashlib.sha256(weight).hexdigest(),"expected_config_sha256":hashlib.sha256((source/"config.json").read_bytes()).hexdigest()}
    return source,reference

def bundle(path,names):
    with zipfile.ZipFile(path,"w") as archive:
        for name in names:
            info=zipfile.ZipInfo("placeholder")
            info.filename=name
            archive.writestr(info,b"synthetic")
    return path

def test_approved_archive_metadata_and_no_extraction(tmp_path):
    path=bundle(tmp_path/"recovery.zip",["best_model/config.json","best_model/model.safetensors"])
    result=inspect_archive(path,"best_model")
    assert result["status"]=="metadata_approved" and result["payload_checked"] is False
    assert not (tmp_path/"best_model").exists()

@pytest.mark.parametrize("name",["/absolute/config.json","../config.json","best_model/../config.json","C:/config.json","best_model\\config.json","best_model//config.json","best_model/./config.json","best_model/config.json "])
def test_unsafe_archive_paths(tmp_path,name):
    path=bundle(tmp_path/"bad.zip",[name])
    with pytest.raises(RecoveryError):inspect_archive(path,"best_model")

def test_duplicate_entries(tmp_path):
    with pytest.warns(UserWarning):path=bundle(tmp_path/"duplicate.zip",["config.json","config.json"])
    with pytest.raises(RecoveryError,match="duplicate_archive_entry"):inspect_archive(path)

def test_conflicting_case_entries(tmp_path):
    path=bundle(tmp_path/"duplicate.zip",["config.json","CONFIG.JSON"])
    with pytest.raises(RecoveryError):inspect_archive(path)

def test_archive_symlink(tmp_path):
    path=tmp_path/"link.zip";info=zipfile.ZipInfo("config.json")
    info.create_system=3;info.external_attr=(stat.S_IFLNK|0o777)<<16
    with zipfile.ZipFile(path,"w") as archive:archive.writestr(info,"elsewhere")
    with pytest.raises(RecoveryError,match="archive_link_or_special_file"):inspect_archive(path)

@pytest.mark.parametrize("name",["model.py","model.pkl","model.bin","other/config.json","../test/labels.csv"])
def test_unapproved_files_rejected(tmp_path,name):
    with pytest.raises(RecoveryError):inspect_archive(bundle(tmp_path/"bad.zip",[name]))

def test_oversized_archive_and_decompressed_metadata(tmp_path):
    path=bundle(tmp_path/"large.zip",["config.json"])
    with pytest.raises(RecoveryError,match="archive_too_large"):inspect_archive(path,limits=Limits(max_archive_bytes=1))
    info=zipfile.ZipInfo("model.safetensors");info.file_size=1000;info.compress_size=1000
    with pytest.raises(RecoveryError,match="file_too_large"):inspect_members([info],limits=Limits(max_file_bytes=999))
    with pytest.raises(RecoveryError,match="decompressed_size_exceeded"):inspect_members([info],limits=Limits(max_total_bytes=999))
    info.compress_size=1
    with pytest.raises(RecoveryError,match="excessive_expansion_ratio"):inspect_members([info])

def test_executable_mode_rejected(tmp_path):
    info=zipfile.ZipInfo("config.json");info.external_attr=(stat.S_IFREG|0o755)<<16
    path=tmp_path/"exec.zip"
    with zipfile.ZipFile(path,"w") as archive:archive.writestr(info,b"synthetic")
    with pytest.raises(RecoveryError,match="executable_archive_entry"):inspect_archive(path)

def test_stage_directory_and_integrity_are_not_readiness(synthetic,tmp_path):
    source,reference=synthetic
    result=stage_directory(source,tmp_path/"staging")
    copied=tmp_path/"staging"/result["stage_id"]
    report=verify_directory(copied,reference)
    assert report["artifact_present"] and report["artifact_integrity_verified"] and report["configuration_compatible"]
    assert report["inference_loadable"]=="not_tested"
    assert not report["development_replay_verified"] and not report["platform_inference_approved"]
    assert (source/"model.safetensors").is_file()
    with pytest.raises(RecoveryError,match="platform_approval_requires_separate_review"):reject_promotion(report)

def test_stage_archive_creates_unique_nonoverwriting_destinations(synthetic,tmp_path):
    source,_=synthetic;archive=tmp_path/"bundle.zip"
    with zipfile.ZipFile(archive,"w") as z:
        for path in source.iterdir():z.write(path,"best_model/"+path.name)
    first=stage_archive(archive,tmp_path/"staging","best_model")
    second=stage_archive(archive,tmp_path/"staging","best_model")
    assert first["stage_id"]!=second["stage_id"]
    assert (tmp_path/"staging"/first["stage_id"]/"model.safetensors").read_bytes()==(source/"model.safetensors").read_bytes()

def test_missing_weights(synthetic):
    source,reference=synthetic;(source/"model.safetensors").unlink()
    report=verify_directory(source,reference)
    assert not report["artifact_present"] and "missing_weights" in report["blockers"]

def test_checksum_mismatch_and_missing_trust(synthetic):
    source,reference=synthetic
    report=verify_directory(source,reference|{"expected_weights_sha256":"0"*64})
    assert not report["artifact_integrity_verified"] and "weight_checksum_mismatch" in report["blockers"]
    report=verify_directory(source,reference|{"expected_weights_sha256":None})
    assert "trusted_expected_weight_hash_unavailable" in report["blockers"]

def test_incomplete_tokenizer(synthetic):
    source,reference=synthetic;(source/"tokenizer.json").unlink()
    assert "missing_model_or_tokenizer_metadata" in verify_directory(source,reference)["blockers"]

def test_invalid_configuration_and_missing_labels(synthetic):
    source,reference=synthetic
    config=json.loads((source/"config.json").read_text());config["architectures"]=["UntrustedCustomModel"];config.pop("id2label");config.pop("num_labels")
    (source/"config.json").write_text(json.dumps(config))
    report=verify_directory(source,reference)
    assert not report["configuration_compatible"]
    assert "invalid_model_architecture" in report["blockers"] and "positive_label_mapping_unverified" in report["blockers"]
    assert "config_checksum_unverified" in report["blockers"]

def test_generic_labels_require_attestation(synthetic):
    source,reference=synthetic;config=json.loads((source/"config.json").read_text());config["id2label"]={"0":"LABEL_0","1":"LABEL_1"}
    (source/"config.json").write_text(json.dumps(config))
    assert "positive_label_mapping_unverified" in verify_directory(source,reference)["blockers"]

def test_bad_safetensors_header(tmp_path):
    path=tmp_path/"model.safetensors";path.write_bytes(struct.pack("<Q",9999999999))
    with pytest.raises(RecoveryError):inspect_safetensors(path)

def test_registry_remains_disabled_and_compatible():
    # Registry configuration only; no artifact I/O.
    from app.intelligence.registry import get_registry
    registry=get_registry()
    selected=registry.find("codejit-graphcodebert-code","research-v3-29d1307")
    assert selected is not None and selected.inference_readiness=="disabled"
    assert selected.decision_threshold==0.24


def test_metadata_limits_before_zipinfo_allocation(tmp_path):
    path=bundle(tmp_path/"too-many.zip",["config.json","tokenizer.json"])
    with pytest.raises(RecoveryError,match="central_directory_limit_exceeded"):
        inspect_archive(path,limits=Limits(max_entries=1))

def test_original_null_filename_is_rejected():
    info=zipfile.ZipInfo("config.json")
    info.orig_filename="config.json\x00hidden"
    with pytest.raises(RecoveryError):inspect_members([info])

def test_source_and_report_locations_are_restricted(tmp_path,monkeypatch,capsys):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    import checkpoint_recovery as cli
    repo=tmp_path/"repo";repo.mkdir()
    monkeypatch.setattr(cli,"REPO",repo)
    monkeypatch.setattr(cli,"PLATFORM",repo/"platform")
    forbidden=repo/"data"/"test.zip"
    with pytest.raises(RecoveryError,match="unapproved_repository_source"):cli.approved_source(forbidden)
    monkeypatch.setattr(cli,"REPORTS",tmp_path/"reports")
    assert cli.main(["inspect-zip","--archive",str(tmp_path/"private-name.zip")])==2
    output=capsys.readouterr().out
    assert "private-name" not in output and str(tmp_path) not in output
    report=next((tmp_path/"reports").glob("*.json"))
    assert "private-name" not in report.read_text()
