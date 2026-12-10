"""Stdlib structural checks only. Never imports torch/transformers or loads tensors."""
import hashlib
import json
import struct
from itertools import islice
from pathlib import Path
from app.intelligence.recovery.archive import FILES, RecoveryError, safe_open, no_redirect, DEFAULT_LIMITS

MAX_JSON=16777216

def reject_duplicates(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise RecoveryError("duplicate_json_key")
        result[key]=value
    return result

def parse_json(raw):
    try:return json.loads(raw,object_pairs_hook=reject_duplicates,parse_constant=lambda _:(_ for _ in ()).throw(RecoveryError("nonfinite_json")))
    except (UnicodeError,json.JSONDecodeError,RecursionError):raise RecoveryError("invalid_json") from None

def read_json(path):
    with safe_open(path) as stream:
        raw=stream.read(MAX_JSON+1)
    if len(raw)>MAX_JSON:raise RecoveryError("metadata_too_large")
    value=parse_json(raw)
    if not isinstance(value,dict):raise RecoveryError("invalid_json_object")
    return value

def sha256_file(path):
    digest=hashlib.sha256()
    with safe_open(path) as stream:
        if __import__('os').fstat(stream.fileno()).st_size>DEFAULT_LIMITS.max_file_bytes:raise RecoveryError("file_too_large")
        for block in iter(lambda:stream.read(1048576),b""):digest.update(block)
    return digest.hexdigest()

def inspect_safetensors(path):
    widths={"BOOL":1,"U8":1,"I8":1,"I16":2,"U16":2,"F16":2,"BF16":2,"I32":4,"U32":4,"F32":4,"I64":8,"U64":8,"F64":8}
    with safe_open(path) as stream:
        size=__import__('os').fstat(stream.fileno()).st_size
        raw=stream.read(8)
        if len(raw)!=8:raise RecoveryError("invalid_safetensors_header")
        length=struct.unpack("<Q",raw)[0]
        if not 2<=length<=MAX_JSON or length+8>size:raise RecoveryError("invalid_safetensors_header")
        header=parse_json(stream.read(length))
    if not isinstance(header,dict):raise RecoveryError("invalid_safetensors_header")
    intervals=[];head_labels=None
    for key,value in header.items():
        if key=="__metadata__":
            if not isinstance(value,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in value.items()):raise RecoveryError("invalid_safetensors_metadata")
            continue
        if not isinstance(value,dict) or value.get("dtype") not in widths:raise RecoveryError("invalid_safetensors_tensor")
        shape=value.get("shape");offsets=value.get("data_offsets")
        if not isinstance(shape,list) or len(shape)>8 or any(type(n) is not int or n<0 or n>1000000000 for n in shape):raise RecoveryError("invalid_safetensors_shape")
        if not isinstance(offsets,list) or len(offsets)!=2 or any(type(n) is not int for n in offsets):raise RecoveryError("invalid_safetensors_offsets")
        count=1
        for n in shape:count*=n
        start,end=offsets
        if start<0 or end<start or end>size-8-length or end-start!=count*widths[value["dtype"]]:raise RecoveryError("invalid_safetensors_offsets")
        intervals.append((start,end))
        if key=="classifier.out_proj.weight":
            if len(shape)!=2 or shape[1]!=768:raise RecoveryError("invalid_classifier_shape")
            head_labels=shape[0]
    if not intervals:raise RecoveryError("empty_safetensors")
    cursor=0
    for start,end in sorted(intervals):
        if start!=cursor:raise RecoveryError("overlapping_or_incomplete_tensors")
        cursor=end
    if cursor!=size-8-length:raise RecoveryError("incomplete_safetensors_payload")
    return {"tensor_count":len(intervals),"classifier_num_labels":head_labels,"structural_check":"passed"}

def validate_configuration(config,tokenizer_config,tokenizer):
    reasons=[]
    if config.get("architectures")!=["RobertaForSequenceClassification"] or config.get("model_type")!="roberta" or config.get("hidden_size")!=768 or config.get("num_hidden_layers")!=12 or config.get("num_attention_heads")!=12 or config.get("vocab_size")!=50265:
        reasons.append("invalid_model_architecture")
    if config.get("is_decoder",False) or config.get("auto_map") or tokenizer_config.get("auto_map"):
        reasons.append("custom_or_remote_code_configuration")
    labels=config.get("id2label")
    label_mapping="missing"
    number=config.get("num_labels")
    if isinstance(labels,dict) and set(labels)=={"0","1"}:
        number=2
        label_mapping="explicit" if labels.get("0")=="negative_label" and labels.get("1")=="positive_label" else "generic_needs_attestation"
    if number!=2:reasons.append("checkpoint_num_labels_unverified")
    if label_mapping!="explicit":reasons.append("positive_label_mapping_unverified")
    model=tokenizer.get("model",{})
    vocab=model.get("vocab",{}) if isinstance(model,dict) else {}
    complete=isinstance(model,dict) and model.get("type")=="BPE" and isinstance(vocab,dict) and len(vocab)==50265 and isinstance(model.get("merges"),list) and bool(model["merges"])
    if complete:
        complete=all(isinstance(key,str) and type(value) is int for key,value in vocab.items()) and set(vocab.values())==set(range(50265))
    if not complete:reasons.append("incomplete_tokenizer_resources")
    if tokenizer_config.get("tokenizer_class") not in ("RobertaTokenizer","RobertaTokenizerFast") or tokenizer_config.get("add_prefix_space") is not False or tokenizer_config.get("model_max_length")!=512:
        reasons.append("incompatible_tokenizer_configuration")
    for name,token,number in (("bos_token_id","<s>",0),("pad_token_id","<pad>",1),("eos_token_id","</s>",2)):
        if config.get(name)!=number or vocab.get(token)!=number:reasons.append("special_token_mismatch")
    return {"compatible":not reasons,"reasons":sorted(set(reasons)),"checkpoint_num_labels":2 if isinstance(labels,dict) and set(labels)=={"0","1"} else config.get("num_labels"),"label_mapping":label_mapping,"tokenizer_resources_complete":complete}

def reject_promotion(report):
    raise RecoveryError("platform_approval_requires_separate_review")

def verify_directory(directory,reference):
    directory=no_redirect(directory)
    entries=list(islice(directory.iterdir(),DEFAULT_LIMITS.max_entries+1))
    if len(entries)>DEFAULT_LIMITS.max_entries or any(p.name not in FILES for p in entries):raise RecoveryError("unapproved_artifact_location")
    for p in entries:
        no_redirect(p)
        if not p.is_file():raise RecoveryError("not_regular_file")
    result={"schema_version":"1","model_id":reference["model_id"],"status":"verification_blocked","artifact_present":(directory/"model.safetensors").is_file(),"artifact_integrity_verified":False,"configuration_compatible":False,"inference_loadable":"not_tested","development_replay_verified":False,"platform_inference_approved":False,"training_run_linkage":"unverified","positive_class_index_from_training":reference["positive_class_index"],"historical_baseline_threshold":reference["baseline_threshold"],"recorded_development_threshold":reference["development_tuned_threshold"],"deployment_threshold":None,"expected_weights_sha256":reference.get("expected_weights_sha256"),"observed_hashes":{},"blockers":[]}
    for p in sorted(entries):result["observed_hashes"][p.name]=sha256_file(p)
    weights=result["observed_hashes"].get("model.safetensors")
    expected=reference.get("expected_weights_sha256")
    valid_expected=isinstance(expected,str) and len(expected)==64 and all(c in "0123456789abcdef" for c in expected)
    if not weights:result["blockers"].append("missing_weights")
    elif not valid_expected:result["blockers"].append("trusted_expected_weight_hash_unavailable")
    elif weights!=expected:result["blockers"].append("weight_checksum_mismatch")
    else:result["artifact_integrity_verified"]=True
    config_hash=result["observed_hashes"].get("config.json")
    expected_config=reference.get("expected_config_sha256")
    if not expected_config or config_hash!=expected_config:result["blockers"].append("config_checksum_unverified")
    if result["artifact_integrity_verified"] and expected_config and config_hash==expected_config:result["training_run_linkage"]="historical_checkpoint_hash_pair_matched"
    if weights:
        try:
            result["safetensors_header"]=inspect_safetensors(directory/"model.safetensors")
            if result["safetensors_header"]["classifier_num_labels"]!=2:result["blockers"].append("classifier_label_count_unverified")
        except RecoveryError as exc:result["blockers"].append(exc.code)
    for name,digest in reference.get("approved_local_tokenizer_fingerprints",{}).items():
        if result["observed_hashes"].get(name)!=digest:
            result["blockers"].append("approved_tokenizer_fingerprint_mismatch")
    required=("config.json","tokenizer_config.json","tokenizer.json")
    if all((directory/name).is_file() for name in required):
        try:
            configuration=validate_configuration(*(read_json(directory/name) for name in required))
            result["configuration"]=configuration
            result["configuration_compatible"]=configuration["compatible"]
            result["blockers"].extend(configuration["reasons"])
        except RecoveryError as exc:result["blockers"].append(exc.code)
    else:result["blockers"].append("missing_model_or_tokenizer_metadata")
    result["blockers"].extend(("inference_load_not_tested","development_replay_not_verified","platform_approval_not_granted"))
    result["blockers"]=sorted(set(result["blockers"]))
    return result
