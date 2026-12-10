"""Bounded, allowlisted recovery; never uses ZipFile.extract/extractall."""
import os
import re
import stat
import json
import uuid
import zipfile
import struct
from itertools import islice
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

FILES=frozenset({"model.safetensors","config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt"})
PREFIXES=frozenset({"", "best_model", "reports/codejit_graphcodebert_v3/code/code/best_model"})
STAGE_PATTERN=re.compile(r"recovery-[0-9a-f]{32}\Z")

class RecoveryError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code=code

@dataclass(frozen=True)
class Limits:
    max_archive_bytes:int=1073741824
    max_total_bytes:int=1610612736
    max_file_bytes:int=1073741824
    max_entries:int=32
    max_expansion_ratio:int=100

DEFAULT_LIMITS=Limits()

def no_redirect(path):
    path=Path(os.path.abspath(path))
    for part in (*reversed(path.parents),path):
        if part.exists() or part.is_symlink():
            info=part.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info,"st_file_attributes",0)&0x400:
                raise RecoveryError("redirected_path")
    if path.resolve()!=path:
        raise RecoveryError("redirected_path")
    return path

def safe_open(path):
    path=no_redirect(path)
    info=path.lstat()
    if not stat.S_ISREG(info.st_mode):raise RecoveryError("not_regular_file")
    fd=os.open(path,os.O_RDONLY|getattr(os,"O_BINARY",0)|getattr(os,"O_NOFOLLOW",0))
    try:
        actual=os.fstat(fd)
        if not stat.S_ISREG(actual.st_mode) or (info.st_dev,info.st_ino)!=(actual.st_dev,actual.st_ino) or getattr(actual,"st_file_attributes",0)&0x400:
            raise RecoveryError("redirected_path")
        return os.fdopen(fd,"rb")
    except Exception:
        os.close(fd);raise

def member_name(name):
    if not name or "\\" in name or ":" in name or "\x00" in name or PurePosixPath(name).is_absolute():
        raise RecoveryError("unsafe_archive_path")
    clean=name[:-1] if name.endswith("/") else name
    if not clean or any(p in {"", ".", ".."} or p.endswith(("."," ")) for p in clean.split("/")):
        raise RecoveryError("unsafe_archive_path")
    return clean

def inspect_members(infos,prefix="",limits=DEFAULT_LIMITS):
    if prefix not in PREFIXES:raise RecoveryError("unapproved_artifact_location")
    if len(infos)>limits.max_entries:raise RecoveryError("too_many_entries")
    seen={};selected=[];total=0
    for info in infos:
        name=member_name(info.orig_filename)
        key=name.casefold()
        if key in seen:raise RecoveryError("duplicate_archive_entry")
        seen[key]=info.is_dir()
        mode=info.external_attr>>16
        kind=stat.S_IFMT(mode)
        if kind not in (0,stat.S_IFREG,stat.S_IFDIR) or info.external_attr&0x400:
            raise RecoveryError("archive_link_or_special_file")
        if kind==stat.S_IFDIR and not info.is_dir() or kind==stat.S_IFREG and info.is_dir():
            raise RecoveryError("conflicting_archive_entry")
        if not info.is_dir() and mode&0o111:raise RecoveryError("executable_archive_entry")
        if info.flag_bits&1:raise RecoveryError("encrypted_archive_not_supported")
        if info.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):raise RecoveryError("unsupported_compression")
        if info.is_dir():
            allowed_dirs={"/".join(prefix.split("/")[:i]) for i in range(1,len(prefix.split("/"))+1)} if prefix else set()
            if name not in allowed_dirs:raise RecoveryError("unapproved_artifact_location")
            if info.file_size:raise RecoveryError("conflicting_archive_entry")
            continue
        relative=name[len(prefix)+1:] if prefix and name.startswith(prefix+"/") else name if not prefix else None
        if relative not in FILES:raise RecoveryError("unapproved_artifact_location")
        if info.file_size>limits.max_file_bytes:raise RecoveryError("file_too_large")
        if info.file_size/max(info.compress_size,1)>limits.max_expansion_ratio:raise RecoveryError("excessive_expansion_ratio")
        total+=info.file_size
        if total>limits.max_total_bytes:raise RecoveryError("decompressed_size_exceeded")
        selected.append((info,relative))
    for name in seen:
        for ancestor in list(PurePosixPath(name).parents)[:-1]:
            if str(ancestor).casefold() in seen and not seen[str(ancestor).casefold()]:
                raise RecoveryError("conflicting_archive_entry")
    if not selected:raise RecoveryError("empty_recovery")
    return selected

def preflight_zip(stream,limits):
    # Bound central-directory parsing before ZipFile allocates ZipInfo objects.
    size=os.fstat(stream.fileno()).st_size
    if size>limits.max_archive_bytes:raise RecoveryError("archive_too_large")
    stream.seek(0)
    if stream.read(4)!=b"PK\x03\x04":raise RecoveryError("unsupported_archive_container")
    stream.seek(max(0,size-65557));tail=stream.read(65557)
    offset=tail.rfind(b"PK\x05\x06")
    if offset<0 or len(tail)-offset<22:raise RecoveryError("invalid_zip_directory")
    signature,disk,central_disk,disk_entries,entries,central_size,central_offset,comment=struct.unpack("<4s4H2LH",tail[offset:offset+22])
    if disk or central_disk or entries!=disk_entries or entries==65535 or central_size==4294967295 or central_offset==4294967295:
        raise RecoveryError("multidisk_or_zip64_not_supported")
    if entries>limits.max_entries or central_size>limits.max_entries*1024:raise RecoveryError("central_directory_limit_exceeded")
    if offset+22+comment!=len(tail) or central_offset+central_size!=size-22-comment:
        raise RecoveryError("invalid_zip_directory")
    stream.seek(0)

def inspect_archive(archive,prefix="",limits=DEFAULT_LIMITS):
    with safe_open(archive) as stream:
        preflight_zip(stream,limits)
        with zipfile.ZipFile(stream) as bundle:
            selected=inspect_members(bundle.infolist(),prefix,limits)
            return {"status":"metadata_approved","files":[{"name":name,"bytes":info.file_size} for info,name in selected],"decompressed_bytes":sum(info.file_size for info,_ in selected),"payload_checked":False}

def new_stage(staging_root):
    root=no_redirect(staging_root);root.mkdir(parents=True,exist_ok=True)
    stage=root/("recovery-"+uuid.uuid4().hex)
    stage.mkdir(exist_ok=False)
    return no_redirect(stage)

def stage_path(staging_root,stage_id):
    if not STAGE_PATTERN.fullmatch(stage_id):raise RecoveryError("invalid_stage_id")
    stage=no_redirect(no_redirect(staging_root)/stage_id)
    if not stage.is_dir():raise RecoveryError("missing_stage")
    return stage

def bounded_copy(source,target,max_bytes,expected=None):
    no_redirect(target.parent)
    size=0
    with target.open("xb") as dest:
        while True:
            block=source.read(min(1048576,max_bytes-size+1))
            if not block:break
            size+=len(block)
            if size>max_bytes:raise RecoveryError("stream_size_exceeded")
            dest.write(block)
    if expected is not None and size!=expected:raise RecoveryError("stream_size_mismatch")
    return size

def stage_archive(archive,staging_root,prefix="",limits=DEFAULT_LIMITS):
    with safe_open(archive) as stream:
        preflight_zip(stream,limits)
        with zipfile.ZipFile(stream) as bundle:
            selected=inspect_members(bundle.infolist(),prefix,limits)
            stage=new_stage(staging_root)
            for info,name in selected:
                with bundle.open(info) as source:
                    bounded_copy(source,stage/name,min(limits.max_file_bytes,info.file_size),info.file_size)
    return {"status":"staged_not_verified","stage_id":stage.name,"files":sorted(name for _,name in selected)}

def stage_directory(source,staging_root,limits=DEFAULT_LIMITS):
    source=no_redirect(source)
    if not source.is_dir():raise RecoveryError("not_a_directory")
    entries=list(islice(source.iterdir(),limits.max_entries+1))
    if len(entries)>limits.max_entries:raise RecoveryError("too_many_entries")
    total=0;approved=[]
    for entry in entries:
        if entry.name not in FILES:raise RecoveryError("unapproved_artifact_location")
        entry=no_redirect(entry)
        with safe_open(entry) as stream:
            size=os.fstat(stream.fileno()).st_size
        if size>limits.max_file_bytes:raise RecoveryError("file_too_large")
        total+=size
        if total>limits.max_total_bytes:raise RecoveryError("decompressed_size_exceeded")
        approved.append((entry,size))
    if not approved:raise RecoveryError("empty_recovery")
    stage=new_stage(staging_root)
    for entry,size in approved:
        with safe_open(entry) as stream:
            bounded_copy(stream,stage/entry.name,min(size,limits.max_file_bytes),size)
    return {"status":"staged_not_verified","stage_id":stage.name,"files":sorted(p.name for p,_ in approved)}
