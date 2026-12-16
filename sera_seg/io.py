"""Atomic artifacts and strict JSON, shared by the single active implementation."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha256(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def unique_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data: raise ValueError('Duplicate JSON key: '+key)
        data[key] = value
    return data


def loads(value):
    def invalid(v): raise ValueError('Nonfinite JSON value: '+v)
    return json.loads(value, object_pairs_hook=unique_object, parse_constant=invalid)


def read_json(path): return loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    fd, name = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(content); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def save_torch(path, value):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent); os.close(fd)
    try:
        torch.save(value, name)
        with open(name, 'rb') as stream: os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)
