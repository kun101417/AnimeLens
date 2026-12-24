"""Immutable snapshots keep Windows mmap readers and published models consistent."""
import json
import os
import time
import uuid
from .config import DATA


def write_json(path, value):
    write_text(path,json.dumps(value, ensure_ascii=False, indent=2))


def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(value, encoding='utf-8')
    os.replace(temp, path)


def snapshot_folder(kind, version=None):
    root = DATA / kind
    if version is None:
        pointer = root / 'current.json'
        version = json.loads(pointer.read_text(encoding='utf-8'))['version'] if pointer.exists() else 'legacy'
    return root if version == 'legacy' else root / version


def new_snapshot(kind):
    folder = DATA / kind / 'versions' / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True)
    return folder


def publish_snapshot(kind, folder):
    write_json(DATA / kind / 'current.json', {'version': folder.relative_to(DATA / kind).as_posix()})


def snapshot_version(kind, folder):
    return 'legacy' if folder == DATA / kind else folder.relative_to(DATA / kind).as_posix()


def publish_classifier(weights, info, history):
    import numpy as np
    folder = new_snapshot('classifier')
    np.savez(folder / 'head.npz', **weights)
    write_json(folder / 'meta.json', info)
    write_json(folder / 'history.json', history)
    publish_snapshot('classifier', folder)
    return folder


def prune_generated_arrays(keep=5):
    """Bound regenerable array storage; preserve active versions and all provenance."""
    import re
    from .config import CCIP_MODEL
    root=DATA.resolve();gallery=root/'gallery'
    try:current=json.loads((gallery/'current.json').read_text(encoding='utf-8'))['version']
    except (OSError,ValueError,KeyError):return {'arrays_removed':0,'bytes_freed':0}
    versions={}
    for folder in gallery.iterdir():
        if not re.fullmatch(r'\d{8}-\d{6}-\d+',folder.name) or not folder.resolve().is_relative_to(root):continue
        try:meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if meta.get('model')==CCIP_MODEL and meta.get('version')==folder.name:versions[folder.name]=meta
    protected=set(sorted(versions)[-max(1,keep):])|{current}
    calibrated=[version for version,meta in versions.items()
                if str(meta.get('threshold_origin','')).startswith('validation_')]
    if calibrated:protected.add(max(calibrated))
    features={versions[v].get('feature_version','legacy') for v in protected if v in versions}
    try:features.add(json.loads((root/'features/current.json').read_text(encoding='utf-8'))['version'])
    except (OSError,ValueError,KeyError):pass
    paths=[gallery/version/name for version in versions if version not in protected for name in ['raw.npy','norm.npy']]
    feature_root=root/'features'
    for folder in (feature_root/'versions').glob('*'):
        if not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{12}',folder.name):continue
        try:feature_meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):continue  # Never prune an in-progress extraction.
        if feature_meta.get('model')!=CCIP_MODEL:continue
        version=folder.relative_to(feature_root).as_posix()
        if version not in features:paths.append(folder/'vectors.npy')
    count=freed=0
    for path in paths:
        if not path.resolve().is_relative_to(root) or not path.is_file():continue
        try:
            size=path.stat().st_size
            path.unlink()  # Never recurse; only generated, reproducible array files.
            count+=1;freed+=size
        except OSError:pass  # Windows mmap readers may still hold an old version.
    return {'arrays_removed':count,'bytes_freed':freed}
