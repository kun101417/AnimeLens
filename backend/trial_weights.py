import io
import zipfile
import numpy as np

_MAX_UNCOMPRESSED = 128 * 1024 * 1024


def validated_trial_head(raw, meta, parameters, labels, manifest_sha256) -> dict:
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("raw must be bytes")
    raw = bytes(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        if sum(i.file_size for i in zf.infolist()) > _MAX_UNCOMPRESSED:
            raise ValueError("npz uncompressed size exceeds 128MiB")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}

    if meta.get("feature_manifest_sha256") != manifest_sha256:
        raise ValueError("manifest sha256 mismatch")
    if meta.get("device") != "cuda":
        raise ValueError("device must be cuda")
    if meta.get("test_used_for_training") is not False:
        raise ValueError("test_used_for_training must be strictly False")
    if meta.get("seed") != parameters["seed"]:
        raise ValueError("seed mismatch")

    got = [str(x) for x in arrays.get("labels", [])]
    if got != list(labels):
        raise ValueError("labels mismatch")

    hidden = int(parameters["hidden"])
    classes = len(labels)
    expected = {"w1": (768, hidden), "b1": (hidden,),
                "w2": (hidden, classes), "b2": (classes,),
                "mean": (768,), "std": (768,)}
    out = {}
    for name, shape in expected.items():
        if name not in arrays:
            raise ValueError(f"missing {name}")
        a = np.asarray(arrays[name])
        if not np.issubdtype(a.dtype, np.floating) and not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f"{name} not numeric")
        if a.shape != shape:
            raise ValueError(f"{name} bad shape {a.shape} != {shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} has non-finite values")
        out[name] = a
    if not np.all(out["std"] > 0):
        raise ValueError("std must be strictly positive")
    return out
