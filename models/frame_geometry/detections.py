"""Read per-question detection artifacts or obtain them from a configured GPU worker."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import numpy as np

MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
MAX_MEDIA_BYTES = 200 * 1024 * 1024


def cache_path(media_path, queries):
    directory = os.environ.get("FRAME_GEOMETRY_CACHE")
    if not directory:
        return None
    digest = hashlib.sha256()
    with media_path.open("rb") as media:
        for chunk in iter(lambda: media.read(1024 * 1024), b""):
            digest.update(chunk)
    identity = json.dumps(["owlv2-v1", digest.hexdigest(), queries], ensure_ascii=False).encode()
    return Path(directory) / (hashlib.sha256(identity).hexdigest() + ".npz")


def pack_detections(meta, detections):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, metadata=json.dumps(meta), **detections)
    return buffer.getvalue()


def unpack_detections(payload, queries):
    if len(payload) > MAX_ARTIFACT_BYTES:
        raise ValueError("The detector response is too large.")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        dets = {name: archive[name] for name in ("frame_idx", "boxes", "scores")}
    if meta.get("queries") != queries:
        raise ValueError("The detection queries do not match this question.")
    frames, boxes, scores = dets["frame_idx"], dets["boxes"], dets["scores"]
    if (
        frames.ndim != 1 or not len(frames) or not np.issubdtype(frames.dtype, np.integer)
        or frames[0] < 0 or np.any(frames[1:] <= frames[:-1])
        or boxes.ndim != 4 or boxes.shape[:2] != (len(frames), len(queries))
        or not 1 <= boxes.shape[2] <= 32 or boxes.shape[3] != 4
        or scores.shape != boxes.shape[:-1]
        or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
        or not all(isinstance(meta.get(key), int) and meta[key] > 0 for key in ("width", "height"))
    ):
        raise ValueError("The detection artifact has invalid frames, boxes or dimensions.")
    return meta, dets


def request_detections(path, kind, queries, worker_url):
    import requests

    url = urlsplit(worker_url)
    local_http = url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}
    if not (local_http or url.scheme == "https" and url.hostname):
        raise ValueError("Use HTTPS for the detector endpoint, or HTTP over a local tunnel.")
    if path.stat().st_size > MAX_MEDIA_BYTES:
        raise ValueError("The detector accepts media up to 200 MiB.")
    token = os.environ.get("FRAME_GEOMETRY_TOKEN")
    if not token:
        raise ValueError("Set FRAME_GEOMETRY_TOKEN to connect to the detector worker.")
    try:
        with path.open("rb") as media, requests.post(
            worker_url, files={"media": (path.name, media)},
            data={"kind": kind, "queries": json.dumps(queries)},
            headers={"Authorization": f"Bearer {token}"},
            timeout=(10, 600), stream=True, allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise ValueError(f"The geometry detector returned HTTP {response.status_code}.")
            payload = bytearray()
            for chunk in response.iter_content(chunk_size=65536):
                payload.extend(chunk)
                if len(payload) > MAX_ARTIFACT_BYTES:
                    raise ValueError("The detector response is too large.")
    except requests.RequestException as exc:
        raise ValueError(f"Could not reach the geometry detector ({type(exc).__name__}).") from None
    return bytes(payload)


def load_detections(media, queries):
    path = cache_path(media.path, queries)
    if path is not None and path.is_file():
        with path.open("rb") as artifact:
            payload = artifact.read(MAX_ARTIFACT_BYTES + 1)
        meta, detections = unpack_detections(payload, queries)
        return "cache", meta, detections

    endpoint = os.environ.get("FRAME_GEOMETRY_URL")
    if not endpoint:
        raise ValueError(f"No cached detections for this {media.kind} and question. "
                         "Configure FRAME_GEOMETRY_URL for the GPU detector or supply its cache.")
    payload = request_detections(media.path, media.kind, queries, endpoint)
    meta, detections = unpack_detections(payload, queries)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary_path = Path(output.name)
            try:
                output.write(payload)
                output.close()
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
    return "remote OWLv2", meta, detections
