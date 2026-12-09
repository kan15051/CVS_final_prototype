"""Bounded CPU frame preparation reuse; generated answers are never cached."""
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from threading import Lock

import numpy as np


def preparation_key(media, config):
    digest = sha256()
    with media.path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return (digest.hexdigest(), media.kind, media.fps, config.num_frames,
            config.min_pixels, config.max_pixels, config.backend)


class PreparedFrames:
    def __init__(self, max_entries=2, max_bytes=64 * 1024 * 1024):
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self._items = OrderedDict()
        self._lock = Lock()
        self.bytes_used = 0

    def get(self, key, prepare):
        """Return independent (frames, metadata, cache_hit); retain only CPU arrays."""
        with self._lock:
            if key in self._items:
                frames, metadata, size = self._items.pop(key)
                self._items[key] = frames, metadata, size
                return self._copy(frames), deepcopy(metadata), True
            frames, metadata = prepare()
            if isinstance(frames, np.ndarray):
                size = frames.nbytes
            elif getattr(getattr(frames, 'device', None), 'type', None) == 'cpu':
                size = frames.numel() * frames.element_size()
            else:
                return frames, metadata, False
            if 0 < size <= self.max_bytes and self.max_entries > 0:
                while self._items and (len(self._items) >= self.max_entries
                                       or self.bytes_used + size > self.max_bytes):
                    _, (_, _, previous_size) = self._items.popitem(last=False)
                    self.bytes_used -= previous_size
                self._items[key] = self._copy(frames), deepcopy(metadata), size
                self.bytes_used += size
            return frames, metadata, False

    @staticmethod
    def _copy(frames):
        return frames.copy() if isinstance(frames, np.ndarray) else frames.clone()


prepared_frames = PreparedFrames()
