import unittest

import numpy as np

from prototype.prepared_cache import PreparedFrames


class PreparedFramesTest(unittest.TestCase):
    def test_reuses_preparation_and_defends_against_backend_mutation(self):
        cache = PreparedFrames(max_bytes=1000)
        calls = []
        def prepare():
            calls.append(1)
            return np.arange(12).reshape(2, 2, 3), {'frames_indices': [0, 1]}
        first, metadata, hit = cache.get(('same-content', 2), prepare)
        self.assertFalse(hit)
        first[0] = -1
        metadata['frames_indices'].append(99)
        second, metadata, hit = cache.get(('same-content', 2), prepare)
        self.assertTrue(hit)
        self.assertEqual(len(calls), 1)
        self.assertEqual(second[0, 0, 0], 0)
        self.assertEqual(metadata['frames_indices'], [0, 1])

    def test_content_or_sampling_change_invalidates(self):
        cache = PreparedFrames()
        for key in [('hash-a', 16), ('hash-b', 16), ('hash-b', 8)]:
            _, _, hit = cache.get(key, lambda: (np.zeros(1), {}))
            self.assertFalse(hit)

    def test_eviction_and_oversized_inputs_bound_memory(self):
        cache = PreparedFrames(max_entries=2, max_bytes=30)
        small = lambda: (np.zeros(10, dtype=np.uint8), {})
        for key in ['a', 'b', 'c']:
            cache.get(key, small)
        self.assertFalse(cache.get('a', small)[2])
        for _ in range(2):
            self.assertFalse(cache.get('big', lambda: (np.zeros(31, dtype=np.uint8), {}))[2])
        self.assertLessEqual(cache.bytes_used, 30)

    def test_unsupported_device_is_not_retained(self):
        class GPUBuffer:
            device = type('Device', (), {'type': 'cuda'})()
        cache = PreparedFrames()
        for _ in range(2):
            self.assertFalse(cache.get('gpu', lambda: (GPUBuffer(), {}))[2])
        self.assertEqual(cache.bytes_used, 0)
