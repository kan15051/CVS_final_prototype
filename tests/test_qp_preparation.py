from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import math
import sys
import unittest

import numpy as np

from prototype.media import MediaInput
from prototype.models.qp_models import QPConfigModel
from prototype.prepared_cache import PreparedFrames, preparation_key


class QPPreparationTest(unittest.TestCase):
    def test_reuses_frames_but_generates_each_answer_and_reports_real_timings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.mp4'
            path.write_bytes(b'controlled media content')
            model = QPConfigModel.__new__(QPConfigModel)
            model.cfg = SimpleNamespace(num_frames=16, min_pixels=0, max_pixels=1000,
                                        backend='hf_multimodal', prompt_suffix='', model_id='fixture')
            model.parse = float
            model.system_prompt = 'fixture'
            observed = []
            def generate(video, metadata, *args):
                observed.append(int(video[0, 0, 0, 0]))
                video[:] = -1
                return str(len(observed))
            model.backend = SimpleNamespace(generate=generate)
            frames = lambda _: (np.ones((2, 3, 4, 4)), dict(fps=25))
            module = SimpleNamespace(build_question_text=lambda *args: 'controlled prompt')
            with patch.dict(sys.modules, {'qp.prompting': module}), \
                    patch('prototype.models.qp_models.prepared_frames', PreparedFrames()), \
                    patch.object(model, '_frames', side_effect=frames) as prepare:
                media = MediaInput('video', path, 25)
                first = model.answer(media, '', 'What is the length in m?')
                second = model.answer(media, '', 'What is the width in m?')
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(observed, [1, 1])
            self.assertEqual((first.value, second.value), (1, 2))
            self.assertFalse(first.extra['Preparation cache hit'])
            self.assertTrue(second.extra['Preparation cache hit'])
            timings = second.extra['Timing (seconds)']
            self.assertTrue(all(math.isfinite(v) and v >= 0 for v in timings.values()))
            self.assertAlmostEqual(sum(timings[k] for k in ('preparation','generation','parsing')), timings['total'])

    def test_content_and_fps_are_part_of_preparation_identity(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.mp4'
            path.write_bytes(b'abc')
            config = SimpleNamespace(num_frames=16,min_pixels=0,max_pixels=100,backend='api')
            media = MediaInput('video',path,25)
            original = preparation_key(media,config)
            path.write_bytes(b'xyz')
            self.assertNotEqual(original, preparation_key(media,config))
            media.fps = 30
            self.assertNotEqual(original[2],preparation_key(media,config)[2])
