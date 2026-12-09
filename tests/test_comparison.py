import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from prototype.models import Answer
from prototype.media import MediaInput
from prototype.models.frame_geometry.detections import cache_path, pack_detections


class ComparisonTest(unittest.TestCase):
    def test_common_units_and_no_fallback_comparison(self):
        from prototype.comparison import compare_answers
        raw = Answer(400,'cm',raw_text='400 cm')
        geo = Answer(4,'m',evidence={'used_fallback':False})
        result = compare_answers(raw,geo,'What is the length of the boat in m?')
        self.assertAlmostEqual(result['relative_disagreement'],0)
        geo.evidence['used_fallback'] = True
        self.assertIsNone(compare_answers(raw,geo,'What is the length of the boat in m?')['relative_disagreement'])

    def test_unknown_or_incompatible_units_are_not_compared(self):
        from prototype.comparison import compare_answers
        for unit in (None,'seconds','m/s'):
            result = compare_answers(Answer(3,unit),Answer(4,'m',evidence={'used_fallback':False}),
                                     'What is the length of the boat in m?')
            self.assertIsNone(result['relative_disagreement'])

    def test_real_geometry_check_preserves_raw_answer_and_model_slot(self):
        from prototype.comparison import run_geometry_check
        from prototype.runtime import ModelSlot
        raw = Answer(15,'cm',raw_text='15',extra={'model_id':'external-model'})
        with TemporaryDirectory() as directory, patch.dict('os.environ',{'FRAME_GEOMETRY_CACHE':directory}):
            media = MediaInput('image',Path(directory)/'image.png')
            media.path.write_bytes(b'cache-key-only')
            boxes = np.array([[[[10,10,50,20]],[[130,80,160,90]]]],dtype=float)
            cache_path(media.path,['boat','ruler']).write_bytes(pack_detections(
                {'queries':['boat','ruler'],'width':200,'height':120},
                {'boxes':boxes,'scores':np.full((1,2,1),.9),'frame_idx':np.array([0])}))
            slot = ModelSlot()
            slot.name,slot.model = 'qp:existing', object()
            loaded = slot.model
            with patch.object(ModelSlot,'unload',side_effect=AssertionError('Must preserve QP model')):
                outcome = run_geometry_check(media,'length of ruler = 3 m',
                                             'What is the length of the boat in cm?','',raw)
            self.assertIsNone(outcome['error'])
            self.assertAlmostEqual(outcome['answer'].value,400)
            self.assertEqual(raw.value,15)
            self.assertEqual(raw.raw_text,'15')
            self.assertEqual(raw.extra,{'model_id':'external-model'})
            self.assertIs(slot.model,loaded)
            self.assertEqual(slot.name,'qp:existing')

    def test_failed_check_keeps_original_answer(self):
        from prototype.comparison import run_geometry_check
        raw = Answer(15,'cm',raw_text='15')
        result = run_geometry_check(MediaInput('image',Path('missing')), '',
                                    'What is the length of the boat in cm?','',raw)
        self.assertIsNone(result['comparison']['relative_disagreement'])
        self.assertEqual(raw.raw_text,'15')


if __name__ == '__main__':
    unittest.main()
