from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class EvaluationUITest(unittest.TestCase):
    def test_gt_keeps_original_unit_when_question_is_edited(self):
        root = Path(__file__).resolve().parents[1]
        script = f'''
from pathlib import Path
from unittest.mock import patch
import runpy
import pandas as pd
from prototype.models import Answer
import streamlit as st
rows = pd.DataFrame([dict(id=1,video_id='fixture',inference_type='SS',video_type='test',
    video_source='controlled',fps=25,prior='length of ruler = 10 cm',depth_info='',
    question='What is the length of the wood in cm?',ground_truth_posterior=9.9)])
st.session_state['question_1'] = 'What is the length of the wood in m?'
st.session_state['result'] = dict(sig=('stub','val:1','length of ruler = 10 cm',
    'What is the length of the wood in m?','',25.0),
    answer=Answer(.099,'m'),seconds=.1,error=None)
with patch('prototype._paths.QUANTIPHY_ROOT',Path({str(root)!r})), \
     patch('prototype.dataset.load_validation',return_value=rows), \
     patch('prototype.dataset.local_validation_videos',return_value={{'fixture':Path('fixture.mp4')}}), \
     patch('prototype.media.browser_playable',return_value='https://example.com/video.mp4'), \
     patch('prototype.runtime.ModelSlot.gpu_status',return_value=None):
    runpy.run_path({str(root / 'app.py')!r},run_name='__main__')
'''
        app = AppTest.from_string(script).run(timeout=15)
        self.assertFalse(app.exception)
        values = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(values['Ground truth'], '9.9 cm')
        self.assertEqual(values['MRA'], '1')
        self.assertTrue(any('higher is better' in caption.value for caption in app.caption))
        self.assertTrue(any('compared in cm' in caption.value for caption in app.caption))
