import unittest
from streamlit.testing.v1 import AppTest

SCRIPT = '''
from pathlib import Path
import streamlit as st
from prototype.models import Answer
from prototype.media import MediaInput
from prototype.comparison_ui import render_independent_check
original = Answer(15, "cm", raw_text="15")
st.metric("Original answer", "15 cm")
render_independent_check(MediaInput("image",Path("missing.png")), "", "What is the length of the boat in cm?",
                         "", original, ("qp:fake",))
'''


class ComparisonUITest(unittest.TestCase):
    def test_failed_measurement_keeps_original_and_does_not_compare_fallback(self):
        app = AppTest.from_string(SCRIPT).run(timeout=15)
        self.assertFalse(app.exception)
        app.button[0].click().run(timeout=15)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value,'15 cm')
        self.assertFalse(any(x.label=='Relative disagreement' for x in app.metric))
        self.assertTrue(any('unavailable' in x.value.lower() for x in app.warning))

    def test_success_displays_both_answers_and_disagreement(self):
        from prototype.models import Answer
        from test_evidence import evidence_fixture
        app = AppTest.from_string(SCRIPT)
        app.session_state['geometry_check'] = {
            'key':(('qp:fake',),15,'cm','15'),
            'outcome':{'answer':Answer(400,'cm',evidence=evidence_fixture()),'error':None,
                       'comparison':{'relative_disagreement':.9625,'reason':None}},
        }
        app.run(timeout=15)
        self.assertFalse(app.exception)
        values = {x.label:x.value for x in app.metric}
        self.assertEqual(values['Original model answer'],'15 cm')
        self.assertEqual(values['Independent estimate'],'400 cm')
        self.assertIn('Relative disagreement',values)


if __name__ == '__main__':
    unittest.main()
