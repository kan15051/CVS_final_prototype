"""Exercise the evidence component through a real Streamlit script session."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from test_evidence import evidence_fixture


SCRIPT = '''
from pathlib import Path
from prototype.media import MediaInput
from prototype.models import Answer
from prototype.evidence_ui import render_evidence
import streamlit as st
render_evidence(MediaInput("image", Path("missing.png")), Answer(
    value=400, unit="cm", evidence=st.session_state["evidence"]))
'''


class EvidenceUITest(unittest.TestCase):
    def run_component(self, evidence):
        app = AppTest.from_string(SCRIPT)
        app.session_state["evidence"] = evidence
        app.run(timeout=15)
        self.assertFalse(app.exception)
        return app

    def test_preview_failure_preserves_calculation(self):
        app = self.run_component(evidence_fixture())
        self.assertTrue(any("preview" in x.value.lower() for x in app.warning))
        self.assertTrue(any("400 cm" in x.value for x in app.markdown))

    def test_fallback_is_prominent_and_has_no_measured_badge(self):
        app = self.run_component(dict(evidence_fixture(), used_fallback=True,
                                      reason="target_not_detected", fallback_kind="prior_same_dimension"))
        self.assertTrue(any("fallback" in x.value.lower() for x in app.warning))
        self.assertFalse(app.success)

    def test_unreadable_prior_gives_an_actionable_input_example(self):
        app = self.run_component(dict(evidence_fixture(), used_fallback=True,
                                      reason="prior_parse_failed", tracks=[], fallback_kind="reference_constant"))
        self.assertTrue(any("length of ruler = 3 m" in x.value for x in app.info))

    def test_main_app_does_not_present_fallback_constant_as_a_numeric_answer(self):
        from prototype.models import Answer
        data = dict(evidence_fixture(), used_fallback=True, reason="prior_parse_failed", tracks=[],
                    fallback_kind="reference_constant")
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.session_state["result"] = {
            "sig": ("stub", None, "", "", "", None),
            "answer": Answer(value=94, unit="cm", raw_text="94 cm (fallback)", evidence=data),
            "seconds": 0.0, "error": None,
        }
        app.run(timeout=15)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].label, "Measurement unavailable")
        self.assertEqual(app.metric[0].value, "—")

    def test_unsupported_model_explicitly_has_no_evidence(self):
        app = self.run_component(None)
        self.assertTrue(any("does not provide" in x.value for x in app.info))
        self.assertFalse(app.success)

    def test_main_app_labels_automatic_reference_answer_as_estimate(self):
        from prototype.models import Answer
        data = dict(evidence_fixture(), calibration_status='assumed_reference_size',
                    automatic_reference={'selected': {'query':'person','assumed_size_m':1.7,
                        'limitation':'Actual height is unknown.'}})
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'))
        app.session_state['result'] = dict(sig=('stub',None,'','','',None),
            answer=Answer(400,'cm',evidence=data),seconds=.01,error=None)
        app.run(timeout=15)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].label,'Estimated answer')
        self.assertTrue(any('assumed reference size' in item.value for item in app.warning))

    def test_supplied_depth_does_not_claim_detection(self):
        app = self.run_component(dict(evidence_fixture(), method="depth_info", tracks=[],
                                      value_si=11.8, prediction=11.8, depth_inputs=[]))
        self.assertTrue(any("supplied depth" in x.value.lower() for x in app.info))
        self.assertFalse(app.success)


if __name__ == "__main__":
    unittest.main()
