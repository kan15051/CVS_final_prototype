"""User-entered reference quantities must not require an equals sign."""
import unittest

from prototype.models.frame_geometry.parse import parse_prior


class PriorParsingTest(unittest.TestCase):
    def test_common_quantity_separators_identify_the_same_reference(self):
        for text in ("length of ruler 3 m", "length of ruler is 3 m",
                     "length of ruler: 3 m", "length of ruler = 3 m"):
            with self.subTest(text=text):
                priors = parse_prior(text)
                self.assertEqual(len(priors), 1)
                self.assertEqual(priors[0]["objects"][0]["query"], "ruler")
                self.assertEqual(priors[0]["value"], 3)
                self.assertEqual(priors[0]["unit"], "m")

    def test_optional_separator_requires_a_known_unit(self):
        for text in ("length of ruler", "length of ruler 3", "length of ruler 3 bananas"):
            with self.subTest(text=text):
                self.assertEqual(parse_prior(text), [])

    def test_timed_explicit_prior_still_parses_value_and_timestamp_separately(self):
        prior = parse_prior("t=1.5 s, boat speed = 3 m/s")[0]
        self.assertEqual(prior["times"], {"t": 1.5})
        self.assertEqual(prior["value"], 3)
        self.assertEqual(prior["objects"][0]["query"], "boat")


if __name__ == "__main__":
    unittest.main()
