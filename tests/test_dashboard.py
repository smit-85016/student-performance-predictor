"""Run from the project folder with python -m unittest discover -s tests."""
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=45).run()
        self.assertFalse(self.app.exception)

    def click(self, key):
        self.app.button(key=key).click().run()
        self.assertFalse(self.app.exception)

    def result(self):
        return "".join(item.proto.body for item in self.app.get("html")
                       if 'role="status"' in item.proto.body)

    def test_examples_and_reset(self):
        for sample, expected in [("sample_a", "Likely to pass"), ("sample_b", "Likely to fail")]:
            self.click(sample)
            self.assertEqual(self.result(), "")
            self.click("predict_button")
            self.assertIn(expected, self.result())
        self.click("reset")
        self.assertEqual([field.value for field in self.app.number_input], [None] * 3)
        self.assertEqual(self.result(), "")

    def test_invalid_hours_clear_previous_prediction(self):
        self.click("sample_b")
        self.click("predict_button")
        self.assertIn("Likely to fail", self.result())
        self.app.number_input(key="Study_Hours").set_value(82.0).run()
        self.assertIn("between 0 and 24", self.app.error[0].value)
        self.assertEqual(self.result(), "")

    def test_missing_and_out_of_range_values(self):
        self.click("predict_button")
        self.assertIn("all three fields", self.app.warning[0].value)
        for field, value in [("Attendance", 101.0), ("Previous_Score", -1.0)]:
            self.click("sample_a")
            self.app.number_input(key=field).set_value(value).run()
            self.click("predict_button")
            self.assertTrue(self.app.error)
            self.assertEqual(self.result(), "")


if __name__ == "__main__":
    unittest.main()
