import unittest

from ids_web_injection import DETECTORS, InjectionDetector, Request


def signature(*matches):
    def detect(value, size, *_):
        return int(value[:size] in matches)

    return detect


class WebInjectionInspectionTest(unittest.TestCase):
    def setUp(self):
        self.detector = InjectionDetector.__new__(InjectionDetector)
        self.detector.sqli = signature()
        self.detector.xss = signature()

    def test_sql_alert_in_path_requires_agreement_with_entire_path(self):
        request = Request(b"/media/notice")
        self.detector.sqli = signature(b"notice")
        self.assertEqual(self.detector.inspect(request).matches, ())
        self.detector.sqli = signature(b"notice", b"/media/notice")
        self.assertEqual(self.detector.inspect(request).matches, (DETECTORS[1],))

    def test_numeric_query_list_does_not_hide_signals_in_other_fields(self):
        self.detector.sqli = signature(b"10-25-30-45", b"notice")
        query = b"/metrics?timings=10-25-30-45"
        self.assertEqual(self.detector.inspect(Request(query)).matches, ())
        self.assertEqual(self.detector.inspect(Request(query + b"&note=notice")).matches, (DETECTORS[1],))
        body = Request(query, b"timings=10-25-30-45", "application/x-www-form-urlencoded")
        self.assertEqual(self.detector.inspect(body).matches, (DETECTORS[1],))

    def test_xss_can_inspect_normalized_path_with_original_boundaries(self):
        self.detector.xss = signature(b"/docs/subfolder/report")
        request = Request(b"/docs/subfolder%252Freport")
        self.assertEqual(self.detector.inspect(request).matches, (DETECTORS[0],))


if __name__ == "__main__":
    unittest.main()
