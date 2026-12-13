import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ids_auth_logs import Failure, analyze, detect, parse_gitea, parse_grafana
from ids_dashboard_data import RunStore


AT = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)


def grafana_record(**fields):
    line = {"t": AT.isoformat(), "logger": "context", "msg": "Request Completed", "method": "POST",
            "handler": "/login", "path": "/login", "status": 401, "remote_addr": "192.0.2.9",
            "errorMessageID": "password-auth.failed"}
    return json.dumps({**line, **fields})


def gitea_record(seconds, client="[2001:db8::4]:44771"):
    stamp = (AT + timedelta(seconds=seconds)).strftime("%Y/%m/%d %H:%M:%S")
    return (f"{stamp} routers/web/auth/auth.go:317:SignInPost() [W] "
            f"Failed authentication attempt for test from {client}: user's password is invalid")


class AuthLogTest(unittest.TestCase):
    def test_grafana_requires_explicit_password_failure_on_the_login_route(self):
        self.assertEqual(parse_grafana(grafana_record()), Failure("grafana", "192.0.2.9", AT))
        self.assertIsNone(parse_grafana(grafana_record(status=200)))
        self.assertIsNone(parse_grafana(grafana_record(handler="/api/user")))
        self.assertIsNone(parse_grafana(grafana_record(errorMessageID="auth.unauthorized")))
        text = ('logger=context msg="Request Completed" method=POST path=/login status=401 '
                'remote_addr=192.0.2.9 t=2026-12-10T13:00:00+03:00 errorMessageID=password-auth.failed')
        self.assertEqual(parse_grafana(text), Failure("grafana", "192.0.2.9", AT))

    def test_gitea_uses_the_authentication_result_not_the_http_status(self):
        failure = gitea_record(0)
        self.assertEqual(parse_gitea(failure), Failure("gitea", "2001:db8::4", AT))
        self.assertIsNone(parse_gitea(failure.replace("SignInPost()", "SSHAuth()")))
        self.assertIsNone(parse_gitea("2026/12/10 10:00:00 HTTPRequest [I] router: completed "
                                     "POST /user/login for 192.0.2.9:44771, 200 OK"))

    def test_detection_is_causal_separate_per_application_and_rearms_after_a_gap(self):
        times = (0, 10, 15, 20, 60, 60, 180, 183, 184, 185, 186)
        events = [Failure("grafana", "192.0.2.9", AT + timedelta(seconds=seconds)) for seconds in times]
        events += [Failure("gitea", "192.0.2.9", AT + timedelta(seconds=seconds)) for seconds in (0, 2, 15, 18)]
        events += [Failure("grafana", "192.0.2.10", AT) for _ in range(4)]
        self.assertEqual([event.at for event in detect(events[::-1], 60, 5)],
                         [AT + timedelta(seconds=seconds) for seconds in (60, 186)])

    def test_report_is_readable_in_dashboard_without_inventing_flow_fields(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "gitea.log"
            source.write_text("\n".join(gitea_record(second) for second in range(5)), encoding="utf-8")
            output = root / "results/auth"
            self.assertEqual(analyze({"gitea": source}, output, 60, 5), 1)
            store = RunStore(root / "results")
            run, = store.discover()
            result = store.snapshot(run)
            self.assertEqual(result["summary"]["alerts"], 1)
            self.assertIsNone(result["summary"]["packets"])
            self.assertIsNone(result["summary"]["flows"])
            self.assertEqual(result["alerts"]["rows"][0]["src_ip"], "2001:db8::4")
            with (output / "alerts.csv").open(newline="", encoding="utf-8") as file:
                row, = csv.DictReader(file)
            self.assertEqual(row["detectors"], "auth_bruteforce_gitea")


if __name__ == "__main__":
    unittest.main()
