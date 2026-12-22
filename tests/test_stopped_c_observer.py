import unittest
from types import SimpleNamespace
from unittest.mock import patch
from stopped_c_observer import evaluate_stopped_c


class ObserverEntry(unittest.TestCase):
    def test_native_root_refused_before_reading_anything(self):
        with (patch("stopped_c_observer.os.geteuid",return_value=0),
              patch("stopped_c_observer._file_bytes",side_effect=AssertionError("read"))):
            with self.assertRaisesRegex(PermissionError,"evaluator_required"):
                evaluate_stopped_c(None)

    def test_missing_supervised_stopped_lease(self):
        with (patch("stopped_c_observer.os.geteuid",return_value=34),
              patch("stopped_c_observer.os.getuid",return_value=34),
              patch("stopped_c_observer.os.getgid",return_value=35),
              patch("stopped_c_observer.os.getegid",return_value=35),
              patch("stopped_c_observer._file_bytes",side_effect=AssertionError("read"))):
            with self.assertRaisesRegex(PermissionError,"missing_stop"):
                evaluate_stopped_c(SimpleNamespace(stopped=lambda:None))
