from pathlib import Path
import contextlib
import io
import runpy
import sys
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).with_name("60_publish_hf.py")
ARGS = [
    str(SCRIPT), "--lora-repo", "offline/a", "--gguf-repo", "offline/b",
    "--dataset-repo", "offline/c", "--adapter-dir", "fake",
    "--gguf-q8", "fake-q8.gguf", "--gguf-q4", "fake-q4.gguf",
]


class PublishingTests(unittest.TestCase):
    def setUp(self):
        self.hub = Mock()
        with patch.dict(sys.modules, {"huggingface_hub": self.hub}):
            self.module = runpy.run_path(str(SCRIPT))
        self.client = self.hub.HfApi

    def test_dry_run_without_cards_fails_before_client(self):
        with patch.object(sys, "argv", ARGS + ["--dry-run"]), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                self.module["main"]()
        self.assertEqual(exc.exception.code, 2)
        self.client.assert_not_called()

    def test_card_preview_never_connects(self):
        buf = io.StringIO()
        with patch.object(sys, "argv", ARGS + ["--cards-only", "--dry-run"]), contextlib.redirect_stdout(buf):
            self.module["main"]()
        self.client.assert_not_called()
        self.assertEqual(buf.getvalue().count("[dry-run]"), 2)

    def test_dataset_settings_call(self):
        api = Mock(spec=["update_repo_settings"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.module["publish_dataset"](api, "offline/c")
        api.update_repo_settings.assert_called_once_with(repo_id="offline/c", repo_type="dataset", private=False)


if __name__ == "__main__":
    unittest.main()
