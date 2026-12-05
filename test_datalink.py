import tempfile
import unittest
import zipfile
from http.client import RemoteDisconnected
from pathlib import Path
from unittest.mock import Mock, patch

from ingest import fetch_datalink

REQUEST = {
    "ids": [1457486023639239296],
    "data_release": "Gaia DR4",
    "retrieval_type": "EPOCH_ASTROMETRY",
}


class TransferTests(unittest.TestCase):
    @patch("ingest.time.sleep")
    def test_recovers_from_reset(self, sleep):
        def success():
            with zipfile.ZipFile("product.zip", "w") as bundle:
                bundle.writestr("epoch.xml", "fixture")
            return {"epoch.xml": object()}, "product.zip"

        responses = iter([lambda: (_ for _ in ()).throw(RemoteDisconnected()), success])
        client = Mock()
        client.load_data.side_effect = lambda **kwargs: next(responses)()
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                fetch_datalink(client, REQUEST, Path(tmp)), ["RemoteDisconnected", "ok"]
            )
            self.assertTrue(zipfile.is_zipfile(Path(tmp) / "products.zip"))
        sleep.assert_called_once_with(1)

    @patch("ingest.time.sleep")
    def test_persistent_reset_never_commits(self, sleep):
        client = Mock()
        client.load_data.side_effect = ConnectionResetError()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "three attempts"):
                fetch_datalink(client, REQUEST, Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    @patch("ingest.time.sleep")
    def test_empty_source_not_retried(self, sleep):
        client = Mock()
        client.load_data.return_value = {}, "empty.zip"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "No DataLink products"):
                fetch_datalink(client, REQUEST, Path(tmp))
        sleep.assert_not_called()
