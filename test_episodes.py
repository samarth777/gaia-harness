import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from episodes import BENCH, ROOT, Episode, demo, fingerprint, read, run, score
from ingest import verify
from science import OrbitAnalysis, broadening, companion_mass, residual_plot

PLANET = "81821b28c3a3"
BINARY = "96428ba5acfc"
ARTIFACT = "5f59d3d49dd8"
SIGNALS = read(BENCH / "signals.json")
RULES = read(BENCH / "rubrics.json")


class EpisodeTests(unittest.TestCase):
    def test_gate_budget_and_citations(self):
        e = Episode(SIGNALS[BINARY], "followup", calls=5, observations=0)
        e.step({"tool": "inspect_spectra"})
        self.assertFalse(e.history[-1]["result"]["available"])
        e.step({"tool": "request_observation", "kind": "multi_epoch_spectroscopy"})
        self.assertFalse(e.history[-1]["result"]["available"])
        with self.assertRaises(ValueError):
            e.step(
                {"verdict": "binary_impostor", "reason": "guess", "evidence": ["e1"]}
            )
        e.step({"tool": "physics"})
        left = e.remaining["compute"]
        e.step({"tool": "physics"})
        self.assertTrue(e.history[-1]["cached"])
        self.assertEqual(e.remaining["compute"], left)
        e.step({"tool": "physics"})
        with self.assertRaises(ValueError):
            e.step({"tool": "physics"})

    def test_no_future_or_private_evidence(self):
        s = {**SIGNALS[BINARY], "snapshot_date": "2020-01-01"}
        e = Episode(s, "followup")
        e.step({"tool": "inspect_case"})
        e.step({"tool": "request_observation", "kind": "multi_epoch_spectroscopy"})
        self.assertFalse(e.history[-1]["result"]["available"])
        visible = json.dumps(e.state())
        for secret in (s["source_id"], RULES[BINARY]["reference"], "ASOI-40"):
            self.assertNotIn(secret, visible)

    def test_binary_and_artifact_both_stages(self):
        for k in (BINARY, ARTIFACT):
            for stage in ("initial", "followup"):
                t = run(SIGNALS[k], stage, demo, (12, 18, 1), 10)
                self.assertTrue(score(t, RULES[k])["rubric_pass"])

    def test_reviewed_train_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            for folder in ("data", "benchmark", "observations"):
                shutil.copytree(ROOT / folder, bundle / folder)
            signals = read(bundle / "benchmark/signals.json")
            signals[BINARY]["split"] = "train"
            (bundle / "benchmark/signals.json").write_text(json.dumps(signals))
            cli = [sys.executable, str(ROOT / "episodes.py"), "--dataset", str(bundle)]
            path = bundle / "trace.json"
            subprocess.run(
                cli + ["run", "--case", BINARY, "--output", str(path)],
                check=True,
                capture_output=True,
            )
            t = read(path)["episodes"][1]
            reviewed = bundle / "review.json"
            reviewed.write_text(json.dumps([fingerprint(t)]))
            rows = [
                json.loads(line)
                for line in subprocess.check_output(
                    cli + ["export", str(path), "--reviewed", str(reviewed)]
                ).splitlines()
            ]
            self.assertEqual(len(rows), len(t["actions"]))
            self.assertEqual(rows[-1]["target"], t["submission"])
            self.assertEqual(rows[-1]["input"]["remaining"], t["remaining"])

    def test_chat_adapter_vision(self):
        from chat_adapter import messages

        state = {
            "task": "test",
            "history": [{"result": {"mime": "image/png", "base64": "abc"}}],
        }
        self.assertNotIn("abc", json.dumps(messages(state, False)))
        self.assertIn("data:image/png;base64,abc", json.dumps(messages(state, True)))

    def test_external_adapter(self):
        code = """import json,sys
s=json.load(sys.stdin)
print(json.dumps({'tool':'inspect_case'} if not s['history'] else {'verdict':'abstain','reason':'Insufficient evidence','evidence':['e1']}))"""
        t = run(SIGNALS[BINARY], "initial", [sys.executable, "-c", code], (2, 2, 0), 5)
        self.assertEqual(t["status"], "valid")
        t = run(
            SIGNALS[BINARY],
            "initial",
            [sys.executable, "-c", "print('oops')"],
            (2, 2, 0),
            5,
        )
        self.assertEqual(t["status"], "invalid")

    def test_integrity_export_and_replay(self):
        verify()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            cli = [sys.executable, str(ROOT / "episodes.py")]
            subprocess.run(
                cli + ["run", "--output", str(path), "--case", BINARY],
                capture_output=True,
                check=True,
            )
            subprocess.run(cli + ["replay", str(path)], capture_output=True, check=True)
            log = read(path)
            review = Path(tmp) / "review.json"
            review.write_text(json.dumps([fingerprint(t) for t in log["episodes"]]))
            out = subprocess.check_output(
                cli + ["export", str(path), "--reviewed", str(review)]
            )
            self.assertEqual(out, b"")  # development examples cannot leak into training
            log["episodes"][0]["split"] = "train"
            path.write_text(json.dumps(log))
            self.assertNotEqual(
                subprocess.run(
                    cli + ["replay", str(path)], capture_output=True
                ).returncode,
                0,
            )


class MeasurementTests(unittest.TestCase):
    def test_independence_and_reference_fit(self):
        epoch = ROOT / "observations/epochs.xml"
        rv = ROOT / "observations/rv.csv"
        a = OrbitAnalysis(epoch, SIGNALS[PLANET]["source_id"], None)
        self.assertAlmostEqual(
            a.independent("astrometry")[0]["period_days"], 581.3, delta=15
        )
        only_rv = OrbitAnalysis(None, None, rv)
        self.assertEqual(only_rv.independent("rv")[0]["count"], 23)
        self.assertEqual(len(only_rv.independent("rv")[0]["offsets_kms"]), 3)
        a.rv_file = rv
        j = a.joint()
        self.assertAlmostEqual(j["period_days"], 571.3, delta=11.43)
        self.assertAlmostEqual(companion_mass(j, 0.644), 11.8, delta=2)
        self.assertEqual(len(a.compare()["predicted_rv_chi2_by_node"]), 2)
        diag = a.diagnostics()
        self.assertEqual(len(diag["points"]), 93)
        self.assertTrue(residual_plot(diag["points"])["base64"].startswith("iVBOR"))

    def test_spectral_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "order.csv"
            pixels = np.arange(500)
            template = 1 - sum(
                0.3 * np.exp(-0.5 * ((pixels - k) / 2) ** 2)
                for k in (100, 155, 233, 375)
            )
            flux = 0.6 * np.roll(template, -9) + 0.4 * np.roll(template, 12)
            with path.open("w") as f:
                w = csv.writer(f)
                w.writerow(("wavelength_nm", "flux", "template_flux", "sigma"))
                w.writerows(
                    zip(600 * np.exp(pixels * 1e-5), flux, template, np.full(500, 0.01))
                )
            peaks = broadening(path)["candidate_peaks_kms"]
            for expect in (-27, 36):
                self.assertTrue(any(abs(p - expect) < 4 for p in peaks))


if __name__ == "__main__":
    unittest.main()
