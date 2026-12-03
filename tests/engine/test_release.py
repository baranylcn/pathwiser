"""Tests for model cards, release archives and downloading of pretrained bundles (no network: file:// URLs)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from pathwiser.benchmark.records import ModelDataConfig
from pathwiser.engine import BundleError, Engine
from pathwiser.engine import release as R
from pathwiser.engine.bundle import MANIFEST, save_bundle
from tests.engine.test_engine import MESSAGES, TOPICS, fit_toy, with_fake_encoder


class ReleaseCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.scorers, cls.pipeline = fit_toy(str(cls.root / "cache"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def bundle(self, name: str) -> Path:
        path = self.root / "bundles" / name
        save_bundle(
            path,
            name=name,
            scorers=self.scorers,
            pipeline=self.pipeline,
            preprocessing=ModelDataConfig(),
            data_version="toy",
        )
        return path


class TestModelCard(ReleaseCase):
    def test_card_states_system_threshold_limits_license_and_security(self):
        text = R.model_card(self.bundle("card_a"))
        for part in (
            self.pipeline.system.label,
            f"{self.pipeline.tau:.4f}",
            "## Limits",
            "CC BY-SA 4.0",
            "is not settled",
            "pickle",
            "No large language model",
            "docs/decision-layer.md",
        ):
            self.assertIn(part, text)

    def test_results_table_only_for_the_bundle_whose_results_are_known(self):
        self.assertNotIn("| Evaluation set |", R.model_card(self.bundle("some_other_bundle")))
        with mock.patch.dict(R.RESULTS, {"known": (("a set", 0.5, 0.25),)}):
            self.assertIn("| a set | 0.500 | 0.250 |", R.model_card(self.bundle("known")))

    def test_writing_the_card_does_not_break_the_bundle_checksums(self):
        path = self.bundle("card_b")
        R.write_model_card(path)
        self.assertTrue((path / R.CARD).exists())
        with_fake_encoder(Engine.load(path))  # verification still passes


class TestPack(ReleaseCase):
    def test_packing_is_reproducible_and_keeps_the_layout(self):
        path = self.bundle("pack_a")
        first = R.pack_bundle(path, self.root / "dist" / "one.zip")
        second = R.pack_bundle(path, self.root / "dist" / "two.zip")
        self.assertEqual(first["sha256"], second["sha256"])
        with zipfile.ZipFile(first["file"]) as z:
            names = z.namelist()
        self.assertEqual(names, sorted(names))
        self.assertIn(f"pack_a/{MANIFEST}", names)
        self.assertIn(f"pack_a/{R.CARD}", names)
        self.assertTrue(all(n.startswith("pack_a/") for n in names))

    def test_only_bundles_can_be_packed(self):
        with self.assertRaises(BundleError):
            R.pack_bundle(self.root / "nothing", self.root / "x.zip")


class TestFetch(ReleaseCase):
    def packed(self, name: str) -> tuple[str, str]:
        info = R.pack_bundle(self.bundle(name), self.root / "dist" / f"{name}.zip")
        return Path(info["file"]).resolve().as_uri(), info["sha256"]

    def test_a_downloaded_bundle_loads_and_routes(self):
        url, digest = self.packed("fetch_a")
        dest = self.root / "models_a"
        path = R.fetch_bundle(url, dest, digest, log=lambda s: None)
        self.assertEqual(path, dest / "fetch_a")
        engine = with_fake_encoder(Engine.load(path))
        conditions = [{"id": t, "description": TOPICS[t]} for t in ("pizza", "bank", "flight")]
        self.assertEqual(
            engine.route(current_message=MESSAGES["pizza"], conditions=conditions).selected_condition, "pizza"
        )

    def test_known_names_use_the_registry_and_unknown_urls_need_a_checksum(self):
        url, digest = self.packed("fetch_b")
        with mock.patch.dict(R.KNOWN_BUNDLES, {"fetch_b": {"url": url, "sha256": digest}}):
            R.fetch_bundle("fetch_b", self.root / "models_b", log=lambda s: None)
        self.assertTrue((self.root / "models_b" / "fetch_b" / MANIFEST).exists())
        with self.assertRaises(BundleError):
            R.fetch_bundle(url, self.root / "models_c", log=lambda s: None)

    def test_a_wrong_checksum_unpacks_nothing(self):
        url, _ = self.packed("fetch_c")
        dest = self.root / "models_d"
        with self.assertRaises(BundleError) as cm:
            R.fetch_bundle(url, dest, "0" * 64, log=lambda s: None)
        self.assertIn("checksum mismatch", str(cm.exception))
        self.assertFalse((dest / "fetch_c").exists())

    def test_an_existing_bundle_is_only_replaced_when_asked(self):
        url, digest = self.packed("fetch_d")
        dest = self.root / "models_e"
        R.fetch_bundle(url, dest, digest, log=lambda s: None)
        with self.assertRaises(BundleError):
            R.fetch_bundle(url, dest, digest, log=lambda s: None)
        (dest / "fetch_d" / "stray.txt").write_text("x", encoding="utf-8")
        R.fetch_bundle(url, dest, digest, force=True, log=lambda s: None)
        self.assertFalse((dest / "fetch_d" / "stray.txt").exists())

    def test_unsafe_archives_and_schemes_are_refused(self):
        evil = self.root / "evil.zip"
        with zipfile.ZipFile(evil, "w") as z:
            z.writestr("bundle/../../escape.txt", "x")
        with self.assertRaises(BundleError):
            R.fetch_bundle(evil.resolve().as_uri(), self.root / "models_f", R.sha256_file(evil), log=lambda s: None)
        self.assertFalse((self.root / "escape.txt").exists())
        with self.assertRaises(BundleError):
            R.fetch_bundle("http://example.com/a.zip", self.root / "models_g", "0" * 64, log=lambda s: None)
        with self.assertRaises(BundleError):
            R.fetch_bundle(
                (self.root / "missing.zip").resolve().as_uri(), self.root / "models_h", "0" * 64, log=lambda s: None
            )

    def test_pretrained_downloads_once_then_loads_from_disk(self):
        url, digest = self.packed("fetch_e")
        models = self.root / "models_i"
        with mock.patch.dict(R.KNOWN_BUNDLES, {"fetch_e": {"url": url, "sha256": digest}}):
            first = with_fake_encoder(Engine.pretrained("fetch_e", models))
            with mock.patch.object(R, "_download", side_effect=AssertionError("must not download again")):
                again = with_fake_encoder(Engine.pretrained("fetch_e", models))
        self.assertEqual(first.model_version, again.model_version)


class TestRegistry(unittest.TestCase):
    def test_registered_bundles_point_at_the_release_page_with_a_full_checksum(self):
        self.assertIn("engine-v1", R.KNOWN_BUNDLES)
        for name, spec in R.KNOWN_BUNDLES.items():
            self.assertTrue(spec["url"].startswith(f"{R.RELEASES}/{name}/"), name)
            self.assertRegex(spec["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(spec["size"], 0)

    def test_a_missing_release_asset_explains_itself(self):
        import urllib.error

        error = urllib.error.HTTPError("https://x/y.zip", 404, "Not Found", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=error), self.assertRaises(BundleError) as cm:
            R.fetch_bundle("https://x/y.zip", tempfile.gettempdir(), "0" * 64, log=lambda s: None)
        self.assertIn("published", str(cm.exception))


class TestCommandLine(ReleaseCase):
    def test_pack_and_fetch_commands(self):
        path = self.bundle("cli_a")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(R.main_pack(["--bundle", str(path), "--out", str(self.root / "dist" / "cli_a.zip")]), 0)
        info = json.loads(out.getvalue())
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = R.main_fetch(
                [
                    (self.root / "dist" / "cli_a.zip").resolve().as_uri(),
                    "--sha256",
                    info["sha256"],
                    "--dest",
                    str(self.root / "m_cli"),
                ]
            )
        self.assertEqual(code, 0)
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(R.main_fetch(["cli_does_not_exist"]), 2)


if __name__ == "__main__":
    unittest.main()
