from __future__ import annotations

import unittest

from scripts.export_birdflow_rds import _require_alias


class BirdFlowExportTests(unittest.TestCase):
    def test_metadata_alias_prefers_current_birdflowr_spelling(self) -> None:
        metadata = {
            "birdflowr_version": "current",
            "birdFlowr_version": "legacy",
        }

        value = _require_alias(
            metadata,
            ("birdflowr_version", "birdFlowr_version"),
            name="BirdFlow metadata",
        )

        self.assertEqual(value, "current")

    def test_metadata_alias_accepts_legacy_birdflowr_spelling(self) -> None:
        value = _require_alias(
            {"birdFlowr_version": "legacy"},
            ("birdflowr_version", "birdFlowr_version"),
            name="BirdFlow metadata",
        )

        self.assertEqual(value, "legacy")

    def test_metadata_alias_reports_all_expected_spellings(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "birdflowr_version.*birdFlowr_version",
        ):
            _require_alias(
                {},
                ("birdflowr_version", "birdFlowr_version"),
                name="BirdFlow metadata",
            )


if __name__ == "__main__":
    unittest.main()
