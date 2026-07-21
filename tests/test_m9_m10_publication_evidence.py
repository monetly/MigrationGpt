from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_publication_evidence_matches_locked_source_reports() -> None:
    publication = _load("docs/research/M9_M10_PUBLICATION_EVIDENCE.json")
    m9c = _load("docs/research/M9C_MECHANISM_ABLATION.json")
    m9d = _load("docs/research/M9D_MULTISOURCE_DEVELOPMENT.json")
    m10 = _load("docs/research/M10_EXTERNAL_COHORT_AUDIT.json")
    m10b = _load("docs/research/M10B_EXTERNAL_CONFIRMATION.json")

    mechanism = publication["layers"]["mechanism_ablation"]
    assert (
        mechanism["mean_s2_nll_improvement"]
        == m9c["contrasts"]["genuine_vs_shuffled"]["summary"]["s2_nll"]["mean"]
    )

    multisource = publication["layers"]["multisource_development"]
    assert multisource["selected_arm"] == m9d["selected_prospective_arm"]
    assert (
        multisource["mean_s2_nll_improvement_vs_m8"]
        == m9d["arm_contrasts_vs_m8"]["all_three"]["summary"]["s2_nll"]["mean"]
    )

    assert m10["model_scoring_started"] is False
    external = publication["layers"]["independent_external_confirmation"]
    assert external["eligible_birds"] == m10b["eligible_birds"]
    assert external["mean_s2_nll_improvement"] == m10b["summary"]["s2_nll"]["mean"]
    assert (
        external["one_sided_exact_binomial_sign_p"]
        == m10b["summary"]["s2_nll"]["paired_test"]["one_sided_positive_p"]
    )
    assert m10b["gate"]["passed"] is True
