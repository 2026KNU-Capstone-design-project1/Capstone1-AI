from typing import Any

HAZARD_TYPE_MAP = {
    "N-01": "work_platform",
    "N-02": "work_platform",
    "N-03": "opening",
    "N-04": "opening",
    "N-05": "guardrail",
    "N-07": "guardrail",
}

CONSEQUENCE_MAP = {
    "guardrail": "fatal",
    "opening": "fatal",
    "work_platform": "serious",
}


def build_rule_inputs(
    item: dict[str, Any],
    frame: dict[str, Any],
):
    hazard = item.get("hazard")
    findings = item.get("spatial_findings") or []
    checks = item.get("rule_checks") or []
    status = item.get("evidence_status")

    confirmed_codes = {
        f.get("code")
        for f in findings
        if isinstance(f, dict)
        and f.get("hazard") == hazard
        and f.get("status") == "위험"
    }

    confirmed_codes.update(
        c.get("code")
        for c in checks
        if isinstance(c, dict)
        and c.get("hazard") == hazard
        and c.get("status") == "hazard"
    )

    code = next(
        (
            c for c in sorted(confirmed_codes)
            if c in HAZARD_TYPE_MAP
        ),
        None,
    )

    if code is None:
        return None, None, None

    hazard_type = HAZARD_TYPE_MAP[code]

    if status not in {"matched", "spatial_only"}:
        return None, None, None

    objects = frame.get("spatial_objects") or []
    present_codes = {
        obj.get("code")
        for obj in objects
        if isinstance(obj, dict)
    }

    visibility = "partial"

    if hazard_type == "guardrail":
        features = {
            "edge_detected": True,
            "visibility": visibility,
            "guardrail_present": False,
            "guardrail_continuous": None,
            "guardrail_protects_edge": None,
            "alternative_protection": None,
            "violation_suspected": True,
        }

    elif hazard_type == "opening":
        features = {
            "opening_detected": True,
            "visibility": visibility,
            "cover_present": code == "N-03",
            "guardrail_present": (
                "SO-01" in present_codes
                if "SO-01" in present_codes else None
            ),
            "protection_complete": False,
            "violation_suspected": True,
        }

    else:
        features = {
            "visibility": visibility,
            "platform_present": True,
            "gap_detected": True,
            "fastening_confirmed": None,
            "violation_suspected": True,
        }

    evidence = {
        "hazard_type": hazard_type,
        "worker_exposure": None,
        "expected_consequence": CONSEQUENCE_MAP[hazard_type],
        "evidence_sufficient": False,
        "critical_hazard_confirmed": False,
    }

    return hazard_type, features, evidence