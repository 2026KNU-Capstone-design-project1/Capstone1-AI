from typing import Any
from detector import HAZARDS

HAZARD_POLICIES = {
    "N-06": {
        "hazard": "단부 수직방지망 설치 불량",
        "consequence": "추락 또는 낙하물에 의한 중대재해",
    },
    "N-20": {
        "hazard": "이동식 크레인 작업 시 철제 인양박스 미사용",
        "consequence": "인양물 낙하 및 충돌",
    },
    "N-33": {
        "hazard": "용접기 옆 소화기 미배치",
        "consequence": "화재 발생 시 초기 대응 지연",
    },
    "N-50": {
        "hazard": "지게차 운전자 시야 초과 자재 과적재",
        "consequence": "시야 제한에 따른 충돌 및 전도",
    },
}

for code, value in HAZARDS.items():
    HAZARD_POLICIES.setdefault(
        code,
        {
            "hazard": value[0],
            "consequence": "위험유형별 추가 검토 필요",
        },
    )

def evaluate_additional_hazard(
    hazard: str,
    evidence_context: dict[str, Any] | None,
) -> dict[str, Any]:
    """기존 세 가지 L×S 규칙 외 위험요소의 근거를 정리한다."""

    context = evidence_context or {}

    findings = context.get("spatial_findings") or []
    checks = context.get("rule_checks") or []

    codes = {
        item.get("code")
        for item in findings + checks
        if isinstance(item, dict) and item.get("code")
    }

    yolo_detection = context.get("yolo_detection")

    matched_codes = sorted(
        code for code in codes if code in HAZARD_POLICIES
    )

    if not matched_codes and yolo_detection:
        for code, policy in HAZARD_POLICIES.items():
            if policy["hazard"] == hazard:
                matched_codes = [code]
                break
    confirmed_findings = [
        item for item in findings
        if isinstance(item, dict)
        and item.get("status") == "위험"
        and item.get("hazard") == hazard
    ]

    detected_by_yolo = bool(yolo_detection)
    evidence_status = context.get("evidence_status")

    rule_not_supported = (
        context.get("reason_code") == "rule_not_supported"
        or any(
            check.get("reason_code") == "rule_not_supported"
            for check in checks
            if isinstance(check, dict)
        )
    )

    if (
        evidence_status == "undetermined"
        and detected_by_yolo
        and rule_not_supported
    ):
        evidence_status = "detection_only"

    return {
        "hazard": hazard,
        "rule_codes": matched_codes,
        "evidence_status": evidence_status,
        "yolo_detected": detected_by_yolo,
        "spatial_hazard_detected": bool(confirmed_findings),
        "risk_level": "미확정",
        "risk_score": None,
        "review_required": True,
        "review_reason": (
            "위험 후보는 탐지되었으나 "
            "L×S 산정에 필요한 노출 및 피해 근거 확인 필요"
        ),
        "assessment_method": "evidence_review",
    }