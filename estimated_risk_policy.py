from typing import Any

POLICY_VERSION = "draft-v1"

DEFAULT_LIKELIHOOD = 2

POLICY_GROUPS = {
    "추락 및 개구부": {
        2: ["N-01", "N-02"],
        3: ["N-03", "N-04", "N-05", "N-06", "N-07"],
    },

    "낙하물 및 적재": {
        2: [
            "N-11", "N-13", "N-14", "N-15",
            "N-43", "N-44",
        ],
        3: ["N-17", "N-20"],
    },

    "차량 및 건설기계": {
        3: [
            "N-18", "N-19",
            "N-21", "N-22", "N-23", "N-24",
            "N-25", "N-26", "N-27", "N-28",
            "N-29", "N-30",
            "N-45", "N-46", "N-47",
            "N-48", "N-49", "N-50",
        ],
    },

    "환기 및 화재": {
        2: [
            "N-31", "N-33", "N-35",
            "N-36", "N-37", "N-39",
        ],
        3: [
            "N-32", "N-34", "N-38", "N-40",
        ],
    },

    "구조물 붕괴": {
        3: ["N-41", "N-42"],
    },
}

def risk_level_from_score(score: int) -> str:
    """L×S 점수를 HIGH / MEDIUM / LOW로 변환."""
    if score in (6, 9):
        return "HIGH"

    if score in (3, 4):
        return "MEDIUM"

    if score in (1, 2):
        return "LOW"

    raise ValueError(f"지원하지 않는 위험점수: {score}")


def build_estimated_policies() -> dict[str, dict[str, Any]]:
    """위험 유형별 기준을 위험코드별 정책으로 변환."""
    policies = {}

    for category, severity_groups in POLICY_GROUPS.items():
        for severity, codes in severity_groups.items():
            for code in codes:
                if code in policies:
                    raise ValueError(
                        f"위험코드 중복 등록: {code}"
                    )

                likelihood = DEFAULT_LIKELIHOOD
                score = likelihood * severity

                policies[code] = {
                    "category": category,
                    "likelihood": likelihood,
                    "severity": severity,
                    "risk_score": score,
                    "level": risk_level_from_score(score),
                    "policy_version": POLICY_VERSION,
                    "assessment_method": "policy_estimation",
                }

    return policies

ESTIMATED_RISK_POLICIES = build_estimated_policies()

def get_estimated_risk(
    code: str,
    *,
    evidence_detected: bool = False,
) -> dict[str, Any] | None:
    """
    위험코드별 추정 위험등급을 반환한다.

    실제 YOLO 또는 공간관계 탐지 근거가 없는 경우
    추정등급을 반환하지 않는다.

    code: N-01 등 위험코드
    evidence_detected: 위험 탐지 근거 존재 여부
    """
    if not evidence_detected:
        return None

    policy = ESTIMATED_RISK_POLICIES.get(code)

    if policy is None:
        return None

    return {
        "hazard_code": code,
        "risk_category": policy["category"],
        "likelihood": policy["likelihood"],
        "severity": policy["severity"],
        "risk_score": policy["risk_score"],
        "display_risk_level": policy["level"],
        "risk_level_source": "estimated",
        "display_status": "추정 위험도 · 검토 필요",
        "review_required": True,
        "assessment_method": "policy_estimation",
        "policy_version": POLICY_VERSION,
        "assumptions": {
            "likelihood": "작업자 노출 가능성을 L=2로 가정",
            "severity": "위험코드별 피해 심각도 정책 초안",
        },
    }

def get_estimated_risk_for_codes(
    codes: list[str],
    *,
    evidence_detected: bool = False,
) -> dict[str, Any] | None:
    """
    여러 위험코드 중 추정 위험등급이 가장 높은
    정책을 반환한다.

    하나의 위험 후보에 여러 코드가 연결된 경우를 대비.
    """
    results = []

    for code in codes:
        result = get_estimated_risk(
            code,
            evidence_detected=evidence_detected,
        )
        if result is not None:
            results.append(result)

    if not results:
        return None

    return max(
        results,
        key=lambda result: result["risk_score"],
    )
