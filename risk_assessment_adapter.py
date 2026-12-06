"""BE /assess request -> evidence contexts -> conservative risk assessments.

No third-party dependencies. The module distinguishes detection/rule *claims* from
verified exposure, protection and severity. A one-frame missing-person rule is not
proof of absence. Confidence is a detector score, not risk probability.

Public API: build_evidence_context(payload), assess_evidence(evidence, verified_conditions),
process_be_payload(payload, verified_conditions).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
from pathlib import Path
from typing import Any

CONFIDENCE_REVIEW_THRESHOLD = 0.5  # provisional screening threshold, not a risk threshold
VALID_SOURCES = {'human_review', 'validated_relation_engine'}
VALID_SEVERITIES = {1, 2, 3}

HAZARD_RULES = {
    'guardrail': {
        'name': '안전난간 미설치', 'required_evidence': ['안전난간 설치·유효성', '작업자 접근·노출 상태', '예상 피해 중대성'],
        'recommended_action': '단부 접근 가능성, 안전난간 유효성, 추락 높이 및 예상 피해를 영상 또는 현장 점검으로 확인',
        'mitigation': '평가 결과에 따라 적정 안전난간 설치·보강 및 접근 통제를 검토',
    },
    'vertical_net': {
        'name': '단부 수직방지망 설치 불량', 'required_evidence': ['수직방지망 설치 및 결함 상태', '단부 접근·작업자 노출', '예상 피해 중대성'],
        'recommended_action': '수직방지망의 고정·연속성 및 단부 접근·작업자 노출, 예상 피해를 추가 점검',
        'mitigation': '수직방지망을 적정하게 보강하고 단부 접근을 통제하는 방안 검토',
    },
    'forklift_signal': {
        'name': '지게차 신호수 미배치', 'required_evidence': ['지게차 작업 및 운행 상태', '신호수 배치 확인(시야 밖·가림 포함)', '작업자 접근·노출', '예상 피해 중대성'],
        'recommended_action': '연속 영상 및 현장 기록으로 지게차 운행, 신호수 필요 여부·실제 배치, 시야 가림, 접근 상태 확인',
        'mitigation': '필요한 유도·신호 체계와 작업자 동선 분리 등 안전 조치 검토',
    },
}
CODE_TO_TYPE = {'N-06': 'vertical_net', 'N-49': 'forklift_signal'}
NAME_TO_TYPE = {
    '단부 수직방지망 설치 불량': 'vertical_net',
    '지게차 신호수 미배치': 'forklift_signal',
    '굴착부 안전난간 미설치': 'guardrail',
}


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _bbox_dict(bbox: Any) -> dict[str, float] | None:
    """Normalize XYWH dict or XYWH array. No inference about XYXY format."""
    if isinstance(bbox, dict):
        vals = [bbox.get(k) for k in ('x', 'y', 'width', 'height')]
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        vals = list(bbox)
    else:
        return None
    if not all(_finite_number(x) for x in vals):
        return None
    x, y, w, h = vals
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1 and x + w <= 1 + 1e-6 and y + h <= 1 + 1e-6):
        return None
    return dict(zip(('x', 'y', 'width', 'height'), (float(x), float(y), float(w), float(h))))


def _iou(a: Any, b: Any) -> float:
    a, b = _bbox_dict(a), _bbox_dict(b)
    if a is None or b is None:
        return 0.0
    x1 = max(a['x'], b['x']); y1 = max(a['y'], b['y'])
    x2 = min(a['x'] + a['width'], b['x'] + b['width'])
    y2 = min(a['y'] + a['height'], b['y'] + b['height'])
    overlap = max(0., x2-x1) * max(0., y2-y1)
    area_a = a['width'] * a['height']; area_b = b['width'] * b['height']
    return overlap / (area_a + area_b - overlap) if overlap else 0.0


def _confidence_valid(v: Any) -> bool:
    return _finite_number(v) and 0 <= v <= 1


def _hazard_type(item: dict[str, Any]) -> str | None:
    htype = item.get('hazard_type')
    if isinstance(htype, str) and htype.strip():
        return htype
    code = item.get('code')
    if code in CODE_TO_TYPE:
        return CODE_TO_TYPE[code]
    name = item.get('hazard')
    if isinstance(name, str):
        return NAME_TO_TYPE.get(name.strip())
    return None


def _detection_issues(det: dict[str, Any]) -> list[str]:
    issues = []
    if _bbox_dict(det.get('bbox')) is None:
        issues.append('탐지 bbox 누락 또는 정규화 XYWH 범위 오류')
    c = det.get('confidence')
    if not _confidence_valid(c):
        issues.append('탐지 confidence 누락 또는 값 오류')
    elif c < CONFIDENCE_REVIEW_THRESHOLD:
        issues.append(f'탐지 confidence가 임시 검토 임계값({CONFIDENCE_REVIEW_THRESHOLD}) 미만')
    if not isinstance(det.get('hazard'), str) or not det['hazard'].strip() or not isinstance(det.get('evidence'), str) or not det['evidence'].strip():
        issues.append('위험요소 설명 또는 시각 근거 문장 누락')
    if _hazard_type(det) not in HAZARD_RULES:
        issues.append('위험요소 평가 규칙 미등록')
    return issues


def _verified_acceptable(extra: Any) -> bool:
    return (isinstance(extra, dict) and extra.get('verified') is True
            and extra.get('source') in VALID_SOURCES
            and isinstance(extra.get('evidence_reference'), str)
            and bool(extra['evidence_reference'].strip()))


def _likelihood(extra: dict[str, Any]) -> int | None:
    return {('controlled', 'effective'): 1,
            ('accessible', 'incomplete'): 2,
            ('direct', 'none'): 3}.get((extra.get('exposure'), extra.get('protection')))


def _new_context(index: int | None, det: dict[str, Any] | None, finding: dict[str, Any] | None, finding_index: int | None) -> dict[str, Any]:
    item = det if det is not None else finding or {}
    htype = _hazard_type(item)
    rule = HAZARD_RULES.get(htype, {})
    reasons = _detection_issues(det) if det is not None else []
    if det is None:
        reasons.append('YOLO 미탐지: 관계 규칙 주장만으로 위험 상태를 확정할 수 없음')
        if htype not in HAZARD_RULES:
            reasons.append('위험요소 평가 규칙 미등록')
    reasons.append('노출·방호·중대성에 대한 검증된 조건이 없음')
    return {
        'detection_index': index,
        'detection_id': det.get('detection_id') if det is not None else None,
        'finding_index': finding_index if det is None else None,
        'finding_code': finding.get('code') if det is None and finding is not None else None,
        'origin': 'detection' if det is not None else 'relation_only',
        'hazard_type': htype,
        'hazard': item.get('hazard'),
        'location': det.get('location') if det is not None else None,
        'visual_evidence': det.get('evidence') if det is not None else None,
        'bbox': copy.deepcopy(item.get('bbox')),
        'detection_confidence': det.get('confidence') if det is not None else None,
        'linked_relation_findings': [],
        'linked_objects': [],
        'relation_checks': [],
        'derived_observations': [],
        'required_evidence': copy.deepcopy(rule.get('required_evidence', [])),
        'evidence_sufficiency': '미확정',
        'review_reasons': reasons,
    }


def build_evidence_context(payload: dict[str, Any]) -> dict[str, Any]:
    """Merge detection and relation findings. Link only with credible identity evidence.

    Priority: explicit related_detection_ids -> hazard type/name plus strong bbox IoU.
    Checks.agrees_with_model supports review but is NOT sufficient to establish identity.
    Unmatched findings become distinct relation_only contexts; no hazard gets silently lost.
    """
    if not isinstance(payload, dict):
        raise TypeError('입력은 JSON 객체여야 합니다.')
    detections = payload.get('detections', [])
    relations = payload.get('relations') or {}
    if not isinstance(relations, dict):
        raise ValueError('relations는 객체여야 합니다.')
    findings = relations.get('findings', [])
    objects = relations.get('objects', [])
    checks = relations.get('checks', [])
    spatial = relations.get('relations', [])
    if any(not isinstance(v, list) for v in (detections, findings, objects, checks, spatial)):
        raise ValueError('detections와 relations 내 배열 필드는 배열이어야 합니다.')
    for group_name, items in (('detections', detections), ('findings', findings), ('objects', objects), ('checks', checks), ('relations', spatial)):
        if any(not isinstance(x, dict) for x in items):
            raise ValueError(f'{group_name}에는 객체만 들어갈 수 있습니다.')

    warnings: list[str] = []
    contexts: list[dict[str, Any]] = []
    id_to_index: dict[str, int] = {}
    object_map: dict[int, dict[str, Any]] = {}
    for obj in objects:
        oid = obj.get('id')
        if type(oid) is not int or oid in object_map:
            warnings.append('관계 객체 ID 누락·중복·유형 오류')
        else:
            object_map[oid] = obj
    for idx, det in enumerate(detections):
        det_id = det.get('detection_id')
        if det_id is not None:
            if not isinstance(det_id, str) or not det_id.strip() or det_id in id_to_index:
                raise ValueError(f'detections[{idx}].detection_id 중복 또는 오류')
            id_to_index[det_id] = idx
        contexts.append(_new_context(idx, det, None, None))

    def attach(ctx: dict[str, Any], finding: dict[str, Any], fidx: int, method: str | None) -> None:
        ctx['linked_relation_findings'].append(copy.deepcopy(finding))
        if method:
            ctx['derived_observations'].append({'kind': 'relation_link', 'method': method, 'finding_code': finding.get('code')})
        for oid in finding.get('objects', []):
            if type(oid) is int and oid in object_map:
                obj = object_map[oid]
                if not any(o.get('id') == oid for o in ctx['linked_objects']):
                    ctx['linked_objects'].append(copy.deepcopy(obj))
                if _confidence_valid(obj.get('confidence')) and obj['confidence'] < CONFIDENCE_REVIEW_THRESHOLD:
                    ctx['review_reasons'].append(f'관계 객체 ID {oid}의 신뢰도({obj["confidence"]})가 낮음')
            else:
                ctx['review_reasons'].append(f'관계 결과[{fidx}]의 객체 ID {oid}를 찾을 수 없음')
        for check in checks:
            if check.get('code') == finding.get('code') and check.get('hazard') == finding.get('hazard'):
                ctx['relation_checks'].append(copy.deepcopy(check))
        ctx['derived_observations'].append({'kind': 'rule_claim', 'code': finding.get('code'),
                                            'status': finding.get('status'), 'type': finding.get('type'),
                                            'note': '공간 관계 엔진의 판정 주장으로, 검증된 노출·방호 조건은 아님'})
        if finding.get('type') == '결여' or finding.get('missing'):
            ctx['review_reasons'].append('결여 판정은 촬영 범위 밖·가림·시간적 미관측 가능성을 확인해야 함')

    for fidx, finding in enumerate(findings):
        f_type = _hazard_type(finding)
        explicit = finding.get('related_detection_ids')
        target: int | None = None
        method: str | None = None
        if explicit is not None:
            if (isinstance(explicit, list) and len(explicit) == 1 and isinstance(explicit[0], str)
                    and explicit[0] in id_to_index):
                candidate = id_to_index[explicit[0]]
                if f_type == contexts[candidate]['hazard_type']:
                    target, method = candidate, 'explicit_detection_id'
            if target is None:
                warnings.append(f'관계 결과[{fidx}]: 명시적 연결 ID/유형 불일치, 자동 연결하지 않음')
        else:
            candidates = []
            for idx, ctx in enumerate(contexts[:len(detections)]):
                if not f_type or ctx['hazard_type'] != f_type or ctx['hazard'] != finding.get('hazard'):
                    continue
                overlap = _iou(ctx['bbox'], finding.get('bbox'))
                if overlap >= 0.5:
                    candidates.append((overlap, idx))
            # A unique strong spatial + hazard match; ambiguous matches are not linked.
            if len(candidates) == 1:
                target, method = candidates[0][1], 'hazard_and_bbox_iou'
            elif len(candidates) > 1:
                warnings.append(f'관계 결과[{fidx}]: 동일 위험요소와 bbox가 겹치는 탐지가 여러 개이므로 연결 보류')
        if target is None:
            if explicit is None and not any('관계 결과[' + str(fidx) + ']' in w for w in warnings):
                warnings.append(f'관계 결과[{fidx}]: 대응 YOLO 탐지 없음, 별도 평가 대상으로 생성')
            ctx = _new_context(None, None, finding, fidx)
            attach(ctx, finding, fidx, None)
            contexts.append(ctx)
        else:
            attach(contexts[target], finding, fidx, method)

    return {
        'assessment_id': payload.get('assessment_id'),
        'site_info': copy.deepcopy(payload.get('site_info') or {}),
        'work_info': copy.deepcopy(payload.get('work_info') or {}),
        'source': copy.deepcopy(payload.get('source') or {}),
        'evidence_contexts': contexts,
        'unlinked_relation_findings': [copy.deepcopy(ctx['linked_relation_findings'][0]) for ctx in contexts if ctx['origin'] == 'relation_only'],
        'integration_warnings': warnings,
        'relation_metadata': {
            'evaluation_status': relations.get('evaluation_status'),
            'reason_code': relations.get('reason_code'),
            'continuity': copy.deepcopy(relations.get('continuity', [])),
            'spatial_relations': copy.deepcopy(spatial),
        },
    }


def assess_evidence(evidence: dict[str, Any], verified_conditions: dict[Any, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Apply the existing L/S matrix only to independently verified conditions.

    verified_conditions keys: detection index int, or 'finding:<index>' for
    relation_only contexts. Verified flag alone is not sufficient: source and
    evidence_reference must also exist; these metadata are not themselves proof.
    """
    verified = verified_conditions or {}
    if not isinstance(verified, dict):
        raise TypeError('verified_conditions는 dict여야 합니다.')
    result = copy.deepcopy(evidence)
    assessments = []
    for ctx in result.get('evidence_contexts', []):
        index = ctx.get('detection_index')
        key = index if index is not None else f"finding:{ctx['finding_index']}"
        extra = verified.get(key)
        reasons = list(dict.fromkeys(ctx.get('review_reasons') or []))
        # A weak/invalid observation cannot be made reliable by a metadata flag.
        blockers = []
        if ctx['origin'] == 'detection':
            blockers.extend(_detection_issues({
                'bbox': ctx.get('bbox'), 'confidence': ctx.get('detection_confidence'),
                'hazard': ctx.get('hazard'), 'evidence': ctx.get('visual_evidence'),
                'hazard_type': ctx.get('hazard_type'),
            }))
        elif _bbox_dict(ctx.get('bbox')) is None:
            blockers.append('관계 전용 위험의 bbox 누락 또는 형식 오류')
        if ctx.get('hazard_type') not in HAZARD_RULES:
            blockers.append('위험요소 평가 규칙 미등록')
        if ctx['origin'] == 'relation_only':
            for obj in ctx.get('linked_objects', []):
                if not _confidence_valid(obj.get('confidence')) or obj['confidence'] < CONFIDENCE_REVIEW_THRESHOLD:
                    blockers.append('관계 전용 판단의 기반 객체 신뢰도가 낮거나 알 수 없음')
        likelihood = severity = None
        if blockers:
            reasons.append('탐지·관계 정보 검증 실패로 자동 산정 보류')
        elif not _verified_acceptable(extra):
            reasons.append('별도의 검증된 노출·방호·중대성 조건이 없어 위험도 미확정')
        else:
            likelihood = _likelihood(extra)
            s = extra.get('severity')
            severity = s if type(s) is int and s in VALID_SEVERITIES else None
            if likelihood is None:
                reasons.append('노출·방호 조합이 기존 L 기준과 일치하지 않음')
            if severity is None:
                reasons.append('검증된 중대성 S(1~3)가 없음')
        complete = likelihood is not None and severity is not None
        if complete:
            score = likelihood * severity
            level = '하' if score <= 2 else '중' if score <= 4 else '상'
            reasons = []
            status, sufficiency = '평가 완료', '충분'
        else:
            likelihood = severity = score = None
            level, status, sufficiency = '미확정', '추가 확인 필요', '미확정'
        ctx['review_reasons'] = list(dict.fromkeys(reasons))
        ctx['evidence_sufficiency'] = sufficiency
        rule = HAZARD_RULES.get(ctx.get('hazard_type'), {})
        assessments.append({
            'detection_index': index, 'detection_id': ctx.get('detection_id'),
            'finding_index': ctx.get('finding_index'), 'finding_code': ctx.get('finding_code'),
            'origin': ctx['origin'], 'hazard': ctx.get('hazard'), 'hazard_type': ctx.get('hazard_type'),
            'likelihood': likelihood, 'severity': severity, 'risk_score': score, 'risk_level': level,
            'assessment_status': status, 'evidence_sufficiency': sufficiency,
            'assessment_basis': ({'source': extra['source'], 'evidence_reference': extra['evidence_reference'],
                                  'exposure': extra['exposure'], 'protection': extra['protection'],
                                  'severity': severity} if complete else None),
            'review_reasons': ctx['review_reasons'],
            'recommended_action': rule.get('mitigation') if complete else rule.get('recommended_action', '위험요소별 평가 규칙 및 현장 근거 확인'),
        })
    result['assessments'] = assessments
    return result


def process_be_payload(payload: dict[str, Any], verified_conditions: dict[Any, dict[str, Any]] | None = None) -> dict[str, Any]:
    return assess_evidence(build_evidence_context(payload), verified_conditions)


def main() -> None:
    parser = argparse.ArgumentParser(description='BE /assess JSON → evidence_context → 위험도 평가')
    parser.add_argument('input_json', help='입력 JSON 파일')
    parser.add_argument('--verified-json', help='선택: 검증 조건 JSON. 탐지 번호("0") 또는 "finding:1"')
    parser.add_argument('--output', default='risk_assessment_result.json')
    args = parser.parse_args()
    payload = json.loads(Path(args.input_json).read_text(encoding='utf-8'))
    verified = None
    if args.verified_json:
        raw = json.loads(Path(args.verified_json).read_text(encoding='utf-8'))
        if not isinstance(raw, dict) or any(not (str(k).isdigit() or re.fullmatch(r'finding:\d+', str(k))) for k in raw):
            raise ValueError('검증 조건 키는 "0" 또는 "finding:1" 형식이어야 합니다.')
        verified = {int(k) if str(k).isdigit() else k: v for k, v in raw.items()}
    output = process_be_payload(payload, verified)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'결과 저장: {args.output}; 위험요소 {len(output["assessments"])}건')

if __name__ == '__main__':
    main()
