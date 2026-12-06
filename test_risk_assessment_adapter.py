import copy
import json
import unittest
from pathlib import Path
from risk_assessment_adapter import build_evidence_context, process_be_payload

SAMPLE = json.loads(Path(__file__).with_name('be_sample_input.json').read_text(encoding='utf-8'))

class RiskAssessmentTests(unittest.TestCase):
    def test_original_stays_unconfirmed(self):
        result = process_be_payload(SAMPLE)
        self.assertEqual(result['assessments'][0]['risk_level'], '미확정')
        self.assertEqual(len(result['unlinked_relation_findings']), 1)
        self.assertEqual(result['evidence_contexts'][0]['linked_relation_findings'], [])

    def test_id_link_matching_type(self):
        data = copy.deepcopy(SAMPLE)
        data['detections'][0]['detection_id'] = 'D-1'
        data['relations']['findings'][0]['related_detection_ids'] = ['D-1']
        data['relations']['findings'][0]['hazard_type'] = 'guardrail'
        result = process_be_payload(data)
        self.assertEqual(len(result['evidence_contexts'][0]['linked_relation_findings']), 1)
        self.assertEqual(result['assessments'][0]['risk_level'], '미확정')

    def test_relation_type_mismatch_unlinked(self):
        data = copy.deepcopy(SAMPLE)
        data['detections'][0]['detection_id'] = 'D-1'
        data['relations']['findings'][0].update(related_detection_ids=['D-1'], hazard_type='vertical_net')
        self.assertEqual(len(build_evidence_context(data)['unlinked_relation_findings']), 1)

    def test_verified_three_high(self):
        conditions = {0: dict(verified=True, source='human_review', evidence_reference='현장 점검 기록 001', exposure='direct', protection='none', severity=3)}
        result = process_be_payload(SAMPLE, conditions)
        a = result['assessments'][0]
        self.assertEqual((a['likelihood'], a['severity'], a['risk_score'], a['risk_level']), (3,3,9,'상'))
        self.assertEqual(result['evidence_contexts'][0]['evidence_sufficiency'], '충분')

    def test_verified_moderate(self):
        conditions = {0: dict(verified=True, source='validated_relation_engine', evidence_reference='검증 결과 REL-32', exposure='accessible', protection='incomplete', severity=2)}
        self.assertEqual(process_be_payload(SAMPLE, conditions)['assessments'][0]['risk_level'], '중')

    def test_bad_or_unverified_does_not_score(self):
        for cond in [dict(verified=True, exposure='direct', protection='none', severity=3),
                     dict(verified=False, source='human_review', evidence_reference='ref', exposure='direct', protection='none', severity=3),
                     dict(verified=True, source='human_review', evidence_reference='ref', exposure='direct', protection='none', severity=4)]:
            self.assertIsNone(process_be_payload(SAMPLE, {0:cond})['assessments'][0]['risk_score'])

    def test_invalid_bbox_blocks_even_with_verified(self):
        data = copy.deepcopy(SAMPLE)
        data['detections'][0]['bbox']['x'] = 2
        cond = {0: dict(verified=True, source='human_review', evidence_reference='ref', exposure='direct', protection='none', severity=3)}
        self.assertIsNone(process_be_payload(data, cond)['assessments'][0]['risk_score'])

    def test_duplicate_detection_id_rejected(self):
        data = copy.deepcopy(SAMPLE)
        data['detections'] = [dict(data['detections'][0], detection_id='D-1'), dict(data['detections'][0], detection_id='D-1')]
        with self.assertRaises(ValueError):
            build_evidence_context(data)

if __name__ == '__main__':
    unittest.main()

# Integration tests for the actual /assess payload (N-06 / N-49).
ACTUAL = json.loads(Path(__file__).with_name('be_assess_request_actual.json').read_text(encoding='utf-8'))

class ActualAssessRequestTests(unittest.TestCase):
    def test_two_unique_assessments(self):
        output = process_be_payload(ACTUAL)
        self.assertEqual(len(output['assessments']), 2)
        self.assertEqual({a['hazard_type'] for a in output['assessments']}, {'vertical_net', 'forklift_signal'})

    def test_n06_detection_linked_to_object_and_check(self):
        ctx = process_be_payload(ACTUAL)['evidence_contexts'][0]
        self.assertEqual(ctx['origin'], 'detection')
        self.assertEqual(ctx['linked_relation_findings'][0]['code'], 'N-06')
        self.assertEqual(ctx['linked_objects'][0]['id'], 0)
        self.assertTrue(ctx['relation_checks'][0]['agrees_with_model'])
        self.assertEqual(ctx['derived_observations'][0]['method'], 'hazard_and_bbox_iou')

    def test_n49_relation_only_with_missing_and_low_confidence(self):
        output = process_be_payload(ACTUAL)
        ctx = output['evidence_contexts'][1]
        self.assertEqual(ctx['origin'], 'relation_only')
        self.assertEqual(ctx['finding_index'], 1)
        self.assertEqual(ctx['finding_code'], 'N-49')
        self.assertEqual(ctx['linked_objects'][0]['confidence'], 0.256)
        self.assertTrue(any('결여 판정' in r for r in ctx['review_reasons']))
        self.assertTrue(any('신뢰도' in r for r in ctx['review_reasons']))

    def test_no_invented_risk_values(self):
        output = process_be_payload(ACTUAL)
        for assessment in output['assessments']:
            self.assertIsNone(assessment['likelihood'])
            self.assertIsNone(assessment['severity'])
            self.assertIsNone(assessment['risk_score'])
            self.assertEqual(assessment['risk_level'], '미확정')

    def test_does_not_mutate_actual_input(self):
        data = copy.deepcopy(ACTUAL)
        process_be_payload(data)
        self.assertEqual(data, ACTUAL)

    def test_wrong_hazard_cannot_link_on_bbox_alone(self):
        data = copy.deepcopy(ACTUAL)
        data['relations']['findings'][0]['hazard'] = '지게차 신호수 미배치'
        output = process_be_payload(data)
        self.assertEqual(output['evidence_contexts'][0]['linked_relation_findings'], [])
        self.assertEqual(len(output['assessments']), 3)

    def test_ambiguous_duplicate_detections_do_not_merge(self):
        data = copy.deepcopy(ACTUAL)
        data['detections'].append(copy.deepcopy(data['detections'][0]))
        result = process_be_payload(data)
        self.assertEqual(len(result['assessments']), 4)  # ambiguity: 2 detections + 2 relation-only findings
        self.assertEqual(result['evidence_contexts'][0]['linked_relation_findings'], [])
        self.assertEqual(result['evidence_contexts'][1]['linked_relation_findings'], [])
        self.assertTrue(any('여러 개' in s for s in result['integration_warnings']))

    def test_object_bbox_format_is_xywh_array(self):
        from risk_assessment_adapter import _bbox_dict, _iou
        obj = ACTUAL['relations']['objects'][0]
        self.assertIsNotNone(_bbox_dict(obj['bbox']))
        self.assertGreater(_iou(obj['bbox'], ACTUAL['detections'][0]['bbox']), 0.5)

    def test_verified_n06_can_score_but_weak_n49_stays_pending(self):
        conditions = {
            0: {'verified': True, 'source': 'human_review', 'evidence_reference': '검증된 가상 현장 기록', 'exposure': 'direct', 'protection': 'none', 'severity': 3},
            'finding:1': {'verified': True, 'source': 'human_review', 'evidence_reference': '검증된 가상 현장 기록', 'exposure': 'direct', 'protection': 'none', 'severity': 3},
        }
        result = process_be_payload(ACTUAL, conditions)
        self.assertEqual(result['assessments'][0]['risk_score'], 9)
        self.assertIsNone(result['assessments'][1]['risk_score'])
