# Capstone1-AI

### 객체 간 공간 관계와 탐지 불확실성을 고려한 건설현장 시설물 위험성 평가 시스템

경북대학교 컴퓨터학부 **observer** 팀이 ㈜버넥트와 함께 진행한 2026년 산학협력 프로젝트의 AI 저장소입니다.

본 프로젝트는 건설현장 사진·영상에서 위험요소를 탐지하고, **객체 간 공간 관계와 탐지 불확실성을 고려하여 위험성을 평가한 뒤, LLM과 RAG를 활용해 위험성 평가 보고서를 자동 생성하는 시스템**입니다.

단순히 위험 객체가 존재하는지 탐지하는 것을 넘어, 안전시설의 설치 상태와 주변 객체 간 관계를 분석하고, 판단 근거가 부족한 경우에는 평가를 보류하여 관리자 검토로 연결합니다.

---

## 1. 프로젝트 개요

건설현장에서는 바디캠, CCTV, 순찰 로봇 등을 통해 다양한 영상이 수집되고 있지만, 위험요소를 확인하고 위험도를 평가하며 보고서를 작성하는 작업은 여전히 수작업에 의존하는 경우가 많습니다.

본 시스템은 이러한 과정을 자동화하기 위해 다음 기능을 제공합니다.

- **위험 탐지:** YOLO11n을 이용한 위험 상태 45종 및 일반 객체 73종 탐지
- **영상 분석:** 0.5초 간격 프레임 분석, 같은 위험을 사건으로 묶어 대표 장면 1장 선정
- **공간 관계 분석:** 객체의 포함·중첩·인접·이격 관계를 활용한 위험 판단 (34개 위험 유형)
- **불확실성 처리:** 근거 부족, 가림, 미탐지 등에 따른 판단 보류
- **위험도 평가:** 발생 가능성(L) × 피해 심각도(S)를 통한 위험등급 산정
- **RAG 기반 보고서:** 안전 기준 및 관련 법령을 검색하여 Qwen3 4B 기반 보고서 생성
- **종합 분석:** 위험등급 분포, 위험유형별·구역별 통계 및 우선 조치 항목 집계
- **API 연동:** FastAPI를 통해 Backend 및 Frontend 서비스와 연결

## 2. 시스템 아키텍처

```text
[사용자 웹 / 모바일]
         │
         ▼
[Backend / Amazon S3]
  영상 업로드 및 데이터 관리
         │  POST /predict/video {video_id, video_url(S3 presigned URL)}
         ▼
[YOLO 영상 분석 서버 / ai_server.py]
  ├─ 0.5초 간격 프레임 추출
  ├─ YOLO11n 위험 상태 탐지 (45종)
  ├─ YOLO11n 일반 객체 탐지 (73종) + 공간 관계 규칙
  ├─ 사건 묶기(2초) 및 대표 프레임 추출
  └─ 장면별 results(detections + relations) 반환
         │  Backend가 장면별 results로 /assess 요청 생성
         │  (YOLO 후보 우선, 없으면 공간 관계 '위험' 후보 사용 — 같은 정책을 Backend에서도 적용)
         ▼
[위험성 평가 서버 / main.py]
  ├─ 규칙 기반 위험 판단
  ├─ L × S 위험도 평가
  ├─ 위험 코드별 안전 지식 검색
  ├─ 위험성 평가 기준 검색
  └─ 관련 법령 RAG
         │
         ▼
[Qwen3 4B / Ollama]
  개별 위험성 평가 보고서 생성
         │
         ▼
[종합 보고서 모듈]
  위험등급·유형·구역별 통계
         │
         ▼
[Backend / Frontend]
  대시보드 · 보고서 · 조치 이력
```

AI 서버는 기능별로 분리되어 있습니다.

| 서버 | 주요 파일 | 역할 |
|---|---|---|
| 영상 분석 서버 | `ai_server.py` | YOLO 탐지, 공간 관계 분석, 사건 묶기·대표 프레임, 위험 후보 선택(`assessment_requests`) |
| 위험성 평가 서버 | `main.py` | 규칙 평가, 위험도 산정, RAG·LLM 보고서 생성 및 통계 집계 |

## 3. 핵심 AI 기술

### 3.1 YOLO11n 기반 위험 탐지

두 개의 YOLO11n 모델을 사용합니다. 아래는 test 세트 성능입니다.

| 모델 | 클래스 | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| 위험 상태 탐지 | 45종 | 91.71% | 81.30% | 86.19% | 89.04% | 81.24% |
| 일반 객체 탐지 | 73종 | 93.06% | 89.98% | 91.49% | 93.32% | 82.36% |

학습 데이터는 AI Hub의 **건설 현장 위험 상태 판단 데이터**를 사용했습니다.

| 모델 | 전체 | Train | Val | Test |
|---|---:|---:|---:|---:|
| 위험 상태 | 8,388 | 5,869 | 1,263 | 1,256 (위험 575 + 정상 681) |
| 일반 객체 | 10,251 | 7,175 | 1,539 | 1,537 |

- **데이터 분할 (`split_data.py`):** 같은 현장 사진이 학습·시험에 섞이지 않도록 **현장 단위**(이미지 ID에서 프레임 번호를 뗀 값)로 묶고, 상황 코드별 비율을 맞춰 70/15/15로 나눴습니다 (seed 42, 현장 1,437 / 311 / 311). 두 모델 모두 test와 train·val의 이미지·현장 겹침은 0건입니다.
- **라벨 변환:** 위험 상태는 시설물 범위의 위험 코드(N-xx) 45개를 클래스로 쓰고 정상(Y) 사진은 빈 라벨로 포함했습니다 (`convert_to_yolo.py`). 객체는 다각형 라벨을 박스로 바꿨습니다 (`convert_objects_to_yolo.py`).
- **학습 설정:** YOLO11n, 50 epoch(patience 20), batch 16, 640px, Apple M4(MPS)에서 학습했습니다 (위험 상태 약 6.0시간, 객체 약 7.6시간). 학교 GPU는 추론(서비스)에만 사용합니다.

영상 분석 시 기본적으로 0.5초 간격으로 프레임을 추출하며, 2초 이내에 동일한 위험이 반복 탐지되면 하나의 사건으로 묶습니다. 이후 사건별로 신뢰도가 가장 높은 프레임을 대표 장면으로 선정합니다 (신뢰도가 없는 규칙 사건은 처음 잡힌 프레임). 대표 장면이 아닌 프레임은 바로 메모리에서 지워 긴 영상도 메모리를 적게 사용합니다.

| 신뢰도 기준 | 값 |
|---|---|
| 위험 상태 YOLO | 0.5 (`AI_CONF`, `--conf`) |
| 일반 객체 YOLO (관계 표시용) | 0.25 |
| 공간 관계 보완에 쓰는 객체 (`RULE_MIN_CONF`) | 0.5 |

### 3.2 객체 간 공간 관계 분석

객체 탐지 결과의 바운딩박스를 이용해 다음 관계를 계산합니다 (`spatial_relations.py`). 거리는 두 박스 테두리 사이 최소 거리를 화면 대각선으로 나눈 값입니다 (가로·세로 비율 보정).

- **포함:** 작은 박스의 80% 이상이 큰 박스 안에 위치 (`CONTAIN = 0.8`)
- **중첩:** 두 박스가 조금이라도 겹침
- **인접:** 두 박스 사이 거리가 화면 대각선의 5% 이하 (`ADJACENT = 0.05`)
- **이격:** 그 외

추가로 IoU, 위/아래 위치, 난간·펜스 같은 연속 객체의 끊김(조각 사이 간격이 화면 너비의 2% 초과, `GAP_BREAK = 0.02`)도 계산합니다.

공간 관계 기반 위험 판단 규칙은 34개 위험 유형을 대상으로 구성하였으며, 규칙 유형은 다음과 같습니다.

| 유형 | 설명 | 예 | 수 |
|---|---|---|---:|
| 상태 객체 | 불량 상태로 라벨된 시설물·객체 탐지 | 안전난간 미설치 단부 → N-05 | 12 |
| 결여 | 있어야 할 안전시설이 확인되지 않음 | 개구부인데 안전난간·덮개 없음 → N-04 | 16 |
| 위험 인접 | 함께 있으면 안 되는 객체가 가까이 있음 (거리 ≤ 0.15, `NEAR`) | 용접기 옆 단열재 → N-34 | 6 |

실제 서비스에서는 **YOLO 탐지 결과를 우선 사용하고, 탐지되지 않은 위험 후보를 공간 관계 규칙으로 보완하는 정책** (`yolo_first_spatial_fallback`)을 적용했습니다.

- 프레임에 YOLO 위험 후보가 하나라도 있으면 YOLO 후보만 사용합니다.
- YOLO 후보가 없을 때만 공간 관계 규칙의 '위험' 후보를 사용합니다 (객체 신뢰도 0.5 이상).
- 판단 불가이거나 위험 근거가 없는 항목은 경보하지 않습니다.
- AI 서버는 이 정책을 적용한 `/assess` 요청을 `assessment_requests`로 함께 반환합니다 (`detection_adapter.py`, `recall_priority.py`). 이때 규칙 후보는 규칙에 쓰인 객체를 감싸는 bbox를 쓰고, `confidence: 0.0`은 "YOLO 신뢰도 없음"을 뜻합니다.
- 서비스의 Backend는 장면별 `results`(`detections` + `relations`)를 받아 같은 정책(YOLO 우선, 없으면 공간 관계 '위험' 후보)으로 위험 후보를 고릅니다.

> 평가 코드(`evaluation/`)에서는 이 정책을 **E**로 표기합니다 (A YOLO 단독, D 교집합, E YOLO 우선·공간 관계 보완, F 합집합). 팀 보고서·발표에서는 같은 정책을 **C 정책**으로 부릅니다.

### 3.3 탐지 불확실성 처리

영상만으로 충분한 판단 근거를 확보할 수 없는 경우 위험 상태를 단정하지 않습니다.

공간 관계 규칙은 판단 결과와 그 원인을 함께 기록합니다.

| 판단 상태 (`evaluation_status`) | 원인 (`reason_code`) |
|---|---|
| `hazard` | `rule_matched` — 규칙 조건 충족 |
| `no_hazard` | `condition_not_met` — 필요한 객체는 있으나 조건 불충족 |
| `not_evaluable` | `rule_not_supported` (규칙 없음) / `missing_objects` (필요 객체 미탐지) / `insufficient_evidence` (근거 부족) |

AI Hub 시험 이미지에서 판단 보류는 131건이며, 이 중 119건은 규칙 미지원, 12건은 필요 객체 미탐지였습니다.

가림, 미탐지, 규칙 미지원, 필요한 관계 정보 부족 등이 발생하면 `판단 불가` 또는 `미확정` 상태로 처리하고 추가 확인이 필요함을 표시합니다.

### 3.4 위험도 평가

발생 가능성(L)과 피해 심각도(S)를 각각 1~3점으로 평가합니다.

```text
위험도 R = Likelihood(L) × Severity(S)
```

| 위험도 점수 | 등급 |
|---|---|
| 1~2 | 하 |
| 3~4 | 중 |
| 6~9 | 상 |
| 근거 부족 | 미확정 |

규칙 평가 결과와 위험도 산정 근거가 충분한 경우에만 구조화된 위험도 평가를 수행하며, 불확실한 경우에는 추가 검토가 필요함을 표시합니다.

### 3.5 RAG 및 Qwen3 기반 보고서 생성

**Qwen3 4B**를 이용해 개별 위험성 평가 보고서를 생성합니다.

RAG에는 다음 데이터를 사용합니다.

| 데이터 | 용도 |
|---|---|
| `risk_data_clean.csv` | 위험성 평가 기준 검색 |
| `data/hazard_knowledge.json` | 위험 코드별 안전 기준 및 개선대책 |
| `data/law_articles.json` | 관련 법령 검색 |

보고서에는 위험내용, 예상 재해유형, 위험도 판단 근거, 관련 안전 기준, 법적사항, 개선대책 및 추가 확인사항 등이 포함됩니다.

위험성 평가 결과를 LLM이 임의로 변경하지 않도록 규칙 기반 판단을 우선하며, 관련 법령은 공식 출처와 시행일 등 검증 상태를 확인해 사용합니다.

### 3.6 종합 위험성 평가 보고서

여러 개별 평가 결과를 집계하여 다음 정보를 제공합니다.

- 전체 위험성 평가 건수
- 위험등급별 분포
- 위험유형별·작업구역별 통계
- 고위험 요소 및 우선 조치 항목
- 개별 위험 상세 결과
- 종합 분석 및 관리 권고

통계는 Python에서 계산하며, 종합 보고서 설명문은 검증된 집계 결과를 기준으로 구성합니다.

## 4. 성능 평가

AI Hub 시험 이미지 1,256장을 대상으로 YOLO 단독 방식과 최종 위험 후보 선택 정책을 비교했습니다.

| 평가 지표 | YOLO 단독 | 최종 정책 (YOLO 우선·공간 관계 보완) |
|---|---:|---:|
| Accuracy | 89.97% | 93.79% |
| Precision | 96.47% | 94.22% |
| Recall | 80.87% | 90.78% |
| F1-score | 87.98% | 92.47% |
| False Positive Rate | 2.35% | 3.67% |

최종 정책은 YOLO 단독 대비 **재현율 9.91%p, F1-score 4.49%p 향상**을 기록했습니다. 결과와 비교 스크립트는 `evaluation/results/recall_priority/comparison.csv`, `evaluation/README_recall_priority.md`에 있습니다.

정밀도와 오경보율에서는 일부 손실이 발생했지만, 건설현장 안전관리에서 위험을 놓치지 않는 것이 중요하다고 판단하여 재현율을 우선했습니다.

이미지 지문(dHash) 검사에서 test의 약 4.2%가 train과 거의 같은 사진이었습니다 (AI Hub에서 같은 장면이 다른 현장 번호로 나뉜 경우). 이 유사 이미지를 뺀 1,203장에서도 최종 정책의 재현율은 90.28%였습니다.

추가로 학습에 쓰지 않은 이미지로 구성한 6분 시나리오 영상(1080p, 30fps)에서는 위험 상황 3건을 모두 탐지했으며, 정상 구간 오탐은 0건이었습니다.

| 처리 속도 | 노트북 (Apple M4, MPS) | 학교 GPU (RTX A6000) |
|---|---:|---:|
| 5초 테스트 영상 | 3.3초 | 0.3초 |
| 8.8초 영상 | – | 약 1.0초 |
| 사진 1장 (위험+객체+관계) | – | 0.12~0.18초 |

단, 이는 구성된 시험 데이터와 시나리오에 대한 결과로, 모든 실제 건설현장에서 동일한 성능을 보장하지는 않습니다.

## 5. 기술 스택

| 구분 | 기술 |
|---|---|
| Language | Python |
| Object Detection | YOLO11n, Ultralytics, PyTorch |
| Image / Video Processing | OpenCV |
| Spatial Reasoning | Bounding Box Geometry, Rule-based Analysis |
| Risk Assessment | Rule-based Evaluation, L × S Risk Matrix |
| LLM | Qwen3 4B |
| LLM Runtime | Ollama |
| RAG | TF-IDF, Cosine Similarity, Keyword Search |
| API Framework | FastAPI, Pydantic, Uvicorn |
| Training | Apple M4 (MPS) |
| GPU (추론) | NVIDIA RTX A6000 |
| GPU Job Scheduling | Slurm |
| Storage | Amazon S3 (presigned URL) |
| Deployment | AWS EC2, 학교 GPU 서버 |
| Integration | SSH Port Forwarding, ngrok |

## 6. 프로젝트 구조

```text
Capstone1-AI/
├── split_data.py              # 현장 단위 train/val/test 분할
├── convert_to_yolo.py         # 위험 상태 라벨 변환
├── convert_objects_to_yolo.py # 객체 라벨 변환
├── train_yolo.py              # YOLO 학습·평가
│
├── ai_server.py               # YOLO 영상 분석 API
├── detector.py                # YOLO 객체 탐지, 결과 JSON 형식
├── detect_video.py            # 영상 분석 및 사건 묶기
├── spatial_relations.py       # 공간 관계 분석·위험 규칙
├── detection_adapter.py       # 탐지 결과 → 평가 요청 변환
├── evidence_fusion.py         # 탐지·관계 근거 결합
├── evidence_quality.py        # 판단 근거 품질 평가
├── evidence_context.py        # 관측 근거 정리
├── recall_priority.py         # YOLO 우선·공간 관계 보완 정책
├── send_result.py             # 결과 JSON 형식 검사·백엔드 전송
│
├── main.py                    # 위험성 평가 FastAPI
├── schemas.py                 # 공통 데이터 스키마
├── rule_engine.py             # 위험 판단 규칙
├── risk_pipeline.py           # 규칙·위험도 평가 연결
├── risk_assessment.py         # L × S 위험도 산정
├── assessment_pipeline.py     # 평가 파이프라인
├── risk_assessment_adapter.py # /assess 요청 → 근거 정리 → 보수적 위험도 평가
├── risk_rule_mapping.py       # 위험 코드(N-xx) → 위험 유형 매핑
├── hazard_risk_policy.py      # 위험 코드별 위험 내용·예상 재해
├── estimated_risk_policy.py   # 위험 코드 그룹별 추정 발생 가능성(L) 정책
│
├── rag_test.py                # RAG 및 Qwen 보고서 생성
├── law_rag.py                 # 법령 검색
├── apply_law_rag.py           # 법령 연계
├── report_aggregator.py       # 평가 결과 집계
├── full_report_builder.py     # 종합 보고서 구성
├── summary_narrative.py       # 종합 설명문 생성
├── export_report_for_db.py    # 보고서 DB 저장용 변환
│
├── data/
│   ├── hazard_knowledge.json
│   └── law_articles.json
├── evaluation/                # 성능 평가 및 실험 코드
├── tests/                     # 단위 테스트
├── test_*.py                  # 루트 통합·어댑터·설명문 테스트
├── risk_data_clean.csv        # 위험성 평가 기준
├── requirements.txt
└── requirements-ci.txt        # CI 테스트용 패키지
```

학교 GPU 서버의 영상 분석 서버는 저장소 코드에서 두 부분만 수정한 복사본으로 운영합니다 (9.2 참고).

## 7. 설치 및 실행

### 7.1 저장소 클론

```bash
git clone https://github.com/2026KNU-Capstone-design-project1/Capstone1-AI.git
cd Capstone1-AI
```

### 7.2 Python 가상환경

Python 3.9 이상이 필요합니다 (`list[dict]` 표기 사용). 학교 GPU 서버는 Python 3.9 환경에서 실행했습니다.

```bash
python -m venv .venv
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

### 7.3 의존성 설치

주요 패키지는 다음과 같습니다.

```bash
pip install fastapi uvicorn python-multipart requests numpy
pip install ultralytics opencv-python
pip install pandas scikit-learn ollama
pip install boto3 pytest httpx
```

PyTorch 및 CUDA 설치는 운영체제와 GPU 환경에 맞게 별도로 확인해야 합니다. `boto3`는 `s3://` 주소를 AWS 키로 읽을 때만 필요합니다.

**참고:** 현재 `requirements.txt`는 비어 있고, CI는 `requirements-ci.txt`(pytest, fastapi, httpx, pandas, scikit-learn, ollama)로 테스트합니다. 위 명령어는 주요 패키지 설치 예시이며, 완전한 재현을 위해서는 실제 배포 환경의 의존성 버전을 정리해야 합니다.

### 7.4 데이터 준비

AI Hub 원본을 `dataset/`에 둔 뒤 다음 순서로 실행합니다.

```bash
# 1) 현장 단위 분할 (먼저 확인만, --run 을 붙여야 실제로 옮김)
python split_data.py dataset
python split_data.py dataset --run

# 2) 위험 상태 라벨 → YOLO (dataset/data.yaml 생성, --draw 20: 변환 결과 20장 확인용 그림)
python convert_to_yolo.py dataset --draw 20

# 3) 객체 라벨 → YOLO (dataset/objects/ 아래 생성)
python convert_objects_to_yolo.py dataset --draw 20
```

### 7.5 YOLO 학습

위험 상태 탐지 모델:

```bash
python train_yolo.py --epochs 50 --device mps
```

일반 객체 탐지 모델:

```bash
python train_yolo.py \
  --data dataset/objects/data.yaml \
  --name objects \
  --epochs 50 \
  --device mps
```

`--epochs`를 빼면 기본값 100으로 학습합니다 (실제 학습은 50). `--device` 기본값은 `auto`(CUDA → MPS → CPU)이며, CUDA GPU 환경에서는 `--device 0` 등으로 지정할 수 있습니다.

학습 없이 test 평가만 할 때:

```bash
python train_yolo.py --eval runs/yolo11n/weights/best.pt
```

모델 가중치 저장 경로:

```text
runs/yolo11n/weights/best.pt
runs/objects/weights/best.pt
```

### 7.6 영상 분석

```bash
python detect_video.py VIDEO.mp4 \
  --video-id 1 \
  --weights runs/yolo11n/weights/best.pt \
  --objects-weights runs/objects/weights/best.pt
```

`VIDEO.mp4`는 실제 분석할 영상 파일 경로로 변경합니다.

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--interval-ms` | 500 | 몇 ms마다 프레임을 분석할지 |
| `--gap-ms` | 2000 | 이 시간 안에 다시 잡히면 같은 사건 |
| `--conf` | 0.5 | 위험 상태 최소 신뢰도 |
| `--people` | signal | 공간 관계에 넣을 사람 객체 (none / signal / all) |
| `--out` | output | 결과 저장 폴더 |

결과는 `output/frames/video_<id>/`(대표 장면)와 `output/results/video_<id>.json`에 저장됩니다.

사진 한 장은 `python detector.py 사진.jpg --weights ... --objects-weights ...`로 분석합니다.

### 7.7 YOLO 영상 분석 API 실행

```bash
python ai_server.py --host 127.0.0.1 --port 8001
```

API 문서:

```text
http://127.0.0.1:8001/docs
```

위험 상태 모델 가중치가 있어야 서버를 시작할 수 있습니다. 모델은 서버를 켤 때 한 번만 불러오고, 추론은 한 번에 하나씩 처리합니다.

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `AI_WEIGHTS` | runs/yolo11n/weights/best.pt | 위험 상태 모델 |
| `AI_OBJECTS_WEIGHTS` | runs/objects/weights/best.pt | 객체 모델 (빈 값이면 공간 관계 없이 실행) |
| `AI_CONF` | 0.5 | 위험 최소 신뢰도 |
| `AI_PUBLIC_URL` | 요청이 들어온 주소 | 대표 장면 `image_url` 앞에 붙일 외부 주소 (ngrok 주소 등) |
| `AI_ALLOW_LOCAL_PATH` | local | `video_url`에 로컬 경로 허용 (local: localhost 직접 요청만 / 1: 모두 / 0: 금지) |
| `AWS_REGION` | – | `s3://` 공개 버킷 주소 계산용 |
| `HTTPS_PROXY` | – | 인터넷이 막힌 GPU 노드에서 S3 영상을 받을 때 중계 주소 |

### 7.8 Qwen 모델 실행

코드의 기본 모델명은 `qwen3:4b`이고, Ollama 주소는 `OLLAMA_HOST` 환경변수(기본 `http://127.0.0.1:11434`)로 지정합니다.

```bash
ollama pull qwen3:4b
ollama serve
```

학교 GPU 서버에서는 `qwen3-4b-local:latest`로 등록한 모델을 사용했습니다. 다른 이름으로 등록한 경우 `rag_test.py`의 모델명을 맞춰야 합니다.

### 7.9 위험성 평가 API 실행

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

API 문서:

```text
http://127.0.0.1:8000/docs
```

상태 확인:

```bash
curl http://127.0.0.1:8000/health
```

## 8. API 명세

### 8.1 YOLO 영상 분석 API

기본 포트: `8001`

| Method | Endpoint | 기능 |
|---|---|---|
| GET | `/health` | 탐지 서버 및 모델 상태 (`device`, 가중치, 공간 관계 사용 여부) |
| POST | `/predict/video` | `{"video_id", "video_url"}` — https(S3 presigned URL) / `s3://` / 로컬 경로 |
| POST | `/predict/video/upload` | 영상 파일 업로드 및 분석 (테스트용) |
| POST | `/predict/photo` | 사진 파일 분석 |
| GET | `/frames/{path}` | 대표 프레임 조회 |
| GET | `/docs` | Swagger API 문서 |

요청 옵션: `spec_only`(사건 구간 정보 제외), `include_relations`(false면 공간 관계 제외), `full_format`, `interval_ms`, `gap_ms`

응답 형식:

```json
{
  "video_id": 3,
  "count": 2,
  "elapsed_ms": 1000,
  "results": [ "위험 장면별 AI 결과 (위험명, 위치, 근거, bbox, 대표 장면 URL, relations)" ],
  "assessment_requests": [ "C 정책을 적용해 만든 /assess 요청 (참고용, 현재 Backend는 results로 직접 요청을 만듦)" ]
}
```

`assessment_requests` 변환에 실패하면 빈 배열이 되고 `assessment_error`에 이유가 들어갑니다. 이때도 `results`는 그대로 반환합니다.

### 8.2 위험성 평가 및 보고서 API

기본 포트: `8000`

| Method | Endpoint | 기능 |
|---|---|---|
| GET | `/health` | 위험성 평가 서버 상태 |
| POST | `/assess` | 위험성 평가 및 개별 보고서 생성 |
| POST | `/reports/summary` | 위험성 평가 결과 통계 |
| POST | `/reports/full` | 종합 위험성 평가 보고서 |
| GET | `/docs` | Swagger API 문서 |

### 8.3 `/assess` 요청 예시

```json
{
  "assessment_id": "ASSESS-001",
  "site_info": {
    "site_name": "건설현장 A"
  },
  "work_info": {
    "work_name": "시설물 점검",
    "location": "3층 작업구역"
  },
  "source": {
    "source_type": "photo",
    "photo_id": "PHOTO-001",
    "image_url": null
  },
  "detections": [
    {
      "hazard": "개구부 위험 후보",
      "location": "3층 작업구역",
      "evidence": "개구부로 추정되는 영역 탐지",
      "confidence": 0.87,
      "hazard_type": "opening"
    }
  ]
}
```

위 요청은 구조를 설명하기 위한 예시입니다. 규칙별 필수 정보가 누락되면 위험도 평가가 실행되지 않거나 미확정으로 처리될 수 있습니다. 서비스에서는 Backend가 영상 분석 결과(`results`)의 장면별 `detections`·`relations`로 이 형식의 요청을 만들어 장면마다 호출합니다.

### 8.4 `/assess` 주요 응답 필드

| 필드 | 설명 |
|---|---|
| `assessment_id` | 평가 식별자 |
| `assessments` | 개별 위험성 평가 결과 배열 |
| `hazard` | 위험요소 |
| `violation_status` | 위반·위반 의심·관측상 정상·미확인 |
| `risk_level` | 상·중·하·미확정 |
| `rule_result` | 규칙 판정 결과 |
| `risk_assessment` | 위험도 평가 결과 |
| `report` | 개별 위험성 평가 보고서 |
| `image_url` | 대표 이미지 주소 |

전체 요청·응답 스키마는 `main.py`, `schemas.py` 및 `/docs`를 참고하세요.

## 9. GPU 서버 및 배포

서비스 환경은 **AWS EC2와 학교 GPU 서버를 분리**하여 운영하도록 구성했습니다.

| 환경 | 역할 |
|---|---|
| AWS EC2 | 위험성 평가 FastAPI 및 서비스 연동 |
| 학교 DIS03 | YOLO 영상 분석, Qwen3 4B 추론 |
| NVIDIA RTX A6000 | GPU 추론 |
| Slurm | GPU 자원 및 작업 실행 시간 관리 |
| SSH Tunnel | AWS와 학교 Ollama 연결 |
| ngrok | 외부 API 접근 연결 (YOLO 영상 분석 서버) |

학교 환경에서 Qwen은 Ollama의 Vulkan 백엔드, YOLO는 PyTorch CUDA를 사용했습니다.

### 9.1 YOLO 영상 분석 서버 구성

```text
Backend ──▶ ngrok 고정 주소 ──▶ 로그인 노드: ngrok
                                     │
                                     ▼
                     GPU 노드 (RTX A6000): ai_server.py :8001  (Slurm 작업)
                                     │ 영상 다운로드 (GPU 노드는 외부 인터넷 차단)
                                     ▼
                     로그인 노드: S3 전용 중계기 ──▶ Amazon S3
```

- 노트북에서 운영하던 서버를 학교 GPU로 옮기면서 ngrok 고정 주소의 끝만 바꿔, Backend 수정 없이 전환했습니다.
- GPU 노드는 외부 인터넷이 막혀 있어, 로그인 노드의 S3 전용 중계기(`*.amazonaws.com:443`만 허용)를 `HTTPS_PROXY`로 지정해 영상을 받습니다.
- 서버를 켠 뒤 첫 요청은 GPU 초기화 때문에 20초 이상 걸릴 수 있습니다.

### 9.2 서버 복사본에만 적용한 수정 (저장소 미반영)

| 파일 | 수정 | 이유 |
|---|---|---|
| `detector.py` | 추론 장치를 `cuda` → `mps` → `cpu` 순으로 선택 | 저장소 코드는 MPS/CPU만 고려해 GPU 서버에서도 CPU로 실행됨 |
| `ai_server.py` `download()` | 4MB 이상 영상은 8조각 병렬 Range 다운로드 | 중계기를 거친 S3 다운로드가 느려 Backend가 응답을 기다리다 실패하던 문제 해결 |

```python
# detector.py (서버 복사본)
self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
```

GPU 서버는 Slurm 작업으로 실행되며, 작업 제한 시간이 끝나거나 서버 연결이 끊어지면 재할당 또는 재연결이 필요할 수 있습니다.

실제 Slurm 스크립트와 GPU 모델은 학교 서버에 별도로 저장되어 있으며, GitHub 저장소만으로 해당 환경이 자동 배포되지는 않습니다.

## 10. 데이터 및 모델 관리

학습 데이터와 모델 가중치는 Git 용량 및 운영 환경을 고려하여 저장소에서 제외했습니다.

`.gitignore` 제외 항목 예시:

```gitignore
dataset/
output/
runs/
*.pt
.venv/
.env
```

따라서 YOLO 학습 및 추론 실행 전에 데이터셋과 모델 파일을 별도로 준비해야 합니다. 학습 설정과 test 성능 기록(`args.yaml`, `test_metrics.json`)은 `output/`이 Git에서 제외되어 있어 저장소에는 포함되지 않으며, 수치는 3.1의 표에 정리했습니다.

또한 API 키, SSH 키, AWS 인증 정보, ngrok 토큰 등 민감한 설정은 저장소와 공용 서버 파일에 저장하지 않고 환경변수로만 전달합니다.

## 11. 테스트

프로젝트의 `evaluation/`과 `tests/`에 기능 검증 및 성능 평가 코드가 있습니다.

주요 평가 항목:

- YOLO 탐지 성능 및 위험 후보 선택 정책 비교 (`evaluation/evaluate_recall_priority.py`)
- 공간 관계 및 위험 규칙 평가 (`python spatial_relations.py dataset --split test`)
- L × S 위험도 매트릭스 검증
- 법령 RAG 검색 성능
- 보고서 정합성 및 반복 호출 테스트
- 개별·종합 보고서 집계 테스트
- API 통합 테스트

`tests/` 구성:

| 파일 | 내용 |
|---|---|
| `test_c_policy_assessment_requests.py` | 선택 정책이 반영된 `/assess` 요청 (YOLO만 / 규칙만 / 중복 제거 / 합집합이 아님 / 규칙 bbox·confidence / 장면별 1건 / 형식 통과) |
| `test_recall_priority_integration.py` | YOLO 우선·공간 관계 보완 통합 |
| `test_critical_risk_priority.py` | 중대 위험 우선 등급 |
| `test_risk_assessment.py`, `test_risk_pipeline.py`, `test_rule_engine.py` | 위험도·규칙 평가 |
| `test_report_aggregator.py` | 보고서 집계 |
| `test_main_api.py` | 위험성 평가 API |

테스트 실행 예시:

```bash
python -m pytest tests/
```

CI(`.github/workflows/ai-test.yml`)는 `dev` 대상 PR과 작업 브랜치 push 때 `requirements-ci.txt`로 pytest를 실행합니다. 특정 평가 실험은 별도 데이터 또는 실행 중인 AI 서버를 필요로 할 수 있으므로 `evaluation/`의 관련 실행 파일과 설정을 확인해야 합니다.

## 12. 한계 및 향후 계획

현재 시스템의 주요 한계는 다음과 같습니다.

- 공간 관계 위험 규칙이 모든 위험 유형을 지원하지 않음 (판단 보류 131건 중 119건이 규칙 미지원)
- 객체 가림과 미탐지로 판단에 필요한 정보가 부족할 수 있음 (12건)
- 2D 바운딩박스 기반 거리 판단이 실제 물리적 거리와 원근을 반영하지 못함
- 공간 관계 계산에는 사람 객체 중 신호수만 기본으로 넣어, 작업자가 필요한 규칙은 판단 불가로 남음
- 평가가 주로 AI Hub 시험 데이터 및 구성된 시나리오를 기반으로 수행됨 (test의 약 4.2%는 train과 거의 같은 사진)
- 외부 건설현장의 다양한 촬영 환경(휴대폰 영상의 각도·조명·화질)에 대한 추가 검증이 필요함

향후 위험 판단 규칙 및 위험도 평가 범위를 확대하고, 깊이 추정과 시간적 연속성 분석, 실제 현장 영상 기반 성능 검증을 진행할 계획입니다.

## 13. 관련 저장소

| Repository | 역할 |
|---|---|
| [Capstone1-AI](https://github.com/2026KNU-Capstone-design-project1/Capstone1-AI) | 객체 탐지·위험성 평가·LLM 보고서 |
| [Capstone1-BE](https://github.com/2026KNU-Capstone-design-project1/Capstone1-BE) | Backend API·데이터 관리 |
| [Capstone1-FE](https://github.com/2026KNU-Capstone-design-project1/Capstone1-FE) | 웹·모바일 UI 및 대시보드 |

## 14. 프로젝트 정보

- **프로젝트명:** 객체 간 공간 관계와 탐지 불확실성을 고려한 건설현장 시설물 위험성 평가 시스템
- **팀명:** observer
- **소속:** 경북대학교 컴퓨터학부
- **산학협력 기업:** ㈜버넥트
- **개발 기간:** 2026.09 ~ 2026.12
- **학술 성과:** UCWIT 2026 논문 게재 및 포스터 발표 (2026.11.27) — 「객체 간 공간 관계와 탐지 불확실성을 고려한 건설현장 시설물 위험 판단 기법」

---

본 프로젝트는 건설현장 위험성 평가를 지원하기 위한 연구·개발 시스템입니다. AI의 탐지 및 위험성 평가 결과는 안전관리자의 현장 확인과 전문적 판단을 대체하지 않으며, 실제 법령 적용 및 안전 조치는 관련 기준과 현장 상황에 따라 별도로 검토해야 합니다.
