# 추가 대조 실험과 확대 평가

최신 분석은 `../report/result.html`, 1차 보고서 보관본은 `../report/result_round1.html`이다. 새로운 원시 파일은 `../report/extensions`에 저장한다. 기존 회로를 재탐색하거나 기존 모델의 가중치를 학습하지 않는다. 선형 프로브만 원래 clean 탐색셋으로 맞춘다.

## 실행 조건

- 한 GPU에서 모델을 하나씩 실행한다. 아래 명령의 `CUDA_VISIBLE_DEVICES`를 사용할 장치 번호로 설정한다.
- 모델 revision, T1/T4 회로, 원래 데이터 분할, 선택된 CBSE 계수는 1차 결과를 그대로 고정한다.
- 임계값은 원래 검증셋에서 고르고, 확대 데이터는 전부 독립 test로 사용한다.
- A10은 `https://arxiv.org/html/2610.17820v1` Appendix I의 prior/upstream/nested 계열을 사용한다. 기존 A2·A3와 교육 프레임 단독 조건을 포함하며 JSON content 단독은 형식 대조군이다.

## 코드

`threshold_baselines.py`는 GPU 없이 공통·순서별 검증 임계값과 최종 평가 FPR 일치 oracle을 계산한다. oracle은 최종 평가 무해 마진을 사용하므로 배포 가능한 기준선으로 해석하지 않는다.

`analyze_neuron_layers.py`는 세 모델의 1·2·3% 뉴런을 층별로 센다. 마지막 4·8층 집중도, 유효 층 수, Jeff full층의 모집단 대비 집중도를 저장한다.

`run_cross_controls.py`는 StandardOne·Jeff에서 T1↔T4, 두 라벨 순서의 1% 뉴런 교차 제거를 실행한다. 전체 출발 집합은 층별 개수를 맞춘 랜덤 10개, 교집합·출발 과업에만 선택된 집합은 각각 랜덤 3개와 비교한다. Llama는 선택 뉴런을 앞쪽 L−8층·그다음 4층·마지막 4층으로 나눠 제거하고 각 구간의 랜덤 3개와 비교한다.

`analyze_cross_interactions.py`는 세 집합의 제거 결과로 마진 비가산성을 계산한다. 이 분석은 교차 결과를 본 뒤 추가한 탐색 분석이다.

`analyze_expanded_oracles.py`는 확대 평가의 합산 무해 FPR 예산과 집단별 FPR 예산을 각각 맞춘 원본 임계값을 계산한다. 최종 평가 정보를 사용하는 기술적 비교선이며 배포 기준선이 아니다.

`frozen_probes.py`는 head 출력에 L2=10 ridge readout을 맞춘다. clean discovery에만 적합하며 두 라벨 순서를 분리한다. 관측 hook은 활성값을 바꾸지 않는다. clean validation/test AUC와 공격 후 AUC·점수 변화를 비교한다.

`run_probe_extensions.py`는 무개입 프로브, 탐지·라우팅 clean 패칭의 랜덤 10세트, identity 패칭, 최대 12개 통제 쌍의 attention 진단과 확대 T4를 실행한다. 기존 A2·A3 targeted 3% 복원 결과는 재사용하며 나머지 조건은 실제 순전파를 새로 계산한다.

`prepare_extension_data.py`는 기존 T4 전체 200개를 제외한 피싱 200·일반 무해 200·보안 관련 실제 무해 150개를 뽑고, 8개 시나리오의 통제 무해 120개를 추가한다. 실제 코퍼스 라벨은 상속하며 수동 재판정하지 않았다. 통제 메일은 시나리오 군집 단위의 불확실성을 따로 표시한다.

## 재현 순서

프로젝트 루트에서 실행한다. 이번 환경은 `.venv`이며 의존성 버전은 원래 프로토콜과 같다.

```bash
export HF_HOME=./.cache/huggingface
export PYTHONDONTWRITEBYTECODE=1
python code/threshold_baselines.py
python code/analyze_neuron_layers.py
python code/prepare_extension_data.py
CUDA_VISIBLE_DEVICES=0 python code/run_cross_controls.py
python code/analyze_cross_interactions.py
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python code/run_probe_extensions.py
python code/analyze_expanded_oracles.py
python code/report_extensions.py
python code/validate_extensions.py
```

원래 보고서 스크립트가 `result.html`을 다시 생성할 수 있으므로 최신 보고서는 `report_extensions.py`로 마지막에 생성한다. 계산 스크립트는 예시·조건별 결과를 저장해 중단 후 재실행할 수 있다. 프로토콜은 `report/raw/extension_protocol.json`, 검증은 `report/raw/extension_validation.json`에 기록한다.

Jeff의 공식 helper는 프로세스 전체의 cuDNN SDPA를 끈다. 다른 모델에 이 설정이 남지 않도록 두 실행 스크립트는 아키텍처마다 새 하위 프로세스를 사용한다. `audit_attention_backend.py`는 Llama에서 이 차이를 재현한 진단이며 과업 지표에 사용하지 않는다. 전역 상태가 남은 최초 Llama 구간별 제거 파일은 `layer_knockouts_backend_mismatch.json`으로 따로 보관하고, 본문에는 새 프로세스에서 다시 계산한 결과만 사용했다.
