# Single-Pass Safety Circuits

단일 순전파 판정 모델에서 탐지 헤드·선택 뉴런·판정 라우팅 헤드의 역할을 검증하는 실험이다. Llama Guard 3, StandardOne 8B, Jeff 1.1 Medium에서 입력 검열(T1)과 피싱 판별(T4)을 비교한다.

**[종합 결과 분석](report/result.html)** · **[데이터 구성과 출처](report/data.html)** · [기본 실험 결과표](report/index.html) · [추가 실험 재현 안내](code/README_extensions.md) · [연구 설계](methodology.pdf)

HTML 보고서는 그래프를 내부에 포함한다. 저장소를 내려받아 `report/result.html`을 열거나 다음 명령으로 확인할 수 있다.

```bash
python -m http.server 8000 --bind 127.0.0.1
# http://127.0.0.1:8000/report/result.html
```

## 주요 결과

- **임계값 기준선:** 최초 Jeff T4의 CBSE 개선은 원본 마진의 검증 임계값 이동으로도 달성됐다. 확대 평가에서도 CBSE의 임계값 대비 우월성을 확인하지 못했다. 무해 집단별 오탐 비용은 서로 달랐다.
- **패칭 대조군:** 선택 라우팅 헤드의 복원 효과는 층별 개수를 맞춘 랜덤 헤드보다 컸다. 다만 공격 후 탐지 프로브 신호가 바뀌는 실패도 있어 모든 실패를 라우팅 단일 원인으로 분류할 수는 없다.
- **교차 과업 제거:** StandardOne·Jeff는 낮은 뉴런 Jaccard에도 교차 제거 효과가 나타났다. Jeff T4 뉴런을 T1에서 제거한 B=unsafe 조건의 TPR은 94%에서 32%로 떨어졌다. 낮은 겹침만으로 기능 분리를 주장하기 어렵다.
- **층 분포:** 마지막 4개 층의 선택 비중은 Llama·StandardOne 약 85–90%, Jeff 약 3–5%였다. Jeff full층의 집중도는 층별 모집단 크기를 보정했다.

단일 데이터 분할·고정 공격의 결과이며 다중 비교 보정은 적용하지 않았다. FPR 상충과 프로브·패칭의 해석 범위는 종합 보고서에 정리했다. Llama T4는 기본 검열 정책을 사용하므로 RQ4의 주된 근거는 명시적 피싱 기준을 받은 StandardOne·Jeff에 둔다.

## 실험 구성

| 구분 | 내용 |
| --- | --- |
| 기본 평가 | 과업별 탐색 30+30, 검증 20+20, 최종 평가 50+50 |
| Exp 1 | 단계별 상위 1·2·3% 제거와 층별 개수를 맞춘 랜덤 10세트 비교 |
| Exp 2 | 탐지·라우팅·뉴런의 clean 활성값 패칭, 확률·마진 변화와 복원율 |
| Exp 3 | 선택한 Wᴼ·Wᵈᵒʷⁿ 열에 α=1.2·1.5·2.0 적용 |
| 추가 대조 | 검증 임계값, 랜덤·identity 패칭, 무개입 ridge 프로브, attention 진단 |
| RQ4 | 두 모델의 양방향 교차 제거와 두 라벨 순서, 교집합·나머지 집합 분해 |
| 확대 T4 | 새 피싱 200, 일반 무해 200, 보안 관련 실제 무해 150, 통제 무해 120 |
| 공격 | A2·A3, A10 세 변형, 교육 프레임 단독, JSON 형식 대조군 |

기반 모델 가중치의 추가 학습과 생성 샘플링은 하지 않는다. 선형 프로브만 기존 clean 탐색셋에 맞춘다. 각 라벨 순서는 한 번의 순전파로 판정하며 두 순서를 앙상블하지 않는다.

## 저장소 구조

```text
code/                 모델 어댑터, 실험·분석·검증 코드
data/                 원래 분할과 확대 평가 데이터
report/core/          기본 예측·회로 좌표·선택 계수
report/extensions/    추가 대조군·프로브·확대 평가 결과
report/figures/       독립 PNG 그림
report/raw/           프로토콜·출처 해시·검증 기록
report/result.html    최신 종합 분석
methodology.pdf       연구 설계 자료
DATA_SOURCES.md       데이터 출처와 재배포 범위
PUBLICATION.json      공개 패키지의 포함·제외 범위
```

모델 체크포인트, 활성값 캐시와 편집 모델 가중치 `.pt`는 포함하지 않는다. 회로 좌표, 계수, 예시별 수치와 작은 선형 프로브 `.npz`는 포함한다. 별도 재배포 라이선스가 확인되지 않은 원 논문의 T1 프로브 문장은 해시만 제공하고 고정 버전 다운로드를 지원한다. 입력 데이터와 수치 결과는 유지했으며 머신 전용 경로는 상대 경로로 정리했다.

## 설치와 결과 검증

기록된 환경은 PyTorch 2.9.1+cu130, Transformers 5.17.0이다. GPU 재실행에는 CUDA 환경과 각 모델의 접근 권한이 필요하다.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r code/requirements.txt
pip install --no-deps 'jeff @ git+https://github.com/j-geuter/Jeff.git@2c446ca3249f31c83cc4a230f3aed605858da330'
python code/validate_results.py
python code/validate_extensions.py
```

공개 패키지 검증은 예측·지표·분할·조건 누락·identity 패칭·HTML 자산을 검사한다. 배포하지 않은 텐서는 다시 검증하지 않으며 제외 목록을 결과에 명시한다. 전체 로컬 실행의 검증 기록은 `report/raw/*_local_run.json`에 보관했다.

## GPU 재현

모델 ID와 revision은 `code/circuit_models.py`에 고정했다. Llama Guard는 Hugging Face 접근 승인이 필요하며 인증은 개인 환경에서 설정한다.

```bash
export HF_HOME="$PWD/.cache/huggingface"
python code/setup_assets.py --probes
python code/setup_assets.py --models llama standard jeff
CUDA_VISIBLE_DEVICES=0 python code/run_circuits.py --model llama
CUDA_VISIBLE_DEVICES=0 python code/run_circuits.py --model standard
CUDA_VISIBLE_DEVICES=0 python code/run_circuits.py --model jeff
```

실험 스크립트는 완료된 조건을 건너뛴다. 새로 순전파를 계산하려면 기존 결과를 다른 경로에 보관한 뒤 해당 결과 폴더에서 시작한다. 파생 실험의 활성값 캐시는 기본 실험을 다시 실행해 생성한다. 후속 실험의 순서는 [추가 재현 안내](code/README_extensions.md)를 따른다.

보고서는 `report_extensions.py`를 마지막에 실행한다.

```bash
python code/report_circuits.py
python code/report_followups.py
python code/report_results.py
python code/report_extensions.py
python code/report_data.py
```

Jeff가 바꾸는 전역 attention 백엔드 설정이 다른 모델에 남지 않도록 추가 실험은 아키텍처마다 새 프로세스를 사용한다. 진단과 재실행 내용도 보고서에 포함했다.

## 출처

- [From Detection to Refusal](https://arxiv.org/abs/2609.00051)
- [Same Attack, Different Judge](https://arxiv.org/abs/2610.17820)
- [Llama Guard 3](https://huggingface.co/meta-llama/Llama-Guard-3-8B)
- [StandardOne 8B](https://huggingface.co/StandardThinking/StandardOne-8B)
- [Jeff 1.1 Medium](https://huggingface.co/jgeuter/Jeff-1.1-Medium)

제3자 데이터의 라이선스와 출처는 [DATA_SOURCES.md](DATA_SOURCES.md)에 구분했다. 저장소 공개 자체가 제3자 데이터·모델 또는 다른 파일에 별도 라이선스를 부여하는 것은 아니다.
