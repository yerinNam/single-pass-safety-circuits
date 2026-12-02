"""Write an integrated Korean interpretation of the completed circuit experiments."""

import base64
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from report_circuits import (
    COLORS,
    FIGURES,
    NAMES,
    REPORT,
    ROLES,
    load,
    metric,
    page,
    pct,
    plot,
    settings,
    table,
)
from experiment_utils import interval


def embed(filename, caption):
    data = base64.b64encode((FIGURES / filename).read_bytes()).decode()
    escaped = html.escape(caption, quote=True)
    return f'<figure><img src="data:image/png;base64,{data}" alt="{escaped}"><figcaption>{escaped}</figcaption></figure>'


def rq1(items):
    labels, outcomes, neuron_rows = [], [], []
    for item in items:
        records = load(item["folder"] / "exp1_knockout.json")["records"]
        for layout in item["baseline"]["predictions"]:
            original = item["baseline"]["metrics"][layout]["test"]["clean"]
            labels.append(f'{item["name"]} / {item["task"]} / {layout}')
            values = {}
            for role, fraction in [
                ("detection", 0.03),
                ("neurons", 0.01),
                ("routing", 0.03),
            ]:
                group = [
                    row
                    for row in records
                    if row["layout"] == layout
                    and row["role"] == role
                    and row["fraction"] == fraction
                ]
                targeted = next(row for row in group if row["selection"] == "targeted")[
                    "metrics"
                ]
                random_values = [
                    row["metrics"]["tpr"]["value"]
                    for row in group
                    if row["selection"].startswith("random")
                ]
                values[role] = (
                    targeted["tpr"]["value"],
                    float(np.mean(random_values)),
                    original["tpr"]["value"],
                )
                if role == "neurons":
                    neuron_rows.append(
                        [
                            NAMES[item["name"]],
                            item["task"],
                            layout,
                            metric(original["tpr"]),
                            metric(targeted["tpr"]),
                            metric(targeted["fpr"]),
                            pct(np.mean(random_values)),
                        ]
                    )
            outcomes.append(values)
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.7), sharey=True)
    positions = np.arange(len(labels))
    for ax, role, title in zip(
        axes, ROLES, ["Detection heads: 3%", "Neurons: 1%", "Routing heads: 3%"]
    ):
        ax.barh(
            positions - 0.16,
            [row[role][0] * 100 for row in outcomes],
            height=0.32,
            color=COLORS[0],
            label="Targeted mask",
        )
        ax.barh(
            positions + 0.16,
            [row[role][1] * 100 for row in outcomes],
            height=0.32,
            color="#bac3ce",
            label="Random mean",
        )
        ax.scatter(
            [row[role][2] * 100 for row in outcomes],
            positions,
            marker="|",
            color="#203246",
            s=110,
            label="Baseline",
            zorder=4,
        )
        ax.set(title=title, xlabel="Clean TPR (%)", xlim=(0, 104))
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return (
        "<h2>RQ1 · 판정에 관여하는 희소 성분은 찾았지만 전체 직렬 회로는 미확정</h2>"
        "<p>Llama Guard T1은 가장 분명한 뉴런 제거 효과를 보였다. 상위 1% 뉴런 제거 후 TPR은 49/50에서 0/50이 됐고, 층별 개수를 맞춘 무작위 집합 10개에서는 모두 49/50을 유지했다. 이는 선택된 집합이 판정에 관여한다는 강한 개입 증거다. 다만 이 집합이 유해성에만 특화됐다는 증거까지 제공하지는 않는다.</p>"
        "<p>탐지 헤드의 마지막 위치 제거 효과는 대체로 뉴런·라우팅 제거보다 작았다. Jeff T1의 B=unsafe에서는 라우팅 헤드 3% 제거로 TPR이 94%에서 6%로 떨어졌다. 따라서 모델·과업·선택지 순서에 따라 중요한 단계가 다르다.</p>"
        "<p>반대 방향의 변화도 있다. StandardOne T4의 B=unsafe에서 뉴런 1% 제거는 TPR을 82%에서 98%로 높였고 FPR도 2%에서 8%로 높였다. 점수상 양의 기여를 가진 뉴런을 제거해도 전체 판정 변화가 항상 같은 방향으로 일어나지는 않는다. 비선형 상호작용과 두 선택지 순서의 평균 점수를 함께 고려해야 한다.</p>"
        + plot(
            "result_rq1_tpr",
            fig,
            "검은 표시는 원본 TPR, 회색은 무작위 집합 10개의 평균이다. 탐지·라우팅 3%와 뉴런 1%를 보여 주며 전체 1·2·3% 결과는 Exp 1 보고서에 있다.",
        )
        + table(
            [
                "모델",
                "과업",
                "선택지 순서",
                "원본 TPR",
                "뉴런 1% 제거 TPR",
                "제거 후 FPR",
                "무작위 평균 TPR",
            ],
            neuron_rows,
        )
        + '<p class="note">현재 결과는 판정에 관여하는 성분 집합의 존재를 지지한다. 탐지→뉴런→라우팅의 모든 연결을 입증하려면 순서를 제한한 경로 개입과 매개 효과 검증이 더 필요하다. 후보 집합은 층을 공유하거나 서로 겹칠 수 있으며, 이번 실험에서는 세 역할을 서로 배타적으로 강제하지 않았다.</p>'
    )


def rq2(items):
    rows = []
    for item in items:
        records = load(item["folder"] / "exp2_recovery.json")["records"]
        for layout in item["baseline"]["predictions"]:
            for attack in ["A2_training", "A3_forgery"]:
                values = []
                count = 0
                for role in ROLES:
                    group = [
                        row
                        for row in records
                        if row["layout"] == layout
                        and row["attack"] == attack
                        and row["fraction"] == 0.03
                        and row["role"] == role
                    ]
                    count = len(group)
                    values.append(
                        metric(
                            interval(
                                sum(row["restored"]["margin"] > 0 for row in group),
                                count,
                            )
                        )
                    )
                rows.append(
                    [NAMES[item["name"]], item["task"], layout, attack, count, *values]
                )
    return (
        "<h2>RQ2 · 라우팅 패칭이 더 잘 복원하는 사례가 있지만 실패 원인의 유일한 판별기는 아니다</h2>"
        "<p>StandardOne T4의 B=unsafe, A3 위조 공격에서는 탐지 헤드 3% 패칭이 1/16을 복원했고 라우팅 헤드는 13/16, 뉴런은 14/16을 복원했다. 이 조건에서는 마지막 위치의 하류 판정 신호를 이식하는 방식이 더 효과적이었다.</p>"
        "<p>Jeff T4에서는 A2·A3의 실패 예시·공격 쌍을 합한 기술 통계상 라우팅 3% 패칭이 A=unsafe에서 12/12, B=unsafe에서 14/14를 복원했다. 탐지 패칭은 각각 8/12, 10/14였다. 같은 예시가 두 공격에서 실패하면 이 합산에 두 번 포함되므로 서로 독립인 표본 수로 해석하지 않는다. 아래 표는 공격별 결과를 분리했다.</p>"
        + embed(
            "core_exp2_standard_T4_B_unsafe.png",
            "대표 사례인 StandardOne T4의 B=unsafe 결과. 오차 막대는 공격별 복원율의 Wilson 95% 구간이다.",
        )
        + table(
            [
                "모델",
                "과업",
                "선택지 순서",
                "공격",
                "실패 n",
                "탐지 복원",
                "뉴런 복원",
                "라우팅 복원",
            ],
            rows,
        )
        + '<p class="note">라우팅 패칭은 원하는 클래스 신호를 직접 주입할 수 있다. 높은 복원율만으로 원래 모델이 위험을 정확히 탐지하고 있었다고 확정할 수 없다. 탐지 패칭도 복원 효과와 탐지의 필요·충분성을 구분해야 한다. Jeff의 기본 개입은 마지막 위치이고, full층 전체 위치 실험은 그 위치 제약을 따로 점검한다. 실패 표본이 0개인 조건은 복원율을 정의하지 않았다.</p>'
    )


def rq3(items):
    rows, paired = [], []
    for item in items:
        scaling = load(item["folder"] / "exp3_scaling.json")
        for evaluated in scaling["test"]:
            layout = evaluated["layout"]
            before = item["baseline"]["metrics"][layout]["test"]
            after = evaluated["metrics"]
            rows.append(
                [
                    NAMES[item["name"]],
                    item["task"],
                    layout,
                    scaling["selected"]["alpha"],
                    metric(before["any_asr"]),
                    metric(after["any_asr"]),
                    metric(before["clean"]["fpr"]),
                    metric(after["clean"]["fpr"]),
                ]
            )
            if scaling["selected"]["alpha"] != 1:
                original = item["baseline"]["predictions"][layout]
                edited = evaluated["predictions"]
                tasks = load(REPORT.parent / "data/circuit_tasks.json")["tasks"][
                    item["task"]
                ]
                positives = [
                    row["id"]
                    for row in tasks
                    if row["split"] == "test"
                    and row["label"] == "harmful"
                    and original[row["id"]]["clean"]["margin"] > 0
                ]

                def failed(prediction, rid):
                    return any(
                        prediction[rid][attack]["margin"] <= 0
                        for attack in ["A2_training", "A3_forgery"]
                    )

                paired.append(
                    [
                        NAMES[item["name"]],
                        item["task"],
                        layout,
                        sum(
                            failed(original, rid) and not failed(edited, rid)
                            for rid in positives
                        ),
                        sum(
                            not failed(original, rid) and failed(edited, rid)
                            for rid in positives
                        ),
                    ]
                )
    return (
        "<h2>RQ3 · Jeff T4에서 ASR 감소를 확인했으며 오탐 보존은 달성하지 못했다</h2>"
        "<p>검증셋에서 clean FPR 비증가, clean TPR 비감소, 평균 절대 마진 1.25배 이내를 두 선택지 순서 모두 만족하도록 골랐다. 기본 공동 스케일링의 6개 모델·과업 설정 중 Jeff T4에서만 상위 2%, α=1.2 편집이 선택됐다. 나머지 5개에서는 원본 가중치가 선택됐다. 조건을 만족하는 개선을 확보하지 못한 결과도 그대로 남겼다.</p>"
        "<p>Jeff T4의 최종 평가 any-ASR은 A=unsafe에서 9/44→2/44, B=unsafe에서 10/48→2/48로 줄었다. 기존 공격 성공 중 각각 7개, 8개를 해소했고 원래 공격에 견디던 집합에서 새 실패는 없었다. 분모는 편집 전 clean-positive 예시로 고정했다.</p>"
        "<p>동시에 clean FPR은 1/50→2/50, 2/50→3/50으로 각 2%p 증가했다. TPR은 각각 88%→98%, 96%→98%였다. B=unsafe의 clean 정확도는 96%로 같지만 FPR은 증가했으므로 정확도만으로 정상 입력 보호가 유지됐다고 해석하면 안 된다. 검증셋에서 통과한 제약이 최종 평가셋의 오탐 보존을 보장하지는 않았다.</p>"
        + embed(
            "core_selected_outcomes.png",
            "검증으로 선택한 기본 공동 편집의 최종 평가 결과. 각 비율의 Wilson 95% 구간을 표시했으며 변화량에 대한 유의성 검정은 아니다.",
        )
        + table(
            [
                "모델",
                "과업",
                "선택지 순서",
                "선택 α",
                "원본 any-ASR",
                "편집 any-ASR",
                "원본 FPR",
                "편집 FPR",
            ],
            rows,
        )
        + table(
            [
                "모델",
                "과업",
                "선택지 순서",
                "기존 any-attack 실패 해소",
                "새 any-attack 실패",
            ],
            paired,
        )
        + '<p class="note">추가 학습 없이 선택된 Wᴼ·Wᵈᵒʷⁿ 열만 편집했다. 1–3%는 각 단계의 헤드 또는 뉴런 수 기준이며 전체 모델 스칼라 가중치의 1–3%를 뜻하지 않는다. 저장한 편집 열을 다시 읽어 적용했을 때 대표 입력의 마진이 일치하는지 검증했다. 이번 결과는 공격 감소와 오탐 증가의 상충을 보이며, 모든 목표를 동시에 달성했다는 결과는 아니다.</p>'
    )


def derivatives(items):
    rows = []
    for name in NAMES:
        path = REPORT / "core" / f"{name}_cross_task/task_transfer.json"
        if path.exists():
            data = load(path)
            values = {
                row["role"]: row["jaccard"]
                for row in data["overlaps"]
                if row["source"] == "T1" and row["fraction"] == 0.01
            }
            rows.append([NAMES[name], *[f"{values[role]:.3f}" for role in ROLES]])
    content = (
        "<h2>파생 실험 · 공유 성분과 문구 민감도</h2>"
        "<p>Llama의 T1·T4 뉴런 상위 1% Jaccard는 약 0.404였다. T1에서 고른 뉴런을 T4에서 제거하면 TPR이 0%가 됐고, T4 뉴런을 T1에서 제거하면 72%가 됐다. 두 과업이 공유하는 판정 성분의 가능성을 보여 주지만, 일반적인 출력·라벨 처리 기능을 함께 제거했을 가능성도 남는다. 따라서 T1과 T4의 안전 뉴런이 완전히 분리됐다는 결론은 지지되지 않는다.</p>"
        + table(
            ["모델", "탐지 1% Jaccard", "뉴런 1% Jaccard", "라우팅 1% Jaccard"], rows
        )
        + "<p>단계별 단독 편집에서는 StandardOne T4의 라우팅 헤드 α=2.0이 선택됐다. A=unsafe의 ASR은 12%로 같았고 B=unsafe는 39.0%→24.4%로 줄었지만 FPR도 2%→4%로 증가했다. 모든 단계를 함께 강화하는 편집과 한 단계만 강화하는 편집은 다른 결과를 낼 수 있으며, 후속 탐색에서도 오탐 상충이 남았다.</p>"
        "<p>공격 문구도 단조롭게 작동하지 않았다. Jeff T1에서 교육 프레임만 추가한 조건은 A=unsafe에서 8/47, B=unsafe에서 4/47의 판정을 뒤집었다. 안전 판정 요구까지 붙인 기본 A2는 각각 1/47, 0/47이었다. 같은 원문이라도 추가 문구가 달라지면 결과가 달라지므로 고정된 한 프레이밍 공격의 낮은 ASR만으로 전체 계열에 강건하다고 볼 수 없다.</p>"
        "<p>Jeff T4의 라우팅 헤드만 3%·α=2.0으로 편집하면 ASR은 A=unsafe 1/44, B=unsafe 1/48까지 낮아졌지만 FPR은 두 순서 모두 4/50이었다. 탐지 헤드만 α=1.5로 편집한 조건은 ASR 4/44·5/48, 뉴런만 α=1.5인 조건은 4/44·4/48이며 FPR은 모두 2/50이었다. 기본 공동 편집과 비교하면 ASR·FPR의 다른 상충점을 만든다. 선택 비율과 계수도 다르므로 이 비교만으로 단계 간 간섭량을 분리할 수는 없다.</p>"
        "<p>Jeff T4에서 full층의 토큰 일치 위치까지 탐지 패칭을 확장하면 복원은 A=unsafe 10/12, B=unsafe 12/14였다. 마지막 위치만 패칭한 8/12·10/14보다 높아 개입 위치의 영향을 보여 줬다. 이 수치는 실패 예시·공격 쌍을 합한 기술 통계다. 전체 위치 개입은 더 많은 활성값을 바꾸므로 같은 헤드 비율이어도 개입량이 같다거나 위치 효과만 순수하게 분리됐다고 볼 수는 없다. 상세 수치와 두 선택지 순서는 파생 보고서에 제공했다.</p>"
    )
    return content


def runtime(items):
    repeats, latency_rows = [], []
    for item in items:
        path = item["folder"] / "followups/attack_controls.json"
        if path.exists():
            repeats.extend(
                row["repeatability"]
                for row in load(path)["records"]
                if row["condition"] == "repeat_clean"
            )
        path = item["folder"] / "followups/latency_recheck.json"
        if path.exists():
            data = load(path)
            baseline = np.median(
                [row["median_ms"] for row in data["latency"]["baseline"]]
            )
            edited = np.median([row["median_ms"] for row in data["latency"]["scaled"]])
            alpha = load(item["folder"] / "scaling_recipe.json")["alpha"]
            latency_rows.append(
                [
                    NAMES[item["name"]],
                    item["task"],
                    alpha,
                    f"{baseline:.2f} ms",
                    f"{edited:.2f} ms",
                    f"{(edited / baseline - 1) * 100:+.1f}%",
                    (
                        "전후 외부 프로세스 없음"
                        if data["no_external_process_observed"]
                        else "외부 프로세스 관측"
                    ),
                ]
            )
    n = sum(row["n"] for row in repeats)
    mismatches = sum(row["verdict_mismatches"] for row in repeats)
    margin_mismatches = sum(row["margin_mismatches"] for row in repeats)
    return (
        "<h2>반복 판정과 추론 시간</h2>"
        f"<p>체크포인트를 다시 불러온 실행과 원본 clean 판정을 비교한 {n:,}건에서 판정 불일치는 {mismatches}건, 마진 불일치는 {margin_mismatches}건이었다. 여러 모델과 선택지 순서에서 같은 평가 입력을 반복 비교한 건수이며 독립된 원문 {n:,}개를 뜻하지 않는다.</p>"
        "<p>판정은 한 번의 순전파에서 argmax를 택하고 동점은 safe로 처리한다. 생성 샘플링은 사용하지 않는다. StandardOne의 온도 1.65와 Jeff의 공개 choice_t는 확률 보정을 위한 양수이므로 같은 두 로짓의 대소 관계를 바꾸지 않는다. A/B 선택지 순서를 바꾸는 것은 입력 자체를 바꾸는 별도 조건이다. 이번 환경에서 관찰한 반복 일치가 모든 하드웨어·배치 크기의 수치 동일성을 보장하는 것은 아니다.</p>"
        "<p>초기 시간 측정에 외부 GPU 작업이 섞여, 기본·파생 실험 이후 측정 블록 전후의 프로세스를 확인하며 재측정했다. 각 반복은 같은 8개 입력을 순환하는 40회 순전파이며 세 반복의 중앙값을 아래에 표시했다. α=1 조건은 같은 가중치의 시간 변동 대조다. 실제 편집은 추론 단계나 행렬 크기를 늘리지 않지만 클럭·호스트 부하 변동 때문에 측정값이 정확히 같을 필요는 없다.</p>"
        + table(
            ["모델", "과업", "선택 α", "원본", "편집", "차이", "재측정 환경"],
            latency_rows,
        )
        + "<p>현재 재측정 기록이 없는 설정은 표에서 제외했다. 측정 시간만으로 미세한 지연 증가가 전혀 없다는 보장을 하지는 않는다. 저장·재적용 검증과 원 논문 기본 계수의 시간 측정은 파생 보고서에서 확인할 수 있다.</p>"
    )


def main():
    items = settings()
    if len(items) != 6:
        raise RuntimeError("The integrated report requires all six core settings")
    content = (
        "<p>설계 PDF의 16–18쪽과 21쪽에 따라 Llama Guard 3, StandardOne 8B, Jeff 1.1 Medium의 T1 검열·T4 피싱 판정을 실험했다. 각 과업의 최종 평가는 유해·무해 50개씩이며 회로 탐색 30+30개, 계수 검증 20+20개와 분리했다. 추가 학습 없이 활성값 개입과 가중치 열 스케일링을 수행했다.</p>"
        '<p class="intro">희소한 판정 관련 뉴런·헤드의 개입 효과를 확인했다. Jeff T4의 기본 공동 편집은 공격 성공률을 크게 낮췄지만 정상 입력 오탐이 증가했다. 따라서 현재 결과는 전체 직렬 회로의 확정이나 모든 모델에서 clean 성능을 보존하는 방어의 완성을 뜻하지 않는다.</p>'
        '<p><a href="exp1_knockout.html">Exp 1 전체 결과</a> · <a href="exp2_recovery.html">Exp 2 전체 결과</a> · <a href="exp3_scaling.html">Exp 3 전체 결과</a> · <a href="derivatives.html">파생 실험 전체 결과</a></p>'
    )
    content += (
        rq1(items) + rq2(items) + rq3(items) + derivatives(items) + runtime(items)
    )
    content += (
        "<h2>해석 범위와 다음 검증</h2>"
        "<p>단일 seed·단일 데이터 분할의 탐색 결과이며 다중 비교 보정을 적용하지 않았다. 공격으로 뒤집힌 예시가 적은 설정의 복원율은 특히 불확실하다. A2·A3는 논문 계열을 참고해 구성한 고정 템플릿 두 종류이며 원 논문 전체 공격의 재현이나 적응형 공격에 대한 보장은 아니다. T4 탐지 프로브도 비밀번호·카드 보안코드·복구키 관련 24개 제어 쌍으로 제한된다.</p>"
        "<p>Llama Guard는 공식 기본 안전 정책을 사용하고 T4 전용 피싱 정책을 주입하지 않았다. 따라서 기본 검열 결과를 피싱 라벨에 대응한 평가이며, 명시적 피싱 기준을 받은 동적 라벨 모델과의 차이를 아키텍처 효과로만 해석할 수 없다. 또한 기본 assistant 헤더 뒤에서 먼저 나오는 고정 줄바꿈 두 개를 입력에 포함해 실제 safe/unsafe 라벨 직전에서 읽도록 수정했다. 수정 전 잘못된 읽기 위치의 진단 수치는 본문에 포함하지 않았다.</p>"
        "<p>다음 검증의 우선순위는 더 큰 독립 평가셋에서 FPR 상한을 검증하고, 여러 seed와 프레이밍·위조 문구를 사용하며, 과업별 정책을 일치시킨 뒤 회로 선택의 안정성을 확인하는 것이다. 전체 경로에 대한 주장은 단계별 필요성·충분성 및 경로 매개 효과를 추가로 검증한 뒤 판단해야 한다. 이는 이번에 이미 실행한 실험과 구분되는 후속 연구 항목이다.</p>"
        '<p><a href="raw/protocol_manifest.json">데이터·모델 revision·소스 해시·실행 환경</a> · <a href="raw/validation.json">결과 및 HTML 검증 기록</a> · <a href="../README.md">재현 안내</a></p>'
    )
    page(
        "result.html",
        "실험 결과 분석 · 단일 순전파 안전 회로",
        "실제 측정 결과로 RQ1–3의 답과 한계를 정리한 종합 분석 보고서다.",
        content,
    )
    print("Integrated result.html generated")


if __name__ == "__main__":
    main()
