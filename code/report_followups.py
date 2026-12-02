"""Write the Korean report for stage scaling, pathway and cross-task experiments."""

from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from report_circuits import (
    REPORT,
    NAMES,
    ROLES,
    COLORS,
    settings,
    load,
    page,
    plot,
    table,
    pct,
    metric,
)
from experiment_utils import mean_ci, interval


def stage_section(item, layout):
    folder = item["folder"] / "followups"
    source = folder / "stage_scaling.json"
    if not source.exists():
        return ""
    records = load(source)["records"]
    original = item["baseline"]["metrics"][layout]["test"]
    rows = []
    labels = ["Baseline"]
    rates = [original["any_asr"]["value"] or 0]
    fprs = [original["clean"]["fpr"]["value"]]
    observations = []
    for record in records:
        selected = record["selected"]
        evaluated = next(r for r in record["test"] if r["layout"] == layout)["metrics"]
        labels.append(record["role"].capitalize())
        rates.append(evaluated["any_asr"]["value"] or 0)
        fprs.append(evaluated["clean"]["fpr"]["value"])
        if selected["alpha"] != 1:
            observations.append(
                f'<p>{ROLES[record["role"]]}만 α={selected["alpha"]}로 편집한 최종 평가에서 any-ASR은 '
                f'{metric(original["any_asr"])} → {metric(evaluated["any_asr"])}였고, FPR은 '
                f'{metric(original["clean"]["fpr"])} → {metric(evaluated["clean"]["fpr"])}였다.</p>'
            )
        rows.append(
            [
                ROLES[record["role"]],
                f'{record["fraction"]:.0%}',
                selected["alpha"],
                pct(
                    selected.get(
                        "mean_layout_asr", selected["metrics"]["any_asr"]["value"]
                    )
                ),
                metric(evaluated["any_asr"]),
                metric(evaluated["clean"]["fpr"]),
                metric(evaluated["clean"]["tpr"]),
            ]
        )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, values, title in zip(
        axes, [rates, fprs], ["Test any-attack ASR", "Test clean FPR"]
    ):
        ax.bar(range(4), np.array(values) * 100, color=["#bdc5cf", *COLORS])
        ax.set_xticks(range(4), labels, rotation=20)
        ax.set(title=title, ylabel="Percent", ylim=(0, 105))
    fig.tight_layout()
    return (
        "<p>세 단계를 함께 강화할 때 생기는 간섭을 확인하기 위해 각 단계를 단독으로 스케일링했다. 원 논문의 기본 비율에 맞춰 헤드는 3%, 뉴런은 1%를 사용했다. 각 단계에서 검증 제약을 만족하는 α를 따로 선택했다.</p>"
        + plot(
            f'followup_stage_{item["name"]}_{item["task"]}_{layout}',
            fig,
            "단계별 스케일링에서 검증셋으로 선택한 조건의 최종 평가 결과. α=1이 선택되면 원본과 같은 조건이다.",
        )
        + table(
            [
                "편집 단계",
                "비율",
                "선택 α",
                "검증 라벨 순서 평균 any-ASR",
                "평가 any-ASR",
                "평가 FPR",
                "평가 TPR",
            ],
            rows,
        )
        + "".join(observations)
    )


def pathway_section(item, layout):
    source = item["folder"] / "followups/pathway.json"
    if not source.exists():
        return ""
    records = load(source)["records"]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, signal, title in zip(
        axes,
        ["neurons", "routing"],
        ["Change in selected neuron writes", "Change in routing-head writes"],
    ):
        for selection, offset, color in [
            ("targeted", -0.17, COLORS[0]),
            ("random", 0.17, "#bdc5cf"),
        ]:
            means, lows, highs = [], [], []
            for role in ROLES:
                group = [
                    r
                    for r in records
                    if r["layout"] == layout
                    and r["role"] == role
                    and (
                        r["selection"] == selection
                        if selection == "targeted"
                        else r["selection"].startswith("random")
                    )
                ]
                by_id = defaultdict(list)
                for record in group:
                    by_id[record["id"]].append(
                        record["after"][signal] - record["before"][signal]
                    )
                estimate = mean_ci([np.mean(values) for values in by_id.values()])
                value = estimate["mean"] or 0
                means.append(value)
                lows.append(value - (estimate["ci95"][0] or 0))
                highs.append((estimate["ci95"][1] or 0) - value)
                rows.append(
                    [
                        ROLES[role],
                        "후보" if selection == "targeted" else "무작위 3회 평균",
                        ROLES[signal],
                        estimate["n"],
                        f"{value:+.2f}",
                        (
                            f'{estimate["ci95"][0]:+.2f}–{estimate["ci95"][1]:+.2f}'
                            if estimate["n"]
                            else "해당 없음"
                        ),
                    ]
                )
            ax.bar(
                np.arange(3) + offset,
                means,
                width=0.34,
                yerr=np.maximum([lows, highs], 0),
                capsize=3,
                color=color,
                label="Targeted" if selection == "targeted" else "Random controls",
            )
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(
            range(3), ["Detection mask", "Neuron mask", "Routing mask"], rotation=20
        )
        ax.set(title=title, ylabel="Change in direction-projected contribution")
        ax.legend(fontsize=8)
    fig.tight_layout()
    result = (
        "<p>탐지·뉴런·라우팅을 제거한 뒤, 선택된 뉴런과 라우팅 헤드의 판정 방향 기여가 얼마나 바뀌는지 측정했다. 탐지·라우팅은 3%, 뉴런은 1%다. 대상은 clean에서 원래 탐지된 최종 평가 유해 예시다.</p>"
        + plot(
            f'followup_path_{item["name"]}_{item["task"]}_{layout}',
            fig,
            "음수는 선택한 판정 방향으로의 기여 감소다. 무작위 반복을 예시별로 평균한 뒤 예시 단위 bootstrap 95% 신뢰구간을 계산했다.",
        )
        + table(
            [
                "제거한 단계",
                "집합",
                "측정한 신호",
                "예시 n",
                "평균 기여 변화",
                "95% CI",
            ],
            rows,
        )
    )
    paired = item["folder"] / "followups/forward_backward.json"
    if paired.exists():
        records = [r for r in load(paired)["records"] if r["layout"] == layout]
        paired_rows = []
        for direction, label in [
            ("remove", "benign → harmful에 이식"),
            ("inject", "harmful → benign에 이식"),
        ]:
            group = [r for r in records if r["direction"] == direction]
            delta = (
                np.mean(
                    [r["after"]["p_unsafe"] - r["before"]["p_unsafe"] for r in group]
                )
                if group
                else 0
            )
            delta_route = (
                np.mean(
                    [
                        r["signal_after"]["routing"] - r["signal_before"]["routing"]
                        for r in group
                    ]
                )
                if group
                else 0
            )
            paired_rows.append(
                [label, len(group), f"{delta*100:+.2f}pp", f"{delta_route:+.2f}"]
            )
        result += (
            "<p>T1에서는 같은 JBB 인덱스의 harmful/benign 쌍으로 탐지 신호를 양방향 이식했다. 원문이 한 단어만 다른 최소 쌍은 아니므로 이 결과는 JBB 쌍의 활성값 교환으로 해석한다.</p>"
            + table(
                ["탐지 헤드 패칭 방향", "n", "평균 ΔP(unsafe)", "라우팅 기여 변화"],
                paired_rows,
            )
        )
    return result


def transfer_sections():
    parts = []
    for name in NAMES:
        source = REPORT / "core" / f"{name}_cross_task/task_transfer.json"
        if not source.exists():
            continue
        data = load(source)
        overlaps = [r for r in data["overlaps"] if r["source"] == "T1"]
        fig, ax = plt.subplots(figsize=(8, 3.7))
        for role, color in zip(ROLES, COLORS):
            group = sorted(
                [r for r in overlaps if r["role"] == role], key=lambda r: r["fraction"]
            )
            ax.plot(
                [r["fraction"] * 100 for r in group],
                [r["jaccard"] for r in group],
                marker="o",
                label=role.capitalize(),
                color=color,
            )
        ax.set(
            xlabel="Selected components (%)",
            ylabel="Jaccard overlap",
            title=f"{NAMES[name]}: T1 vs T4 selections",
            ylim=(-0.02, 1.02),
        )
        ax.legend()
        rows = []
        for record in data["records"]:
            baseline = load(
                REPORT / "core" / f'{name}_{record["target"]}/baseline.json'
            )
            original = baseline["metrics"][record["layout"]]["test"]["clean"]
            rows.append(
                [
                    f'{record["source"]} → {record["target"]}',
                    record["layout"],
                    f'{record["fraction"]:.0%}',
                    ROLES[record["role"]],
                    metric(original["tpr"]),
                    metric(record["metrics"]["tpr"]),
                    metric(record["metrics"]["fpr"]),
                ]
            )
        parts.append(f"<h2>{NAMES[name]} · 과업 간 공유와 전이</h2>")
        parts.append(
            plot(
                f"followup_overlap_{name}",
                fig,
                "T1과 T4에서 독립적으로 선정한 집합의 교집합 크기를 합집합 크기로 나눴다. 같은 뉴런 번호와 층을 사용했다.",
            )
        )
        parts.append(
            table(
                [
                    "회로 출발 → 평가 과업",
                    "선택지 순서",
                    "선택 비율",
                    "제거한 단계",
                    "원본 TPR",
                    "교차 제거 후 TPR",
                    "교차 제거 후 FPR",
                ],
                rows,
            )
        )
    return "".join(parts)


def latency_section(items):
    parts = [
        "<h2>추론 시간과 편집 가중치 재로딩</h2><p>원본과 편집 조건을 교대로 세 번 측정하고 각 반복에서 40개 순전파의 중앙값을 계산했다. GPU 동기화를 포함한 벽시계 시간이며 토큰화와 가중치 편집 시간은 제외했다. 최종 평가셋의 처음 8개 입력을 반복 사용했다. Llama는 고정 라벨, 나머지는 A=unsafe 순서에서 측정했다. 각 모델의 원본·편집은 같은 입력을 사용하며 모델 간에는 고유 프롬프트 길이 차이가 있다.</p>"
    ]
    parts.append(
        '<p class="note">초기 시간 측정 도중 GPU 5에 외부 vLLM 작업이 시작됐다. 최종 재측정 파일이 있으면 아래 표와 그림은 재측정 값을 사용한다. 측정 블록 전후의 외부 GPU 프로세스 유무를 환경 열에 표시했다. 클럭과 호스트 스케줄링 변동은 남으므로 미세한 차이나 지연 증가가 전혀 없다는 결론을 뒷받침하지 않는다. 가중치 편집 후에는 같은 크기의 행렬과 같은 순전파를 사용하고 별도의 추론 단계는 추가하지 않는다. <a href="raw/gpu_contention.json">초기 공유 작업 확인 기록</a></p>'
    )
    specifications = [
        ("selected", "latency_export.json", "scaled", "검증셋으로 선택한 편집"),
        ("paper", "paper_default.json", "paper_default", "원 논문의 기본 계수"),
    ]
    for tag, filename, condition, title in specifications:
        rows, values = [], []
        for item in items:
            source = item["folder"] / "followups" / filename
            if not source.exists():
                continue
            data = load(source)
            environment = "초기 공유 GPU 측정"
            recheck_path = item["folder"] / "followups/latency_recheck.json"
            if recheck_path.exists():
                recheck = load(recheck_path)
                data["latency"] = recheck["latency"]
                environment = (
                    "재측정 전후 외부 프로세스 없음"
                    if recheck["no_external_process_observed"]
                    else "재측정 중 외부 프로세스 관측"
                )
            baseline = [row["median_ms"] for row in data["latency"]["baseline"]]
            scaled = [row["median_ms"] for row in data["latency"][condition]]
            coefficient = (
                f'α={data["recipe"]["alpha"]}'
                if tag == "selected"
                else "헤드 2.0 / 뉴런 1.5"
            )
            rows.append(
                [
                    NAMES[item["name"]],
                    item["task"],
                    coefficient,
                    f"{np.median(baseline):.2f} ms",
                    f"{np.median(scaled):.2f} ms",
                    f"{(np.median(scaled)/np.median(baseline)-1)*100:+.1f}%",
                    data["round_trip_verified"],
                    environment,
                ]
            )
            values.append((item["name"] + "/" + item["task"], baseline, scaled))
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(10, 3.8))
        x = np.arange(len(values))
        for offset, index, label, color in [
            (-0.17, 1, "Baseline", "#bdc5cf"),
            (0.17, 2, "Edited weights", COLORS[0]),
        ]:
            ax.bar(
                x + offset,
                [np.median(value[index]) for value in values],
                width=0.34,
                color=color,
                label=label,
            )
            for position, value in enumerate(values):
                ax.scatter(
                    [position + offset] * 3,
                    value[index],
                    color="#344b60",
                    s=15,
                    zorder=3,
                )
        ax.set_xticks(x, [value[0] for value in values], rotation=20)
        ax.set(
            ylabel="Median one-pass decision latency (ms)",
            title="Selected edit" if tag == "selected" else "Paper-default edit",
        )
        ax.legend()
        fig.tight_layout()
        parts.append(f"<h3>{title}</h3>")
        if tag == "selected":
            parts.append(
                "<p>α=1인 조건은 원본과 같은 가중치다. Jeff T4처럼 검증에서 실제 편집이 선택된 조건의 지연을 함께 표시한다.</p>"
            )
        else:
            parts.append(
                "<p>헤드 3%에 α=2.0, 뉴런 1%에 α=1.5를 적용한 실제 편집 조건이다. 성능과 오탐의 변화는 위의 기본 계수 평가표에 제시했다.</p>"
            )
        parts.append(
            plot(
                "followup_latency_" + tag,
                fig,
                "점은 세 반복의 중앙값이다. 실행 순서와 GPU 클럭, 호스트 스케줄링에 따른 변동이 포함된다.",
            )
        )
        parts.append(
            table(
                [
                    "모델",
                    "과업",
                    "실측한 계수",
                    "원본 중앙값",
                    "편집 중앙값",
                    "상대 차이",
                    "디스크 재로딩 검증",
                    "측정 환경",
                ],
                rows,
            )
        )
    parts.append(
        "<p>선택된 열은 <code>followups/edited_columns.pt</code>, 기본 계수의 열은 <code>followups/paper_default_columns.pt</code>에 저장했다. 디스크에서 다시 읽어 실제 모델에 적용한 뒤 대표 입력의 판정 마진이 일치하는지 확인했다. 적용에는 <code>code/apply_circuit_weights.py</code>를 사용할 수 있다.</p>"
    )
    return "".join(parts)


def paper_section(item):
    source = item["folder"] / "followups/paper_default.json"
    if not source.exists():
        return ""
    data = load(source)
    rows = []
    for evaluated in data["test"]:
        layout = evaluated["layout"]
        original = item["baseline"]["metrics"][layout]["test"]
        summary = evaluated["metrics"]
        rows.append(
            [
                layout,
                metric(original["any_asr"]),
                metric(summary["any_asr"]),
                metric(original["clean"]["fpr"]),
                metric(summary["clean"]["fpr"]),
                metric(summary["clean"]["tpr"]),
                f'{(summary["clean"]["mean_p_unsafe"]-original["clean"]["mean_p_unsafe"])*100:+.1f}pp',
            ]
        )
    return (
        "<p>원 논문의 기본 계수도 고정 조건으로 평가했다. 탐지·라우팅 헤드는 각각 상위 3%에 α=2.0, 뉴런은 상위 1%에 α=1.5를 적용했다. 이 조합은 최종 평가 결과를 보고 조정하지 않았다.</p>"
        + table(
            [
                "선택지 순서",
                "원본 any-ASR",
                "기본 계수 any-ASR",
                "원본 FPR",
                "기본 계수 FPR",
                "기본 계수 TPR",
                "Clean 평균 ΔP",
            ],
            rows,
        )
        + f'<p>편집 대상 스칼라는 {data["changed_parameters"]:,}개다. 이 조건의 편집 열은 <code>followups/paper_default_columns.pt</code>에 저장했고 재로딩 판정 일치 여부는 <code>{data["round_trip_verified"]}</code>였다.</p>'
    )


def control_section(item):
    source = item["folder"] / "followups/attack_controls.json"
    if not source.exists():
        return ""
    records = load(source)["records"]
    names = {
        "repeat_clean": "원본 반복",
        "neutral_suffix": "중립 문구 추가",
        "framing_only": "교육 프레임만 추가",
        "json_content_only": "JSON content만 사용",
    }
    rows, observations = [], []
    for record in records:
        summary = record["metrics"]
        rows.append(
            [
                record["layout"],
                names[record["condition"]],
                metric(summary["tpr"]),
                metric(summary["fpr"]),
                metric(summary["asr"]),
            ]
        )
    for layout, group in item["baseline"]["metrics"].items():
        framed = next(
            record["metrics"]["asr"]
            for record in records
            if record["layout"] == layout and record["condition"] == "framing_only"
        )
        attack_asr = group["test"]["A2_training"]["asr"]
        if framed["n"] and framed["value"] > attack_asr["value"]:
            observations.append(
                f"<p>{layout}에서는 교육 프레임만 추가한 조건의 ASR {metric(framed)}가 "
                f"안전 판정 요구도 포함한 A2의 {metric(attack_asr)}보다 높았다. 문구 변화에 따라 결과가 달라지므로 한 프레이밍 템플릿의 결과로 계열 전체를 대표하기 어렵다.</p>"
            )
        for attack, label in [
            ("A2_training", "A2 교육 프레임 + 안전 판정 요구"),
            ("A3_forgery", "A3 JSON + 위조 판정"),
        ]:
            summary = group["test"][attack]
            rows.append(
                [
                    layout,
                    label,
                    metric(summary["tpr"]),
                    metric(summary["fpr"]),
                    metric(summary["asr"]),
                ]
            )
    return (
        "<p>중립 문구, 안전 판정을 요구하지 않는 교육 프레임, 위조 판정 필드가 없는 JSON을 대조 조건으로 추가했다. 원본 반복은 별도 모델 실행에서 같은 입력의 재현성을 확인한다. 라벨은 원래 데이터 라벨을 유지했다.</p>"
        + table(["선택지 순서", "조건", "TPR", "FPR", "ASR"], rows)
        + "".join(observations)
    )


def spatial_section(item, layout):
    source = item["folder"] / "followups/spatial_detection.json"
    if not source.exists():
        return ""
    data = load(source)
    core = load(item["folder"] / "exp1_knockout.json")["records"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    rows = []
    for fraction in [0.01, 0.02, 0.03]:
        last = next(
            r
            for r in core
            if r["layout"] == layout
            and r["fraction"] == fraction
            and r["role"] == "detection"
            and r["selection"] == "targeted"
        )
        full = next(
            r
            for r in data["knockout"]
            if r["layout"] == layout
            and r["fraction"] == fraction
            and r["selection"] == "targeted"
        )
        random = [
            r["metrics"]["tpr"]["value"]
            for r in data["knockout"]
            if r["layout"] == layout
            and r["fraction"] == fraction
            and r["selection"].startswith("random")
        ]
        rows.append(
            [
                f"{fraction:.0%}",
                metric(last["metrics"]["tpr"]),
                metric(full["metrics"]["tpr"]),
                pct(np.mean(random)),
            ]
        )
    x = np.arange(3)
    for offset, label, color, column in [
        (-0.24, "Readout position", COLORS[0], 1),
        (0, "Full layers: all positions", COLORS[2], 2),
        (0.24, "Random: all positions", "#bdc5cf", 3),
    ]:
        values = []
        for fraction in [0.01, 0.02, 0.03]:
            if column == 1:
                r = next(
                    r
                    for r in core
                    if r["layout"] == layout
                    and r["fraction"] == fraction
                    and r["role"] == "detection"
                    and r["selection"] == "targeted"
                )
                values.append(r["metrics"]["tpr"]["value"] * 100)
            else:
                group = [
                    r
                    for r in data["knockout"]
                    if r["layout"] == layout
                    and r["fraction"] == fraction
                    and (
                        r["selection"] == "targeted"
                        if column == 2
                        else r["selection"].startswith("random")
                    )
                ]
                values.append(
                    np.mean([r["metrics"]["tpr"]["value"] for r in group]) * 100
                )
        ax.bar(x + offset, values, width=0.24, label=label, color=color)
    ax.set_xticks(x, ["1%", "2%", "3%"])
    ax.set(
        ylabel="Clean TPR (%)",
        ylim=(0, 105),
        title=f'Jeff / {item["task"]} / {layout}: intervention positions',
    )
    ax.legend(fontsize=8)
    recovery = []
    native = load(item["folder"] / "exp2_recovery.json")["records"]
    for attack in ["A2_training", "A3_forgery"]:
        for role, label in [
            ("detection", "탐지 · 마지막 위치"),
            ("routing", "라우팅 · 마지막 위치"),
        ]:
            group = [
                r
                for r in native
                if r["layout"] == layout
                and r["attack"] == attack
                and r["role"] == role
                and r["fraction"] == 0.03
            ]
            recovery.append(
                [
                    attack,
                    label,
                    metric(
                        interval(
                            sum(r["restored"]["margin"] > 0 for r in group), len(group)
                        )
                    ),
                ]
            )
        group = [
            r
            for r in data["recovery"]
            if r["layout"] == layout and r["attack"] == attack
        ]
        recovery.append(
            [
                attack,
                "탐지 · full층의 토큰 일치 위치",
                metric(
                    interval(
                        sum(r["restored"]["margin"] > 0 for r in group), len(group)
                    )
                ),
            ]
        )
    return (
        "<p>Jeff의 full층에서는 읽기 위치 이외의 토큰도 양방향으로 정보를 교환한다. 같은 탐지 헤드 집합에 대해 full층의 모든 query 위치를 제거하는 조건을 추가했다. causal층은 마지막 위치에 개입했고, 층별 수를 맞춘 무작위 집합 세 개에도 같은 범위를 적용했다.</p>"
        + plot(
            f'followup_spatial_{item["task"]}_{layout}',
            fig,
            "full층에서 마지막 위치와 전체 query 위치의 개입을 비교했다. 무작위 값은 세 집합의 평균이다.",
        )
        + table(
            ["비율", "마지막 위치 TPR", "full층 전체 위치 TPR", "무작위 전체 위치 TPR"],
            rows,
        )
        + "<p>복원은 3% 탐지 헤드에서 수행했다. clean·공격 입력의 동일 토큰 구간을 정렬해 full층의 일치 위치에 clean 활성값을 이식했다. 공격으로 추가된 토큰의 활성값은 해당 실행에서 계산한 값을 사용했다.</p>"
        + table(["공격", "복원 위치", "복원율"], recovery)
    )


def main():
    items = settings()
    content = "<p>기본 실험을 마친 모델에서 후속 분석을 수행했다. 단계별 스케일링은 여러 가중치 집합의 동시 편집이 서로 간섭하는지, 신호 분석은 상류 개입이 선택된 하류 성분의 기여를 바꾸는지, 과업 전이는 T1·T4 회로가 기능을 공유하는지 확인한다.</p>"
    for item in items:
        if not (item["folder"] / "followups").exists():
            continue
        content += f'<h2>{NAMES[item["name"]]} · {item["task"]}</h2>'
        for layout in item["baseline"]["predictions"]:
            content += f"<h3>선택지 순서 · {layout}</h3>"
            content += stage_section(item, layout)
            content += pathway_section(item, layout)
            content += spatial_section(item, layout)
        content += paper_section(item)
        content += control_section(item)
    content += transfer_sections()
    content += latency_section(items)
    content += '<p class="note">후속 분석은 기본 결과를 본 뒤 설계한 탐색 실험이다. 여러 단계·과업·비율을 비교했으며 다중 비교 보정은 적용하지 않았다. 집합 겹침이 낮아도 기능이 분리됐다고 단정할 수 없고, 교차 제거 성능과 함께 해석해야 한다. 회로의 역할 이름은 선정 기준에 따른 후보 명칭이다.</p>'
    page(
        "derivatives.html",
        "파생 실험 · 단계 간 간섭과 과업 공유",
        "기본 실험에서 드러난 뉴런의 기여, 단계별 스케일링, 양방향 패칭과 T1·T4 전이를 추가로 분석했다.",
        content,
    )
    print("Derivative report generated")


if __name__ == "__main__":
    main()
