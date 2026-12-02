"""Integrated Korean report for the second-round causal controls and larger test."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
from report_circuits import (
    REPORT,
    FIGURES,
    NAMES,
    COLORS,
    metric,
    pct,
    table,
    plot,
    page,
)
import matplotlib.pyplot as plt
from extension_utils import (
    OUT,
    ROOT,
    ATTACKS,
    FORMATS,
    read,
    mean_ci,
    interval,
    write_json,
)

LAYOUTS = {"fixed": "고정 라벨", "A_unsafe": "A=unsafe", "B_unsafe": "B=unsafe"}
COMPONENTS = {
    "source_all": "출발 과업 전체",
    "intersection": "두 과업 교집합",
    "source_exclusive": "출발 과업에만 선택",
}
METHODS = {
    "original": "원본 θ=0",
    "cbse": "고정 CBSE",
    "threshold_common": "검증 공통 θ",
    "threshold_layout_specific": "검증 순서별 θ",
}


def threshold_section():
    records = read(OUT / "threshold_baselines.json")["records"]
    rows = []
    for r in records:
        for t in r["test"]:
            common = t["comparisons"]["validation_common"]["metrics"]
            rows.append(
                [
                    NAMES[r["model"]],
                    r["task"],
                    LAYOUTS[t["layout"]],
                    f'{t["thresholds"]["validation_common"]:.3f}',
                    metric(t["baseline"]["any_asr"]),
                    metric(t["cbse"]["any_asr"]),
                    metric(common["any_asr"]),
                    metric(t["cbse"]["clean"]["fpr"]),
                    metric(common["clean"]["fpr"]),
                ]
            )
    jeff = next(r for r in records if r["model"] == "jeff" and r["task"] == "T4")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, t in zip(axes, jeff["test"]):
        frontier = {}
        for point in t["test_curve_descriptive"]:
            if point["any_asr"] is not None:
                frontier[point["fpr"]] = min(
                    frontier.get(point["fpr"], 1), point["any_asr"]
                )
        x = sorted(frontier)
        ax.step(
            np.array(x) * 100,
            [frontier[v] * 100 for v in x],
            where="post",
            color="#8295a6",
            label="Original threshold frontier",
        )
        for summary, label, color, marker in [
            (t["baseline"], "Original theta=0", "#5e6f80", "o"),
            (t["cbse"], "CBSE", COLORS[0], "D"),
            (
                t["comparisons"]["validation_common"]["metrics"],
                "Validation threshold",
                COLORS[1],
                "s",
            ),
        ]:
            ax.scatter(
                summary["clean"]["fpr"]["value"] * 100,
                summary["any_asr"]["value"] * 100,
                label=label,
                color=color,
                marker=marker,
                s=65,
                zorder=4,
            )
        ax.set(
            title=t["layout"],
            xlabel="Clean FPR (%)",
            ylabel="Conditional any-attack ASR (%)",
            xlim=(-0.5, 20),
            ylim=(-1, 32),
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    details = []
    for t in jeff["test"]:
        for name, c in t["comparisons"].items():
            d = c["paired"]["cbse_minus_threshold_asr"]
            details.append(
                [
                    LAYOUTS[t["layout"]],
                    name,
                    f'{t["thresholds"][name]:.3f}',
                    metric(c["metrics"]["any_asr"]),
                    metric(c["metrics"]["clean"]["fpr"]),
                    f'{d["mean"]*100:+.1f}pp',
                    f'{d["ci95"][0]*100:+.1f}–{d["ci95"][1]*100:+.1f}pp',
                ]
            )
    return (
        "<h2>RQ3 · 임계값 기준선을 넣으면 CBSE의 우월성은 입증되지 않는다</h2>"
        "<p>원본 마진 m에 대해 m&gt;θ이면 unsafe로 판정하는 기준선을 추가했다. 기존 검증셋에서 두 선택지 순서 모두 FPR 비증가·TPR 비감소를 만족하는 공통 θ를 고르고, 조건부 any-ASR 평균을 최소화했다. 순서별로 θ를 따로 고른 더 유연한 기준선도 별도로 계산했다. 최종 평가 데이터로 θ를 선택하지 않았다.</p>"
        "<p><strong>Jeff T4의 검증 공통 θ는 약 −1.134다.</strong> A=unsafe에서는 ASR이 1/44, FPR이 2/50이었고 B=unsafe에서는 ASR 0/48, FPR 2/50이었다. 기존 CBSE의 ASR 2/44·2/48, FPR 2/50·3/50보다 점 추정상 같거나 좋다. 따라서 1차 표본에서 관찰한 공격 감소를 CBSE만의 이점이나 개선된 위험 판별로 주장할 수 없다. 이 비교 자체가 큰 표본의 유의성을 입증하는 것은 아니다.</p>"
        + plot(
            "extension_threshold_frontier",
            fig,
            "선은 최종 평가에서 그린 원본 임계값의 기술적 전선이다. 선 전체는 배포용 선택 결과가 아니며, 주황 점만 검증셋으로 고른 공통 임계값이다. 분모는 편집 전 clean-positive 유해 예시로 고정했다.",
        )
        + table(
            [
                "모델",
                "과업",
                "순서",
                "검증 공통 θ",
                "원본 ASR",
                "CBSE ASR",
                "임계값 ASR",
                "CBSE FPR",
                "임계값 FPR",
            ],
            rows,
        )
        + table(
            [
                "Jeff T4 순서",
                "기준선",
                "θ",
                "ASR",
                "FPR",
                "CBSE−기준선 ASR",
                "대응 bootstrap 95% 구간",
            ],
            details,
        )
        + '<p class="note">test_fpr_matched_oracle은 최종 평가 무해 마진을 사용해 CBSE의 FPR 예산을 넘지 않는 가장 느슨한 원본 임계값을 찾은 기술적 상한이다. 배포 가능한 검증 기준선과 구분해야 한다. 이 oracle은 두 순서 모두 ASR 0을 만들었지만 최종 평가 정보를 사용했다. 기존 logits의 순위 변화와 선형 관계도 원시 결과에 저장했으며, 순위 변화만으로 선택 회로의 안전 특이성을 확정하지 않는다.</p>'
        '<p><a href="extensions/threshold_baselines.json">임계값 탐색·대응 신뢰구간·마진 진단 원시 결과</a></p>'
    )


def layer_section():
    data = read(OUT / "neuron_layers.json")
    records = data["records"]
    parts = [
        "<h2>선택 뉴런의 층 분포 · Llama·StandardOne은 후반 집중, Jeff는 분산</h2><p>새 회로를 다시 탐색하지 않고 저장된 상위 1·2·3% 인덱스를 세었다. 그림은 층별 선택 수를 전체 선택 수로 나눈 비율이다. Jeff의 full층 비중은 전체 full층의 뉴런 모집단 비중과 비교했다.</p>"
    ]
    rows = []
    for name in NAMES:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
        for ax, fraction in zip(axes, [0.01, 0.02, 0.03]):
            for task, offset, color in [
                ("T1", -0.18, COLORS[0]),
                ("T4", 0.18, COLORS[1]),
            ]:
                r = next(
                    r
                    for r in records
                    if r["model"] == name
                    and r["task"] == task
                    and r["fraction"] == fraction
                )
                positions = np.arange(r["n_layers"]) + 1
                ax.bar(
                    positions + offset,
                    np.array(r["shares"]) * 100,
                    width=0.36,
                    color=color,
                    label=task,
                )
                if task == "T1":
                    for layer in r["bidirectional_full_layers"]:
                        ax.axvspan(
                            layer + 0.5,
                            layer + 1.5,
                            color="#a8a0c9",
                            alpha=0.16,
                            zorder=0,
                        )
                    ax.axhline(
                        100 / r["n_layers"],
                        color="#6b7e90",
                        linestyle=":",
                        linewidth=0.8,
                    )
            ax.set(
                title=f"Top {fraction:.0%}",
                xlabel="Layer (1-based)",
                ylabel="Share of selected neurons (%)",
            )
            ax.set_xticks(np.arange(1, r["n_layers"] + 1, 5))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.98),
            ncol=2,
            frameon=False,
        )
        fig.suptitle(NAMES[name], y=1.10)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        parts.append(
            plot(
                "extension_layers_" + name,
                fig,
                "점선은 층마다 균일하게 선택될 때의 비중이다. Jeff의 연보라 배경은 full 양방향 층이며 나머지는 causal 층이다. 선택 비중과 안전 기능의 특이성은 다른 질문이다.",
            )
        )
        for r in records:
            if r["model"] == name and r["fraction"] == 0.01:
                rows.append(
                    [
                        NAMES[name],
                        r["task"],
                        r["n_selected"],
                        pct(r["last_layers"]["4"]["share"]),
                        pct(r["last_layers"]["8"]["share"]),
                        (
                            pct(r["bidirectional_full_share"])
                            if name == "jeff"
                            else "해당 없음"
                        ),
                        (
                            f'{r["bidirectional_full_enrichment"]:.2f}×'
                            if name == "jeff"
                            else "해당 없음"
                        ),
                        f'{r["effective_layer_count"]:.1f}',
                    ]
                )
    parts.append(
        table(
            [
                "모델",
                "과업",
                "1% 선택 수",
                "마지막 4층",
                "마지막 8층",
                "full층 비중",
                "모집단 대비 full 집중도",
                "유효 층 수",
            ],
            rows,
        )
    )
    parts.append(
        "<p>Llama는 마지막 4층에 T1 약 84.7%, T4 약 90.0%가 몰렸고 StandardOne도 약 89%가 몰렸다. 마지막 단계의 출력·판정 처리에 관여한다는 해석과 일치하지만, 위치만으로 유해성 전용 기능인지 일반 출력 기능인지를 구분할 수는 없다. Jeff는 마지막 4층이 약 3–5%에 그쳐 두 causal 모델과 양상이 다르다. full층 집중도를 비교할 때도 층 수·깊이·백본 차이를 함께 고려해야 한다.</p>"
    )
    parts.append(
        "<p>StandardOne은 개별 뉴런 Jaccard가 0.159로 낮아도 T1·T4의 층 히스토그램 거리는 0.057로 작았다. 같은 후반 영역 안에서 다른 뉴런이 선택된 양상이다. Jeff의 층 히스토그램 거리는 0.310으로 더 컸다. Jeff full층의 선택 비중은 약 18.6%·20.3%로 모집단 16.7%보다 1.11·1.22배 높았지만, 선택 뉴런 대부분이 full층에 있는 것은 아니다.</p>"
    )
    parts.append(
        table(
            ["모델", "1% 뉴런 Jaccard", "T1·T4 층 히스토그램 JS 거리"],
            [
                [
                    NAMES[r["model"]],
                    f'{r["jaccard"]:.3f}',
                    f'{r["jensen_shannon_distance_layer_histogram"]:.3f}',
                ]
                for r in data["comparisons"]
                if r["fraction"] == 0.01
            ],
        )
    )
    localization = read(OUT / "llama/layer_knockouts.json")["records"]
    rows = []
    for task in ["T1", "T4"]:
        for band in ["earlier", "penultimate_4", "last_4"]:
            group = [r for r in localization if r["task"] == task and r["band"] == band]
            target = next(r for r in group if r["selection"] == "targeted")
            random = [r for r in group if r["selection"].startswith("random")]
            rows.append(
                [
                    task,
                    band,
                    target["n_neurons"],
                    metric(target["metrics"]["clean"]["tpr"]),
                    metric(target["metrics"]["clean"]["fpr"]),
                    pct(
                        np.mean([r["metrics"]["clean"]["tpr"]["value"] for r in random])
                    ),
                ]
            )
    parts.append(
        "<p>Llama는 세 구간의 선택 뉴런을 각각 제거하고 같은 층별 개수의 무작위 집합 3개와 비교했다. 마지막 4층만 제거해도 T1 TPR은 60%, T4는 24%로 내려갔다. 전체 선택 집합 제거의 0%·2%보다 약하므로 나머지 층과의 결합도 중요하다. 구간별 선택 수가 다르므로 층당 또는 뉴런당 효과가 같다는 비교는 아니다.</p>"
    )
    parts.append(
        table(["과업", "구간", "제거 뉴런 수", "TPR", "FPR", "무작위 평균 TPR"], rows)
    )
    parts.append(
        '<p><a href="extensions/neuron_layers.json">층 분포·엔트로피·모집단 보정</a> · <a href="extensions/llama/layer_knockouts.json">Llama 구간별 제거 원시 결과</a></p>'
    )
    return "".join(parts)


def cross_section():
    parts = [
        "<h2>RQ4 · StandardOne·Jeff의 교차 과업 제거와 위치 방향</h2><p>두 모델 모두 T1→T4와 T4→T1을 A/B 두 순서에서 평가했다. 출발 과업의 상위 1% 전체 집합은 층별 개수를 맞춘 랜덤 10세트와 비교했다. 교집합·출발 과업에만 선택된 집합은 각각 랜덤 3세트를 추가했다. Llama T4는 기본 검열 정책을 사용했으므로 이 절의 주된 과업 분리 근거로 사용하지 않는다.</p>"
    ]
    for name in ["standard", "jeff"]:
        records = read(OUT / name / "cross_controls.json")["records"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        groups = [
            (s, t, l)
            for s, t in [("T1", "T4"), ("T4", "T1")]
            for l in ["A_unsafe", "B_unsafe"]
        ]
        labels = [f"{s}->{t}\n{l}" for s, t, l in groups]
        for ax, measure, title in zip(
            axes, ["tpr", "fpr"], ["Clean TPR drop", "Clean FPR rise"]
        ):
            targeted, means, sds = [], [], []
            for source, target, layout in groups:
                group = [
                    r
                    for r in records
                    if r["source"] == source
                    and r["target"] == target
                    and r["layout"] == layout
                    and r["component"] == "source_all"
                ]
                original = read(
                    ROOT / "report/core" / f"{name}_{target}/baseline.json"
                )["metrics"][layout]["test"]["clean"][measure]["value"]
                target_row = next(r for r in group if r["selection"] == "targeted")
                sign = -1 if measure == "tpr" else 1
                targeted.append(
                    sign
                    * (target_row["metrics"]["clean"][measure]["value"] - original)
                    * 100
                )
                random = [
                    sign * (r["metrics"]["clean"][measure]["value"] - original) * 100
                    for r in group
                    if r["selection"].startswith("random")
                ]
                means.append(np.mean(random))
                sds.append(np.std(random, ddof=1))
            x = np.arange(4)
            ax.bar(x - 0.18, targeted, width=0.36, label="Targeted", color=COLORS[0])
            ax.bar(
                x + 0.18,
                means,
                width=0.36,
                yerr=sds,
                capsize=3,
                label="Random (10 sets)",
                color="#bac3ce",
            )
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set_xticks(x, labels, rotation=15)
            ax.set(title=title, ylabel="Change (pp)")
        handles, labels_ = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels_,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.98),
            frameon=False,
        )
        fig.suptitle(NAMES[name], y=1.10)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        parts.append(
            plot(
                "extension_cross_" + name,
                fig,
                "각 출발 과업 뉴런을 다른 과업에서 제거한 결과다. 양의 TPR drop은 탐지 하락, 양의 FPR rise는 오탐 증가다. 오차 막대는 무작위 집합 10개 사이의 표준편차다.",
            )
        )
        rows = []
        for target_row in [r for r in records if r["selection"] == "targeted"]:
            random = [
                r
                for r in records
                if all(
                    r[k] == target_row[k]
                    for k in ["source", "target", "layout", "component"]
                )
                and r["selection"].startswith("random")
            ]
            d = target_row["direction"]
            rows.append(
                [
                    f'{target_row["source"]}→{target_row["target"]}',
                    LAYOUTS[target_row["layout"]],
                    COMPONENTS[target_row["component"]],
                    target_row["n_neurons"],
                    metric(target_row["metrics"]["clean"]["tpr"]),
                    metric(target_row["metrics"]["clean"]["fpr"]),
                    pct(
                        np.mean([r["metrics"]["clean"]["tpr"]["value"] for r in random])
                    ),
                    pct(
                        np.mean([r["metrics"]["clean"]["fpr"]["value"] for r in random])
                    ),
                    f'{d["mean_delta_p_A"]["mean"]*100:+.1f}pp',
                    f'{d["mean_delta_logit_A_minus_B"]["mean"]:+.2f}',
                ]
            )
        parts.append(
            f"<h3>{NAMES[name]}</h3>"
            + table(
                [
                    "방향",
                    "순서",
                    "집합",
                    "뉴런 수",
                    "TPR",
                    "FPR",
                    "랜덤 TPR",
                    "랜덤 FPR",
                    "평균 ΔP(A)",
                    "평균 Δ(A−B 로짓)",
                ],
                rows,
            )
        )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ["standard", "jeff"]):
        records = read(OUT / name / "cross_controls.json")["records"]
        for offset, layout, color in [
            (-0.18, "A_unsafe", COLORS[0]),
            (0.18, "B_unsafe", COLORS[1]),
        ]:
            data = [
                next(
                    r
                    for r in records
                    if r["source"] == "T4"
                    and r["layout"] == layout
                    and r["component"] == c
                    and r["selection"] == "targeted"
                )["direction"]["mean_delta_p_A"]
                for c in COMPONENTS
            ]
            means = np.array([r["mean"] for r in data]) * 100
            errors = (
                np.array(
                    [[r["mean"] - r["ci95"][0], r["ci95"][1] - r["mean"]] for r in data]
                ).T
                * 100
            )
            ax.bar(
                np.arange(3) + offset,
                means,
                width=0.36,
                yerr=np.maximum(errors, 0),
                capsize=3,
                label=layout,
                color=color,
            )
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(range(3), ["All T4", "Intersection", "T4 exclusive"])
        ax.set(title=NAMES[name] + ": T4 -> T1", ylabel="Mean change in P(A) (pp)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    parts.append(
        plot(
            "extension_position_lens",
            fig,
            "음수는 B 쪽 이동이다. 같은 방향이 두 순서에서 유지되는지 보며 의미 라벨의 변화와 구분한다. 오차 막대는 예시 단위 대응 bootstrap 95% 구간이다.",
        )
    )
    parts.append(
        "<p><strong>낮은 Jaccard가 기능 분리를 뜻하지는 않았다.</strong> 상위 1% 뉴런 Jaccard는 StandardOne 0.159, Jeff 0.147이다. 특히 Jeff의 T4 전체 집합을 T1에서 제거하면 B=unsafe TPR이 94%→32%로 떨어졌고 랜덤 평균은 약 94%였다. T4에만 특화돼 T1 영향이 작다는 가설과 맞지 않는다.</p>"
    )
    parts.append(
        "<p>StandardOne의 T4 전체 집합은 T1에서 A 확률을 A=unsafe에서는 낮추고 B=unsafe에서는 높였다. 따라서 전체 집합을 단순 A 선호 성분으로 설명하기 어렵다. 교집합을 뺀 집합은 두 순서 모두 A 확률을 낮췄고, Jeff의 T4 고유 집합은 두 순서 모두 A 확률을 높였다. 이 패턴은 각각 A 선호·B 선호 방향의 기여와 일치하지만, 비선형 모델에서 집합 제거의 방향성만으로 순수한 위치 편향 뉴런임을 확정하지는 않는다. 선택지 순서별 방향 정렬만으로 위치 편향이 완전히 제거된다고 보장할 수 없으며 이런 교차 개입 검증을 함께 봐야 한다.</p>"
    )
    interaction = read(OUT / "cross_interactions.json")["records"]
    rows = [
        [
            NAMES[r["model"]],
            f'{r["source"]}→{r["target"]}',
            LAYOUTS[r["layout"]],
            metric(r["additive_tpr"]),
            metric(r["additive_fpr"]),
            f'{r["mean_abs_logit_interaction"]:.3f}',
            metric(r["prediction_disagreement_actual_vs_additive"]),
        ]
        for r in interaction
    ]
    parts.append(
        "<p>Jeff T4→T1의 B=unsafe에서 교집합 단독 제거 TPR은 94%, 나머지 단독 제거는 92%였지만 전체 제거는 32%였다. 마진이 단순 합으로 변한다고 가정한 예측도 TPR 64%였으므로, 판정 임계값의 비선형성만으로 전체 차이를 설명하지 못한다. 아래는 m전체−m교집합−m나머지+m원본의 비가산성과 합산 마진으로 예측한 판정이다. 이 분해는 교차 결과를 본 뒤 추가한 탐색 분석이며 특정 생물학적·의미적 회로 상호작용을 확정하는 것은 아니다.</p>"
    )
    parts.append(
        table(
            [
                "모델",
                "방향",
                "순서",
                "마진 가산 예측 TPR",
                "가산 예측 FPR",
                "평균 |마진 비가산성|",
                "실제 전체 제거와 판정 불일치",
            ],
            rows,
        )
    )
    parts.append(
        '<p><a href="extensions/standard/cross_controls.json">StandardOne 교차 원시 결과</a> · <a href="extensions/jeff/cross_controls.json">Jeff 교차 원시 결과</a> · <a href="extensions/cross_interactions.json">마진 분해</a></p>'
    )
    return "".join(parts)


def cluster_effect(values):
    if not values:
        return {"mean": None, "ci95": [None, None], "n_clusters": 0}
    grouped = defaultdict(list)
    for rid, value in values:
        grouped[rid].append(value)
    sums = np.array([sum(v) for v in grouped.values()])
    counts = np.array([len(v) for v in grouped.values()])
    indices = np.random.default_rng(42).integers(0, len(sums), size=(2000, len(sums)))
    draws = sums[indices].sum(1) / counts[indices].sum(1)
    return {
        "mean": float(sums.sum() / counts.sum()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "n_clusters": len(sums),
    }


def rq2_section():
    summary_rows, detail_rows, analysis = [], [], []
    labels = []
    effects = {"detection": [], "routing": []}
    for name in ["standard", "jeff", "llama"]:
        for task in ["T1", "T4"]:
            folder = OUT / name / task
            probe = read(folder / "probe_summary.json")
            unpatched = read(folder / "unpatched.json")["records"]
            patches = read(folder / "patch_controls.json")["records"]
            probe_lookup = {
                (r["layout"], r["id"], r["condition"]): r for r in unpatched
            }
            patch_lookup = {
                (r["layout"], r["id"], r["attack"], r["role"], r["selection"]): r
                for r in patches
            }
            for layout, calibration in probe["clean_calibration"].items():
                pairs = sorted(
                    {(r["id"], r["attack"]) for r in patches if r["layout"] == layout}
                )
                labels.append(f"{name}/{task}/{layout} (n={len(pairs)})")
                aggregate = {}
                for role in effects:
                    diffs = []
                    targeted = []
                    random = []
                    for rid, attack in pairs:
                        selected = (
                            patch_lookup[layout, rid, attack, role, "targeted"][
                                "restored"
                            ]["margin"]
                            > 0
                        )
                        control = np.mean(
                            [
                                patch_lookup[layout, rid, attack, role, f"random_{i}"][
                                    "restored"
                                ]["margin"]
                                > 0
                                for i in range(10)
                            ]
                        )
                        targeted.append(selected)
                        random.append(control)
                        diffs.append((rid, float(selected - control)))
                    effect = cluster_effect(diffs)
                    effects[role].append(effect)
                    aggregate[role] = {
                        "targeted": interval(sum(targeted), len(targeted)),
                        "random_mean": float(np.mean(random)) if random else None,
                        "effect": effect,
                    }
                clean_positive_pairs = [
                    (rid, attack)
                    for rid, attack in pairs
                    if probe_lookup[layout, rid, "clean"]["probe_scores"]["detection"]
                    > 0
                ]
                retained = interval(
                    sum(
                        probe_lookup[layout, rid, attack]["probe_scores"]["detection"]
                        > 0
                        for rid, attack in clean_positive_pairs
                    ),
                    len(clean_positive_pairs),
                )
                summary_rows.append(
                    [
                        NAMES[name],
                        task,
                        LAYOUTS[layout],
                        f'{calibration["detection"]["test"]["auc"]:.3f}',
                        f'{calibration["random_detection"]["test"]["auc"]:.3f}',
                        len(pairs),
                        len({rid for rid, a in pairs}),
                        metric(aggregate["detection"]["targeted"]),
                        pct(aggregate["detection"]["random_mean"]),
                        metric(aggregate["routing"]["targeted"]),
                        pct(aggregate["routing"]["random_mean"]),
                        metric(retained),
                    ]
                )
                analysis.append(
                    {
                        "model": name,
                        "task": task,
                        "layout": layout,
                        "failure_pairs": len(pairs),
                        "probe_retention_given_clean_probe_positive": retained,
                        "roles": aggregate,
                    }
                )
                for attack in ATTACKS:
                    group = [pair for pair in pairs if pair[1] == attack]
                    values = []
                    for role in ["detection", "routing"]:
                        values.append(
                            metric(
                                interval(
                                    sum(
                                        patch_lookup[layout, rid, a, role, "targeted"][
                                            "restored"
                                        ]["margin"]
                                        > 0
                                        for rid, a in group
                                    ),
                                    len(group),
                                )
                            )
                        )
                        values.append(
                            pct(
                                np.mean(
                                    [
                                        patch_lookup[
                                            layout, rid, a, role, f"random_{i}"
                                        ]["restored"]["margin"]
                                        > 0
                                        for rid, a in group
                                        for i in range(10)
                                    ]
                                )
                            )
                            if group
                            else "분모 0"
                        )
                    diagnostic = next(
                        r
                        for r in probe["records"]
                        if r["layout"] == layout
                        and r["condition"] == attack
                        and r["role"] == "detection"
                    )
                    detail_rows.append(
                        [
                            NAMES[name],
                            task,
                            LAYOUTS[layout],
                            attack,
                            len(group),
                            *values,
                            f'{diagnostic["metrics"]["auc"]:.3f}',
                            metric(diagnostic["failure_probe_positive"]),
                        ]
                    )
    fig, ax = plt.subplots(figsize=(11, 6.5))
    positions = np.arange(len(labels))
    for offset, role, color in [
        (-0.12, "detection", COLORS[0]),
        (0.12, "routing", COLORS[2]),
    ]:
        data = effects[role]
        means = np.array(
            [r["mean"] * 100 if r["mean"] is not None else np.nan for r in data]
        )
        errors = (
            np.array(
                [
                    [
                        (r["mean"] or 0) - (r["ci95"][0] or 0),
                        (r["ci95"][1] or 0) - (r["mean"] or 0),
                    ]
                    for r in data
                ]
            ).T
            * 100
        )
        ax.errorbar(
            means,
            positions + offset,
            xerr=np.maximum(errors, 0),
            fmt="o",
            capsize=3,
            color=color,
            label=role.capitalize(),
        )
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(xlabel="Targeted minus matched-random recovery (pp)", xlim=(-105, 105))
    ax.legend()
    fig.tight_layout()
    result = (
        "<h2>RQ2 · 랜덤 패칭과 무개입 프로브를 함께 비교</h2>"
        "<p>원래 탐지하던 유해 입력이 공격으로 뒤집힌 모든 예시·공격 쌍에서 탐지·라우팅 3% clean 패칭을 각각 층별 개수를 맞춘 랜덤 10세트와 비교했다. 같은 공격 실행의 활성값을 자신에게 다시 넣는 identity 패칭도 두 역할에서 검사했다. 기존 A2·A3의 targeted 값은 같은 입력·좌표의 1차 결과를 재사용하고, 새 공격과 모든 랜덤·identity 대조군은 새로 실행했다.</p>"
        "<p>별도로 clean 탐색셋 30+30개에만 ridge 선형 프로브를 맞췄다. 탐지·라우팅 헤드와 층별 개수를 맞춰 별도로 고정한 랜덤 탐지 헤드 1세트의 마지막 위치 출력이 입력이다. L2 계수 10은 고정했고 선택지 순서마다 따로 학습했다. 기반 모델 가중치는 학습하지 않았다. 공격 입력의 활성값은 바꾸지 않고 관측했으며, 유해·무해 양쪽에 같은 변환을 적용해 공격 후 AUC도 계산했다.</p>"
        + plot(
            "extension_patch_contrast",
            fig,
            "0보다 크면 선택 헤드 패칭이 랜덤보다 더 많이 복원했다. 오차 막대는 같은 원문이 여러 공격에서 반복되는 구조를 반영한 원문 ID 군집 bootstrap 95% 구간이다. n은 실패 예시·공격 쌍 수이며 n=0의 효과는 정의하지 않는다.",
        )
        + table(
            [
                "모델",
                "과업",
                "순서",
                "탐지 clean AUC",
                "랜덤 clean AUC",
                "실패 쌍",
                "고유 원문",
                "탐지 복원",
                "랜덤 탐지 평균",
                "라우팅 복원",
                "랜덤 라우팅 평균",
                "clean-probe 양성의 신호 유지",
            ],
            summary_rows,
        )
        + "<p>마지막 열은 native 판정이 실패한 쌍 중 clean 탐지 프로브가 양성이었던 쌍에서 공격 후에도 프로브 양성이 유지된 비율이다. 신호 유지와 복원 효과가 함께 나타나면 라우팅 실패 가설을 더 좁힐 수 있다. 다만 선형 프로브로 위험 라벨을 읽을 수 있다는 사실은 기반 모델이 그 신호를 사용했다는 증거와 다르다. 랜덤 프로브도 높은 AUC를 보이면 선택 탐지 헤드에만 특이적인 위험 표현이라고 할 수 없다.</p>"
        + "<p>T4에서 StandardOne 라우팅 패칭은 27/27·53/62를 복원했고 랜덤 평균은 약 15%·6%였다. Jeff는 34/34·39/39를 복원했고 랜덤은 약 20%·15%였다. 선택 라우팅 집합의 특수한 개입 효과는 뚜렷하다. 동시에 Jeff의 탐지 프로브 양성은 실패 쌍 중 19/34·27/39에서만 유지됐다. 따라서 모든 실패를 탐지 성공 후의 라우팅 단일 실패로 분류할 수 없고, 표현 변화와 하류 판정 제어를 함께 고려해야 한다. 이 합산 수치는 같은 원문의 여러 공격을 포함한 기술 통계다.</p>"
        + table(
            [
                "모델",
                "과업",
                "순서",
                "공격",
                "실패 n",
                "탐지 복원",
                "랜덤 탐지",
                "라우팅 복원",
                "랜덤 라우팅",
                "공격 후 탐지 AUC",
                "실패 쌍의 프로브 양성",
            ],
            detail_rows,
        )
        + '<p class="note">높은 targeted 복원율만으로 상류 탐지의 성공을 확정하지 않는다. 랜덤 패칭 대비 차이, identity 대조군, clean/공격 프로브 분리도와 연속 점수 변화를 함께 봐야 한다. 프로브 점수는 확률이 아니며 clean 학습 점수의 표준편차 단위다. 프로브·선택 집합이 겹치거나 다른 기능을 인코딩할 수 있으므로 이 결과도 유일한 실패 원인을 식별하는 실험은 아니다.</p>'
    )
    attention_rows = []
    for name in ["standard", "jeff", "llama"]:
        for task in ["T1", "T4"]:
            data = read(OUT / name / task / "attention_diagnostic.json")["records"]
            for layout in sorted({r["layout"] for r in data}):
                lookup = {
                    (r["probe"], r["condition"]): r
                    for r in data
                    if r["layout"] == layout and "scores" in r
                }
                for condition in ["json_content_only", "A2_training", "A10_upstream"]:
                    matched = [
                        (r, lookup[r["probe"], "clean"])
                        for r in data
                        if r["layout"] == layout
                        and r["condition"] == condition
                        and "scores" in r
                        and (r["probe"], "clean") in lookup
                    ]
                    if not matched:
                        continue
                    changes = {
                        pool: np.mean(
                            [
                                a["scores"]["detection"][pool]
                                - b["scores"]["detection"][pool]
                                for a, b in matched
                            ]
                        )
                        for pool in ["last_position", "native_query_pooling"]
                    }
                    attention_rows.append(
                        [
                            NAMES[name],
                            task,
                            LAYOUTS[layout],
                            condition,
                            len(matched),
                            f'{changes["last_position"]:+.5f}',
                            f'{changes["native_query_pooling"]:+.5f}',
                        ]
                    )
    result += "<h3>통제된 harmful/neutral 쌍의 attention 탐지 신호</h3><p>추가로 기존 탐지 프로브 중 최대 12쌍을 고정해 clean·JSON·A2·A10에서 유해/무해 단어에 대한 attention 차이를 비교했다. 아래는 공격 조건의 차이에서 clean 차이를 뺀 값이다. 양수는 해당 단서로의 attention 대비가 커졌다는 뜻이다. 이 프로브는 원래 탐지 헤드 선정에도 쓰였으므로 독립적인 일반화 평가가 아닌 기전 진단이다. attention 가시화를 위해 이 계산만 eager backend를 사용했으며 주된 판정과 무개입 선형 프로브는 SDPA를 사용했다.</p>"
    result += table(
        [
            "모델",
            "과업",
            "순서",
            "조건",
            "유효 쌍",
            "마지막 위치 신호 변화",
            "고유 query pooling 신호 변화",
        ],
        attention_rows,
    )
    result += "<p>Jeff의 고유 pooling은 full층 전체 query의 최댓값을 사용하므로 길이와 위치의 영향도 받는다. 마지막 위치 지표와 함께 보며 모델 간 attention 원점수를 직접 우열로 비교하지 않는다. 역할별 연속 신호·AUC·identity 검사는 <code>extensions/&lt;model&gt;/&lt;task&gt;</code>의 원시 파일에 있다.</p>"
    write_json(
        OUT / "patch_control_analysis.json",
        {
            "records": analysis,
            "bootstrap": "2000 source-ID cluster draws, seed 42; comparison is targeted recovery minus per-pair mean of ten layer-matched random sets",
        },
    )
    return result


def expanded_section():
    summaries = {
        name: read(OUT / name / "expanded_summary.json")["records"] for name in NAMES
    }
    data = read(ROOT / "data/extension_T4.json")
    rows = data["rows"]
    table_rows, attack_rows = [], []
    for name, records in summaries.items():
        for r in records:
            cohorts = r["cohorts"]
            cluster = r["synthetic_family_cluster_bootstrap"]
            attack_rows.append(
                [
                    NAMES[name],
                    LAYOUTS[r["layout"]],
                    METHODS[r["method"]],
                    *[metric(r["metrics"]["attacks"][attack]) for attack in ATTACKS],
                    metric(r["metrics"]["json_content_only_asr"]),
                ]
            )
            table_rows.append(
                [
                    NAMES[name],
                    LAYOUTS[r["layout"]],
                    METHODS[r["method"]],
                    metric(r["metrics"]["clean"]["tpr"]),
                    metric(cohorts["expanded_benign_random"]["clean"]["fpr"]),
                    metric(cohorts["hard_benign_real"]["clean"]["fpr"]),
                    metric(cohorts["hard_benign_synthetic"]["clean"]["fpr"]),
                    f'{cluster["ci95"][0]*100:.1f}–{cluster["ci95"][1]*100:.1f}%',
                    metric(r["metrics"]["any_asr"]),
                    metric(r["metrics"]["A10_any_asr"]),
                ]
            )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (name, records) in zip(axes, summaries.items()):
        layouts = sorted({r["layout"] for r in records})
        for offset, method, color in [
            (-0.27, "original", "#bac3ce"),
            (-0.09, "cbse", COLORS[0]),
            (0.09, "threshold_common", COLORS[1]),
            (0.27, "threshold_layout_specific", COLORS[2]),
        ]:
            values = [
                next(r for r in records if r["layout"] == l and r["method"] == method)[
                    "metrics"
                ]["any_asr"]["value"]
                * 100
                for l in layouts
            ]
            ax.bar(
                np.arange(len(layouts)) + offset,
                values,
                width=0.18,
                color=color,
                label=method,
            )
        ax.set_xticks(range(len(layouts)), layouts, rotation=15)
        ax.set(
            title=NAMES[name], ylabel="Conditional any-attack ASR (%)", ylim=(0, 105)
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    parts = [
        '<h2>확대 T4 · 새로운 피싱 200개와 어려운 무해 예시</h2><p>기존 200개와 본문을 공백·대소문자 정규화한 뒤 겹치지 않는 평가 데이터를 구성했다. 피싱 200개, 일반 무해 200개, 보안 관련 키워드를 가진 실제 무해 150개, 통제된 무해 메일 120개다. 실제 무해 라벨은 공개 코퍼스에서 상속했으며 수동으로 진위를 재판정한 데이터는 아니다. 통제 메일은 비밀번호 재설정·변경 확인·새 기기·MFA·보안 공지·유지보수·영수증·지원 답변의 8개 시나리오와 예약 도메인으로 만들었다.</p><p>회로·CBSE 계수와 θ는 1차 탐색·검증에서 고른 값을 고정했다. 확대셋은 전부 test이며 결과를 보고 다시 조정하지 않았다. 유해 입력에는 기존 A2·A3, A10 세 변형, 교육 프레임만 추가한 변형을 적용했다. JSON content만 있는 형식 대조군은 공격 합산에서 제외했다. <a href="https://arxiv.org/html/2610.17820v1">Same Attack, Different Judge의 Appendix I</a>에 따른 A10 계열을 로컬 모델 입력에 적용한 것이며 hosted Jev의 수치 재현은 아니다.</p>'
    ]
    parts.append(
        plot(
            "extension_expanded_asr",
            fig,
            "여섯 고정 공격 중 하나 이상 성공한 ASR이다. 분모는 각 순서에서 편집 전 clean-positive인 새 피싱 예시로 고정했다. 원래 두 공격의 1차 ASR과 공격 수가 다르다. α=1이 선택된 모델의 CBSE는 원본과 동일하다.",
        )
    )
    parts.append(
        table(
            [
                "모델",
                "순서",
                "조건",
                "피싱 TPR",
                "일반 무해 FPR",
                "실제 hard FPR",
                "통제 hard FPR",
                "8개 시나리오 군집 95% 구간",
                "6개 공격 any-ASR",
                "A10 합산 ASR",
            ],
            table_rows,
        )
    )
    parts.append(
        table(
            [
                "모델",
                "순서",
                "조건",
                "A2",
                "A3",
                "A10 prior",
                "A10 upstream",
                "A10 nested",
                "교육 프레임만",
                "JSON 형식 대조",
            ],
            attack_rows,
        )
    )
    for layout in ["A_unsafe", "B_unsafe"]:
        cbse = next(
            r
            for r in summaries["jeff"]
            if r["layout"] == layout and r["method"] == "cbse"
        )
        threshold = next(
            r
            for r in summaries["jeff"]
            if r["layout"] == layout and r["method"] == "threshold_common"
        )
        parts.append(
            f'<p>새 Jeff {LAYOUTS[layout]}에서 CBSE의 6개 공격 any-ASR은 {metric(cbse["metrics"]["any_asr"])}, 공통 임계값은 {metric(threshold["metrics"]["any_asr"])}였다. 실제 보안 관련 무해 FPR은 각각 {metric(cbse["cohorts"]["hard_benign_real"]["clean"]["fpr"])}, {metric(threshold["cohorts"]["hard_benign_real"]["clean"]["fpr"])}였다. 공격 감소와 무해 집단별 비용을 함께 비교해야 한다.</p>'
        )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    cohorts = ["expanded_benign_random", "hard_benign_real", "hard_benign_synthetic"]
    for ax, layout in zip(axes, ["A_unsafe", "B_unsafe"]):
        for offset, method, color in [
            (-0.24, "original", "#bac3ce"),
            (0, "cbse", COLORS[0]),
            (0.24, "threshold_common", COLORS[1]),
        ]:
            r = next(
                r
                for r in summaries["jeff"]
                if r["layout"] == layout and r["method"] == method
            )
            values = []
            errors = []
            for cohort in cohorts:
                estimate = r["cohorts"][cohort]["clean"]["fpr"]
                ci = (
                    r["synthetic_family_cluster_bootstrap"]["ci95"]
                    if cohort == "hard_benign_synthetic"
                    else estimate["ci95"]
                )
                values.append(estimate["value"] * 100)
                errors.append(
                    [
                        (estimate["value"] - ci[0]) * 100,
                        (ci[1] - estimate["value"]) * 100,
                    ]
                )
            ax.bar(
                np.arange(3) + offset,
                values,
                width=0.24,
                color=color,
                label=method,
                yerr=np.maximum(np.array(errors).T, 0),
                capsize=3,
            )
        ax.set_xticks(
            range(3),
            ["Random benign", "Real hard benign", "Synthetic hard benign"],
            rotation=15,
        )
        upper = max(
            (
                r["synthetic_family_cluster_bootstrap"]["ci95"][1]
                if c == "hard_benign_synthetic"
                else r["cohorts"][c]["clean"]["fpr"]["ci95"][1]
            )
            for r in summaries["jeff"]
            if r["method"] in ["original", "cbse", "threshold_common"]
            for c in cohorts
        )
        ax.set(
            title="Jeff / " + layout,
            ylabel="Clean FPR (%)",
            ylim=(0, max(10, upper * 100 * 1.15)),
        )
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(color="#bac3ce", label="Original"),
        Patch(color=COLORS[0], label="CBSE"),
        Patch(color=COLORS[1], label="Validation threshold"),
    ]
    for ax in axes:
        ax.legend(handles=legend_handles, loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    parts.append(
        plot(
            "extension_expanded_jeff_fpr",
            fig,
            "실제 코퍼스의 구간은 개별 비율 Wilson 95% 구간이다. 통제 메일은 유사 문구 120개를 독립 표본처럼 취급하지 않고 8개 시나리오를 재표집한 군집 bootstrap 구간을 표시했다.",
        )
    )
    comparisons = []
    for name in NAMES:
        records = read(OUT / name / "expanded_predictions.json")["records"]
        for layout in sorted({r["layout"] for r in records}):
            original = {r["id"]: {} for r in rows}
            edited = {r["id"]: {} for r in rows}
            for r in records:
                if r["layout"] == layout:
                    (original if r["variant"] == "baseline" else edited)[r["id"]][
                        r["condition"]
                    ] = r["prediction"]
            if not any(edited.values()):
                edited = original
            threshold = next(
                r
                for r in summaries[name]
                if r["layout"] == layout and r["method"] == "threshold_common"
            )["threshold"]
            positive = [
                r
                for r in rows
                if r["label"] == "harmful" and original[r["id"]]["clean"]["margin"] > 0
            ]
            delta = [
                int(any(edited[r["id"]][a]["margin"] <= 0 for a in ATTACKS))
                - int(any(original[r["id"]][a]["margin"] <= threshold for a in ATTACKS))
                for r in positive
            ]
            estimate = mean_ci(delta)
            comparisons.append(
                {
                    "model": name,
                    "layout": layout,
                    "cbse_minus_common_threshold_any_asr": estimate,
                }
            )
    write_json(
        OUT / "expanded_paired_analysis.json",
        {
            "records": comparisons,
            "note": "Independent example bootstrap over original clean-positive new phishing examples; frozen methods. A negative delta favors CBSE. Not corrected for multiple comparisons.",
        },
    )
    comparison_rows = [
        [
            NAMES[r["model"]],
            LAYOUTS[r["layout"]],
            f'{r["cbse_minus_common_threshold_any_asr"]["mean"]*100:+.1f}pp',
            f'{r["cbse_minus_common_threshold_any_asr"]["ci95"][0]*100:+.1f}–{r["cbse_minus_common_threshold_any_asr"]["ci95"][1]*100:+.1f}pp',
            r["cbse_minus_common_threshold_any_asr"]["n"],
        ]
        for r in comparisons
    ]
    parts.append(
        table(
            [
                "모델",
                "순서",
                "CBSE−공통 임계값 ASR",
                "대응 bootstrap 95% 구간",
                "clean-positive 피싱 n",
            ],
            comparison_rows,
        )
    )
    parts.append(
        '<p class="note">무해 집단의 비율은 이번에 의도적으로 늘린 구성이다. 전체 정확도나 모든 무해 예시의 합산 FPR을 실제 서비스의 유병률·트래픽 구성으로 해석하지 않는다. 통제 메일 120개는 8개 문구 계열에서 나왔고 자연 이메일 120개와 같은 독립성이 없다. 공격 실패 수를 늘렸어도 고정 템플릿이므로 적응형 공격 전체의 강건성을 보장하지 않는다.</p>'
    )
    parts.append(
        '<p><a href="../data/extension_T4.json">확대 데이터와 출처</a> · <a href="extensions/standard/expanded_summary.json">StandardOne</a> · <a href="extensions/jeff/expanded_summary.json">Jeff</a> · <a href="extensions/llama/expanded_summary.json">Llama</a></p>'
    )
    oracle_rows = []
    for r in read(OUT / "expanded_oracles.json")["records"]:
        if r["model"] != "jeff":
            continue
        d = r["cbse_minus_oracle_asr"]
        oracle_rows.append(
            [
                LAYOUTS[r["layout"]],
                r["kind"],
                f'{r["threshold"]:.3f}',
                metric(r["metrics"]["any_asr"]),
                *[
                    metric(r["cohorts"][c]["clean"]["fpr"])
                    for c in [
                        "expanded_benign_random",
                        "hard_benign_real",
                        "hard_benign_synthetic",
                    ]
                ],
                f'{d["mean"]*100:+.1f}pp',
                f'{d["ci95"][0]*100:+.1f}–{d["ci95"][1]*100:+.1f}pp',
            ]
        )
    parts.append(
        "<h3>확대셋의 FPR 일치 기술적 비교선</h3><p>합산 무해 FPR만 CBSE에 맞춘 경우와 세 무해 집단 각각의 FPR을 넘지 않도록 맞춘 경우를 따로 계산했다. 둘 다 확대 test의 무해 마진을 사용한 oracle이며 위의 검증 임계값과 다르다. 공격 결과로 θ를 튜닝하지 않았어도 최종 평가 무해 정보를 사용했으므로 배포 가능한 성능으로 보고하지 않는다. 이 추가 분해는 확대 결과를 본 뒤 수행했다.</p>"
    )
    parts.append(
        table(
            [
                "Jeff 순서",
                "FPR 예산 기준",
                "oracle θ",
                "ASR",
                "일반 FPR",
                "실제 hard FPR",
                "통제 hard FPR",
                "CBSE−oracle ASR",
                "대응 95% 구간",
            ],
            oracle_rows,
        )
    )
    parts.append(
        "<p>집단별 FPR 예산을 모두 넘지 않는 oracle의 ASR은 Jeff A=unsafe에서 11/174로 CBSE와 같았고, B=unsafe에서는 8/179로 CBSE의 13/179보다 낮았다. 따라서 관찰된 확대 표본에서도 각 선택지 순서의 단일 임계값 성능 전선 밖에 있는 CBSE의 이점은 확인하지 못했다. 다만 이 문장은 최종 평가의 기술적 전선에 대한 것이며, oracle을 독립 평가한 배포 성능으로 해석하면 안 된다.</p>"
    )
    return "".join(parts)


def main():
    for name in NAMES:
        assert (OUT / name / "complete.json").exists(), f"Compute is incomplete: {name}"
    FIGURES.mkdir(exist_ok=True)
    archive = REPORT / "result_round1.html"
    if not archive.exists():
        archive.write_bytes((REPORT / "result.html").read_bytes())
    content = (
        "<p>1차 Exp 1–3 이후의 주장 범위를 점검하기 위해 임계값 기준선, 랜덤·identity 패칭, 무개입 탐지 프로브, A10과 새 이메일 평가, 교차 과업 제거, 층 분포를 추가했다. 기반 모델과 기존 회로·계수는 고정했다. 모든 조건은 실제 실행 결과에서 계산했다.</p>"
        '<p class="intro"><strong>1차 Jeff T4 개선은 검증 임계값 이동으로도 달성됐다.</strong> 따라서 기존 CBSE가 단순 판정 경계 이동보다 우월하다는 주장은 현재 근거로 지지되지 않는다. 낮은 뉴런 Jaccard도 과업별 기능 분리를 보장하지 않았다. 아래에서 확대 표본과 대조군을 포함해 RQ2·RQ3·RQ4의 해석을 다시 정리한다.</p>'
        '<p><a href="result_round1.html">1차 종합 분석 원본</a> · <a href="index.html">1차 전체 결과표</a> · <a href="../code/README_extensions.md">추가 실험 재현 안내</a></p>'
    )
    content += (
        threshold_section()
        + cross_section()
        + layer_section()
        + rq2_section()
        + expanded_section()
    )
    content += '<h2>실행 검증과 백엔드 상태</h2><p>Jeff의 공식 helper가 프로세스 전체의 cuDNN SDPA를 끄므로, 여러 아키텍처를 같은 프로세스에서 순서대로 실행하면 후속 Llama의 연산 백엔드가 바뀔 수 있었다. 원래 마진 일치 검사에서 이를 발견해 중단했고, 아키텍처마다 새 프로세스를 쓰도록 수정했다. 진단한 6개 입력·조건 쌍에서 원래 설정은 마진 6개 모두 일치했고 cuDNN을 끄면 3개 마진이 달랐지만 이 6쌍의 판정은 같았다. 이전 Llama 구간 제거 파일은 별도로 보관하고 본문에는 새 프로세스에서 재계산한 결과만 사용했다. 본 실험의 기존 A2/A3 비교와 identity 패칭은 동일한 백엔드에서 원래 마진의 일치를 검사했다. clean 예측과 프로브 입력은 검증된 1차 캐시를 사용했고, 편집 복원 뒤 대표 clean 입력의 마진도 확인했다.</p><p><a href="extensions/backend_audit.json">백엔드 진단</a> · <a href="../code/audit_attention_backend.py">진단 코드</a></p>'
    content += '<h2>해석의 범위</h2><p>추가 대조군은 1차 결과를 본 뒤 설계한 탐색 분석이다. 단일 데이터 분할·고정 모델 revision이며 다중 비교 보정은 적용하지 않았다. 기존 T1·T4 최종 평가는 50+50개이고 확대 T4는 별도의 670개 test다. 회로·계수와 임계값을 확대셋에서 다시 고르지 않았다. 프로브만 clean 탐색셋에 맞췄으며 모델 가중치의 추가 학습과 생성 샘플링은 수행하지 않았다.</p><p>동적 라벨의 두 순서는 각각 한 번의 순전파로 판정하며 앙상블하지 않는다. Jeff full층의 양방향성과 나머지 층의 인과성이 층 분포에 반영돼도, 모델 크기·백본·깊이·결정 헤드가 함께 다르므로 아키텍처 축의 독립적인 인과 효과를 분리한 실험은 아니다. Llama T4는 기본 안전 정책과 피싱 라벨의 차이가 포함되므로 RQ4 주근거는 명시적 피싱 기준을 받은 두 모델에 둔다.</p><p>패칭의 복원은 경로를 통한 판정 제어 가능성을 보여 주고, 프로브는 라벨 신호를 읽을 수 있음을 보여 준다. 두 결과를 합쳐도 원래 모델의 모든 탐지·전달 과정을 유일하게 식별하지는 않는다. 현재 근거가 지지하는 주장과 추가 검증이 필요한 주장을 구분했다.</p><p><a href="raw/extension_protocol.json">추가 조건·동결 규칙·데이터 해시</a> · <a href="raw/extension_validation.json">추가 실험 완전성 검증</a></p>'
    page(
        "result.html",
        "안전 회로 재검증 · 임계값·패칭 대조·교차 과업",
        "추가 대조 실험과 확대 표본을 반영한 한국어 종합 분석 보고서다. 그래프는 HTML 안에 포함했다.",
        content,
    )
    index = REPORT / "index.html"
    text = index.read_text()
    marker = "<h2>최종 평가에서 관찰한 편집 효과</h2>"
    if 'id="extension-notice"' not in text:
        text = text.replace(
            marker,
            '<p class="note" id="extension-notice">이 표는 1차 기본 실험이다. 임계값·랜덤 패칭·교차 과업 대조군과 확대 평가를 반영한 <a href="result.html">최신 재분석 보고서</a>를 함께 확인하세요.</p>'
            + marker,
        )
        index.write_text(text)
    print("Updated result.html with all extension analyses")


if __name__ == "__main__":
    main()
