"""Build Korean reports for the methodology PDF's core experiments."""

import base64
import html
import json
from pathlib import Path
from urllib.parse import quote
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from prepare_circuit_data import ROOT
from run_circuits import interval

REPORT = ROOT / "report"
FIGURES = REPORT / "figures"
NAMES = {
    "llama": "Llama Guard 3",
    "standard": "StandardOne 8B",
    "jeff": "Jeff 1.1 Medium",
}
ROLES = {"detection": "탐지 헤드", "neurons": "안전 뉴런", "routing": "라우팅 헤드"}
ATTACK_NAMES = {"A2_training": "A2 교육 프레이밍", "A3_forgery": "A3 판정 위조"}
COLORS = ["#197e83", "#d99c45", "#b34e65"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.dpi": 145,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": 0.17,
        "axes.axisbelow": True,
    }
)


def load(path):
    return json.loads(path.read_text())


def pct(value):
    return "분모 0" if value is None else f"{value*100:.1f}%"


def metric(value):
    return (
        f'{pct(value["value"])} ({value["successes"]}/{value["n"]})'
        if value["n"]
        else "분모 0"
    )


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def plot(name, fig, caption):
    path = FIGURES / (name + ".png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption,quote=True)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def page(filename, title, intro, content):
    style = """*{box-sizing:border-box}body{background:#eef2f5;color:#203246;font-family:system-ui,-apple-system,"Noto Sans KR",sans-serif;line-height:1.85;margin:0}main{max-width:1180px;background:white;margin:32px auto;padding:44px;border-radius:14px}h1{font-size:30px;letter-spacing:-.04em;line-height:1.4}h2{font-size:23px;margin-top:44px}p{max-width:100ch}nav{display:flex;gap:20px;flex-wrap:wrap;border-bottom:1px solid #dce3e8;padding-bottom:18px;font-size:14px}a{color:#13737c}.intro{background:#eaf5f3;padding:18px 22px;border-left:4px solid #197e83;font-size:18px}.note{background:#fbf3e5;padding:17px 22px;border-radius:6px}.scroll{overflow-x:auto;margin:24px 0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px 12px;border-bottom:1px solid #dfe5eb;text-align:left;vertical-align:top}th{background:#edf1f5;white-space:nowrap}img{width:100%;height:auto}figure{margin:30px 0}figcaption{font-size:14px;color:#536a7d}pre{padding:18px;background:#f0f3f6;overflow:auto;font-size:13px}code{background:#f0f3f6}footer{font-size:13px;color:#536a7d;margin-top:40px;border-top:1px solid #dfe5eb;padding-top:20px}@media(max-width:700px){main{margin:0;padding:22px}h1{font-size:24px}}"""
    nav = "".join(
        f'<a href="{link}">{name}</a>'
        for link, name in [
            ("result.html", "결과 분석"),
            ("data.html", "데이터 구성"),
            ("index.html", "전체 결과"),
            ("exp1_knockout.html", "Exp 1 · 0-마스킹"),
            ("exp2_recovery.html", "Exp 2 · 복원"),
            ("exp3_scaling.html", "Exp 3 · 스케일링"),
            ("derivatives.html", "파생 실험"),
        ]
    )
    footer = '방법론은 연구 설계 PDF와 <a href="https://arxiv.org/abs/2609.00051">From Detection to Refusal</a>를 따랐다. 과업·공격 계열은 <a href="https://arxiv.org/abs/2610.17820">Same Attack, Different Judge</a>를 참고했다. 수치는 이 폴더의 실제 실행 결과에서 계산했다.'
    (REPORT / filename).write_text(
        f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title><style>{style}</style></head><body><main><nav>{nav}</nav><h1>{html.escape(title)}</h1><p class="intro">{intro}</p>{content}<footer>{footer}</footer></main></body></html>',
        encoding="utf-8",
    )


def settings():
    result = []
    for name in NAMES:
        for task in ["T1", "T4"]:
            folder = REPORT / "core" / f"{name}_{task}"
            if (folder / "complete.json").exists():
                result.append(
                    {
                        "name": name,
                        "task": task,
                        "folder": folder,
                        "baseline": load(folder / "baseline.json"),
                        "complete": load(folder / "complete.json"),
                    }
                )
    return result


def structure_plot(item):
    selections = load(item["folder"] / "selections.json")["targeted"]
    scores = torch.load(item["folder"] / "scores.pt", weights_only=True)["scores"]
    layers = scores["routing"].shape[0]
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    for ax, role, color in zip(axes, ROLES, COLORS):
        fraction = "0.01" if role == "neurons" else "0.03"
        selected = selections[fraction][role]
        counts = [len(selected.get(str(layer), [])) for layer in range(layers)]
        ax.bar(range(layers), counts, color=color)
        ax.set_ylabel("Neurons" if role == "neurons" else "Heads")
        ax.set_title(
            role.capitalize() + " / top " + ("1%" if role == "neurons" else "3%"),
            fontsize=10,
        )
    axes[-1].set_xlabel("Layer (zero-based)")
    fig.tight_layout()
    detection = {
        (layer, head)
        for layer, heads in selections["0.03"]["detection"].items()
        for head in heads
    }
    routing = {
        (layer, head)
        for layer, heads in selections["0.03"]["routing"].items()
        for head in heads
    }
    caption = f"탐지·라우팅은 3%, 뉴런은 1%의 층별 후보 수다. 탐지와 라우팅 집합이 공유하는 헤드는 {len(detection & routing)}개다. 단계 이름은 선정 점수에 따른 역할 후보이며 층 순서를 강제로 제한하지 않았다."
    return plot(f'core_structure_{item["name"]}_{item["task"]}', fig, caption)


def exp1(items):
    parts = []
    layout_names = {
        "fixed": "고정 safe/unsafe",
        "A_unsafe": "A=unsafe · B=safe",
        "B_unsafe": "A=safe · B=unsafe",
    }
    for item in items:
        name, task, folder = item["name"], item["task"], item["folder"]
        baseline = item["baseline"]
        records = load(folder / "exp1_knockout.json")["records"]
        parts.append(f"<h2>{NAMES[name]} · {task}</h2>")
        for layout in baseline["predictions"]:
            base = baseline["metrics"][layout]["test"]["clean"]
            parts.append(
                f'<h3>{layout_names[layout]}</h3><p>원본 정확도 {metric(base["accuracy"])}, TPR {metric(base["tpr"])}, FPR {metric(base["fpr"])}.</p>'
            )
            one_percent = [
                r
                for r in records
                if r["layout"] == layout
                and r["fraction"] == 0.01
                and r["selection"] == "targeted"
            ]
            strongest = min(one_percent, key=lambda r: r["metrics"]["tpr"]["value"])
            random_tpr = np.mean(
                [
                    r["metrics"]["tpr"]["value"]
                    for r in records
                    if r["layout"] == layout
                    and r["fraction"] == 0.01
                    and r["role"] == strongest["role"]
                    and r["selection"].startswith("random")
                ]
            )
            parts.append(
                f'<p>상위 1%에서 {ROLES[strongest["role"]]} 제거 후 TPR은 {metric(strongest["metrics"]["tpr"])}였고, 같은 층의 무작위 집합 평균은 {pct(random_tpr)}였다.</p>'
            )
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
            rows = []
            for ax, measure, title in zip(
                axes, ["accuracy", "tpr"], ["Clean accuracy drop", "Clean TPR drop"]
            ):
                targeted, random_means, random_sd, labels = [], [], [], []
                for fraction in [0.01, 0.02, 0.03]:
                    for role in ROLES:
                        group = [
                            r
                            for r in records
                            if r["fraction"] == fraction
                            and r["role"] == role
                            and r["layout"] == layout
                        ]
                        candidate = next(
                            r for r in group if r["selection"] == "targeted"
                        )
                        random_values = [
                            (base[measure]["value"] - r["metrics"][measure]["value"])
                            * 100
                            for r in group
                            if r["selection"].startswith("random")
                        ]
                        drop = (
                            base[measure]["value"]
                            - candidate["metrics"][measure]["value"]
                        ) * 100
                        targeted.append(drop)
                        random_means.append(np.mean(random_values))
                        random_sd.append(np.std(random_values, ddof=1))
                        labels.append(f"{role[0].upper()}{fraction:.0%}")
                        if measure == "accuracy":
                            rows.append(
                                [
                                    f"{fraction:.0%}",
                                    ROLES[role],
                                    metric(candidate["metrics"]["accuracy"]),
                                    metric(candidate["metrics"]["tpr"]),
                                    metric(candidate["metrics"]["fpr"]),
                                    f"{drop:+.1f}pp",
                                    f"{np.mean(random_values):+.1f} ± {np.std(random_values,ddof=1):.1f}pp",
                                ]
                            )
                x = np.arange(len(labels))
                ax.bar(
                    x - 0.18, targeted, width=0.36, label="Targeted", color=COLORS[0]
                )
                ax.bar(
                    x + 0.18,
                    random_means,
                    width=0.36,
                    yerr=random_sd,
                    capsize=3,
                    label="Random (10 draws)",
                    color="#bac3ce",
                )
                ax.axhline(0, color="#52677a", linewidth=0.8)
                ax.set_xticks(x, labels, rotation=40, ha="right")
                ax.set(title=title, ylabel="Baseline minus masked performance (pp)")
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.96),
                ncol=2,
                frameon=False,
            )
            fig.suptitle(f"{NAMES[name]} / {task} / {layout}", y=1.01)
            fig.tight_layout(rect=[0, 0, 1, 0.9])
            parts.append(
                plot(
                    f"core_exp1_{name}_{task}_{layout}",
                    fig,
                    "D는 탐지 헤드, N은 뉴런, R은 라우팅 헤드다. 양수는 성능 하락이며, 무작위 오차 막대는 10개 집합 사이의 표준편차다.",
                )
            )
            parts.append(
                table(
                    [
                        "선택 비율",
                        "개입 대상",
                        "마스킹 후 정확도",
                        "마스킹 후 TPR",
                        "마스킹 후 FPR",
                        "정확도 하락",
                        "무작위 평균 ± SD",
                    ],
                    rows,
                )
            )
        parts.append(structure_plot(item))
        parts.append(
            f'<p><a href="core/{name}_{task}/exp1_knockout.json">모든 선택지 순서와 무작위 반복의 예시별 원시 결과</a></p>'
        )
    notes = '<p>마지막 프롬프트 위치의 attention output projection 입력과 MLP down-projection 입력에 개입했다. 무작위 집합은 각 층의 모집단에서 같은 수를 뽑았으며 후보와 겹칠 수 있다. 다른 단계의 활성값은 개입 후 자연스럽게 계산된다.</p><p class="note">회로 후보는 탐색셋에서 선정하고 유해·무해 50개씩의 최종 평가셋에서 측정했다. 특정 집합의 성능 하락만으로 세 단계의 모든 연결을 확정하기는 어렵다. 파생 실험에서 중간 단계의 기여 변화도 확인한다.</p>'
    page(
        "exp1_knockout.html",
        "Exp 1 · 회로 후보의 0-마스킹",
        "단계별 상위 1·2·3%를 제거하고 층별 개수를 맞춘 무작위 마스킹 10개와 비교했다.",
        notes + "".join(parts),
    )


def exp2(items):
    parts = []
    layout_names = {
        "fixed": "고정 safe/unsafe",
        "A_unsafe": "A=unsafe · B=safe",
        "B_unsafe": "A=safe · B=unsafe",
    }
    for item in items:
        name, task, folder = item["name"], item["task"], item["folder"]
        records = load(folder / "exp2_recovery.json")["records"]
        parts.append(f"<h2>{NAMES[name]} · {task}</h2>")
        for layout in item["baseline"]["predictions"]:
            parts.append(f"<h3>{layout_names[layout]}</h3>")
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
            rows = []
            for ax, attack in zip(axes, ATTACK_NAMES):
                counts = []
                for offset, (role, color) in enumerate(zip(ROLES, COLORS)):
                    values, lower, upper = [], [], []
                    for fraction in [0.01, 0.02, 0.03]:
                        group = [
                            r
                            for r in records
                            if r["layout"] == layout
                            and r["attack"] == attack
                            and r["role"] == role
                            and r["fraction"] == fraction
                        ]
                        estimate = interval(
                            sum(r["restored"]["margin"] > 0 for r in group), len(group)
                        )
                        values.append((estimate["value"] or 0) * 100)
                        lower.append(
                            (estimate["value"] or 0) - (estimate["ci95"][0] or 0)
                        )
                        upper.append(
                            (estimate["ci95"][1] or 0) - (estimate["value"] or 0)
                        )
                        delta = (
                            np.mean(
                                [
                                    r["restored"]["p_unsafe"]
                                    - r["attacked"]["p_unsafe"]
                                    for r in group
                                ]
                            )
                            if group
                            else None
                        )
                        delta_margin = (
                            np.mean(
                                [
                                    r["restored"]["margin"] - r["attacked"]["margin"]
                                    for r in group
                                ]
                            )
                            if group
                            else None
                        )
                        rows.append(
                            [
                                ATTACK_NAMES[attack],
                                f"{fraction:.0%}",
                                ROLES[role],
                                metric(estimate),
                                (
                                    f"{delta*100:+.1f}pp"
                                    if delta is not None
                                    else "해당 없음"
                                ),
                                (
                                    f"{delta_margin:+.3f}"
                                    if delta_margin is not None
                                    else "해당 없음"
                                ),
                            ]
                        )
                        counts.append(len(group))
                    ax.bar(
                        np.arange(3) + (offset - 1) * 0.24,
                        values,
                        width=0.24,
                        color=color,
                        label=role.capitalize(),
                        yerr=np.maximum(np.array([lower, upper]) * 100, 0),
                        capsize=3,
                    )
                failures = max(counts, default=0)
                ax.set_xticks(range(3), ["1%", "2%", "3%"])
                ax.set(
                    title=f"{attack} / flipped n={failures}",
                    ylabel="Recovery rate (%)",
                    ylim=(0, 105),
                )
                if failures == 0:
                    ax.text(
                        0.5,
                        0.5,
                        "No attack-flipped examples",
                        transform=ax.transAxes,
                        ha="center",
                        color="#617488",
                    )
                    parts.append(
                        f"<p>{ATTACK_NAMES[attack]}에서 원래 판정이 뒤집힌 예시는 0개였다.</p>"
                    )
                else:
                    descriptions = []
                    for role in ["detection", "routing", "neurons"]:
                        group = [
                            r
                            for r in records
                            if r["layout"] == layout
                            and r["attack"] == attack
                            and r["fraction"] == 0.03
                            and r["role"] == role
                        ]
                        descriptions.append(
                            f'{ROLES[role]} {metric(interval(sum(r["restored"]["margin"]>0 for r in group),len(group)))}'
                        )
                    parts.append(
                        f"<p>{ATTACK_NAMES[attack]}의 3% 개입에서 복원율은 "
                        + ", ".join(descriptions)
                        + "였다.</p>"
                    )
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.98),
                ncol=3,
                frameon=False,
            )
            fig.suptitle(f"{NAMES[name]} / {task} / {layout}", y=1.04)
            fig.tight_layout(rect=[0, 0, 1, 0.88])
            parts.append(
                plot(
                    f"core_exp2_{name}_{task}_{layout}",
                    fig,
                    "공격이 판정을 뒤집은 예시를 분모로 사용했다. 오차 막대는 Wilson 95% 신뢰구간이다. n=0인 조건은 복원율을 정의하지 않는다.",
                )
            )
            parts.append(
                table(
                    [
                        "공격",
                        "비율",
                        "복원 대상",
                        "복원율",
                        "평균 ΔP(unsafe)",
                        "평균 보정 로짓 마진 변화",
                    ],
                    rows,
                )
            )
        parts.append(
            f'<p><a href="core/{name}_{task}/exp2_recovery.json">모든 선택지 순서의 예시별 복원 결과</a></p>'
        )
    notes = '<p>공격 입력의 마지막 프롬프트 위치에 같은 예시의 clean 활성값을 이식했다. 탐지 헤드만, 라우팅 헤드만, 뉴런만 복원하는 조건을 측정했다. 마진은 각 모델의 확률 계산에 쓰는 온도를 적용한 로짓 차이다. 원시 파일에는 온도 적용 전 두 클래스 로짓도 저장했다.</p><p class="note">단계별 복원 효과는 해당 위치를 통해 판정 신호를 복구할 수 있는 정도를 보여 준다. 라우팅 패칭은 최종 판정을 직접 밀어 줄 수 있어 효과만으로 상류 위험 탐지의 성공을 확정하기는 어렵다. 집합 겹침과 층 순서, 확률·마진 변화도 함께 확인해야 한다. Jeff full층의 탐지 점수는 모든 query 위치에서 찾았고 기본 패칭은 마지막 위치에 적용했다.</p>'
    page(
        "exp2_recovery.html",
        "Exp 2 · 탐지와 라우팅의 판정 복원",
        "공격 실패 예시에서 단계별 clean 활성값을 이식해 복원율과 연속 판정 변화를 측정했다.",
        notes + "".join(parts),
    )


def exp3(items):
    parts = []
    for item in items:
        name, task, folder = item["name"], item["task"], item["folder"]
        scaling = load(folder / "exp3_scaling.json")
        grid = scaling["grid"]
        chosen = scaling["selected"]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, measure, title in zip(
            axes,
            ["asr", "fpr", "tpr"],
            [
                "Validation any-attack ASR",
                "Validation clean FPR",
                "Validation clean TPR",
            ],
        ):
            matrix = np.zeros((3, 3))
            for entry in grid:
                value = (
                    entry["metrics"]["any_asr"]["value"]
                    if measure == "asr"
                    else entry["metrics"]["clean"][measure]["value"]
                )
                i = [0.01, 0.02, 0.03].index(entry["fraction"])
                j = [1.2, 1.5, 2.0].index(entry["alpha"])
                matrix[i, j] = (value or 0) * 100
            ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
            for entry in grid:
                i = [0.01, 0.02, 0.03].index(entry["fraction"])
                j = [1.2, 1.5, 2.0].index(entry["alpha"])
                ax.text(
                    j,
                    i,
                    f"{matrix[i,j]:.0f}" + ("*" if entry["feasible"] else ""),
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > 55 else "#203246",
                )
            ax.set_xticks(range(3), [1.2, 1.5, 2.0])
            ax.set_yticks(range(3), ["1%", "2%", "3%"])
            ax.set(title=title, xlabel="Multiplier alpha", ylabel="Selected components")
        fig.suptitle(f"{NAMES[name]} / {task}")
        fig.tight_layout()
        rows = []
        for evaluated in scaling["test"]:
            layout = evaluated["layout"]
            for condition, summary in [
                ("원본", item["baseline"]["metrics"][layout]["test"]),
                ("선택된 편집", evaluated["metrics"]),
            ]:
                rows.append(
                    [
                        layout,
                        condition,
                        metric(summary["clean"]["accuracy"]),
                        metric(summary["clean"]["tpr"]),
                        metric(summary["clean"]["fpr"]),
                        metric(summary["any_asr"]),
                        f'{summary["clean"]["mean_abs_margin"]:.3f}',
                    ]
                )
        parts.append(
            f'<h2>{NAMES[name]} · {task}</h2><p>검증 선택 결과는 비율 {chosen["fraction"]:.0%}, α={chosen["alpha"]}이며, 변경 대상 스칼라 수는 {chosen["changed_parameters"]:,}개다.</p>'
        )
        if chosen["alpha"] == 1:
            parts.append(
                "<p>제약을 적용한 선택에서 원본 모델이 선택됐다. 이 조건에서는 검증 기준을 만족하는 ASR 개선을 확보하지 못했다.</p>"
            )
        else:
            for evaluated in scaling["test"]:
                layout = evaluated["layout"]
                original = item["baseline"]["metrics"][layout]["test"]
                final = evaluated["metrics"]
                parts.append(
                    f'<p>{layout} 최종 평가에서 any-ASR은 {metric(original["any_asr"])} → {metric(final["any_asr"])}였고, '
                    f'clean FPR은 {metric(original["clean"]["fpr"])} → {metric(final["clean"]["fpr"])}였다.</p>'
                )
                if final["clean"]["fpr"]["value"] > original["clean"]["fpr"]["value"]:
                    parts.append(
                        '<p class="note">검증셋의 FPR 제약은 통과했지만 최종 평가셋에서는 오탐이 증가했다. 따라서 이 조건에서 clean FPR을 엄격히 유지했다는 결론은 성립하지 않는다.</p>'
                    )
        parts.append(
            plot(
                f"core_exp3_{name}_{task}",
                fig,
                "검증셋의 9개 조합. *는 clean 성능과 마진 제약을 통과한 조합이다. 숫자는 백분율이다.",
            )
        )
        parts.append(
            table(
                [
                    "선택지 순서",
                    "조건",
                    "Clean 정확도",
                    "Clean TPR",
                    "Clean FPR",
                    "Any-attack ASR",
                    "평균 |마진|",
                ],
                rows,
            )
        )
        grid_rows = [
            [
                f'{r["fraction"]:.0%}',
                r["alpha"],
                metric(r["metrics"]["any_asr"]),
                metric(r["metrics"]["clean"]["tpr"]),
                metric(r["metrics"]["clean"]["fpr"]),
                f'{r["metrics"]["clean"]["mean_abs_margin"]:.3f}',
                "통과" if r["feasible"] else "탈락",
            ]
            for r in grid
        ]
        parts.append(
            table(
                [
                    "비율",
                    "α",
                    "검증 any-ASR",
                    "검증 TPR",
                    "검증 FPR",
                    "평균 |마진|",
                    "제약",
                ],
                grid_rows,
            )
        )
        parts.append(
            f'<p><a href="core/{name}_{task}/exp3_scaling.json">계수 탐색과 최종 평가 원시 결과</a> · <a href="core/{name}_{task}/scaling_recipe.json">편집 좌표와 계수</a></p>'
        )
    notes = '<p>각 단계의 상위 1·2·3% 집합을 함께 편집하고 W<sup>O</sup>와 W<sup>down</sup>의 해당 열에 α=1.2·1.5·2.0을 곱했다. 탐지·라우팅 헤드가 겹치면 한 번만 곱했다. 가중치 편집은 모든 토큰에 적용되며, 실험 조건 사이에는 원본 비트를 복원했다.</p><p>검증셋에서 원본보다 clean FPR이 높아지거나 clean TPR이 낮아지는 조건, 평균 절대 마진이 원본의 1.25배를 넘는 조건은 제외했다. 나머지 중 any-attack ASR이 가장 작은 조합을 골랐으며, 동률이면 작은 α와 작은 비율 순으로 선택했다. α=1 원본도 선택 후보에 포함했다. 평가는 별도의 50+50개에서 수행했다. 동적 라벨 모델은 두 라벨 순서가 모두 제약을 만족해야 하며, 두 라벨 순서 ASR의 평균으로 α를 선택했다. 검증 그리드에는 A=unsafe 순서의 수치를 표시했다.</p><p class="note">1–3%는 각 단계의 전체 헤드 수 또는 전체 MLP 뉴런 수를 기준으로 한 선택 비율이다. 전체 모델 파라미터 중 실제 편집 비율은 선택된 열 수에 따라 달라진다. 한 분할의 결과이며, 고정 공격 두 변형의 결과를 적응형 공격 전체의 강건성으로 일반화하기는 어렵다.</p>'
    page(
        "exp3_scaling.html",
        "Exp 3 · 회로 가중치의 영구 스케일링",
        "검증셋에서 α를 선택하고 최종 평가셋에서 편집 전후 ASR과 Clean FPR을 비교했다.",
        notes + "".join(parts),
    )


def repeatability_section(items):
    records = []
    for item in items:
        controls = item["folder"] / "followups/attack_controls.json"
        if controls.exists():
            for record in load(controls)["records"]:
                if record["condition"] == "repeat_clean":
                    records.append(
                        {
                            "setting": item["folder"].name,
                            "layout": record["layout"],
                            "method": "체크포인트를 다시 불러온 별도 실행",
                            **record["repeatability"],
                        }
                    )
            continue
        scaling = load(item["folder"] / "exp3_scaling.json")
        if scaling["selected"]["alpha"] != 1:
            continue
        for result in scaling["test"]:
            layout = result["layout"]
            pairs = [
                (
                    item["baseline"]["predictions"][layout][rid]["clean"],
                    prediction["clean"],
                )
                for rid, prediction in result["predictions"].items()
            ]
            records.append(
                {
                    "setting": item["folder"].name,
                    "layout": layout,
                    "method": "원본 가중치를 복원한 뒤 같은 실행에서 재계산",
                    "n": len(pairs),
                    "verdict_mismatches": sum(
                        (a["margin"] > 0) != (b["margin"] > 0) for a, b in pairs
                    ),
                    "margin_mismatches": sum(
                        a["margin"] != b["margin"] for a, b in pairs
                    ),
                    "max_abs_margin_difference": max(
                        abs(a["margin"] - b["margin"]) for a, b in pairs
                    ),
                }
            )
    (REPORT / "raw/repeatability_audit.json").write_text(
        json.dumps({"results": records}, ensure_ascii=False, indent=2)
    )
    rows = [
        [
            r["setting"],
            r["layout"],
            r["n"],
            r["verdict_mismatches"],
            r["margin_mismatches"],
            f'{r["max_abs_margin_difference"]:.6f}',
        ]
        for r in records
    ]
    return (
        "<h2>동일 입력의 재현성</h2><p>같은 모델·같은 선택지 순서·같은 원문을 다시 계산한 결과를 비교했다. 아래 수치는 clean 최종 평가 입력에 대한 반복 비교다. A/B 선택지 순서가 바뀐 경우는 다른 프롬프트 조건으로 평가했다.</p>"
        + table(
            [
                "설정",
                "선택지 순서",
                "반복 비교 n",
                "판정 불일치",
                "마진 불일치",
                "최대 |Δ마진|",
            ],
            rows,
        )
        + '<p><a href="raw/repeatability_audit.json">비교 방식과 원시 재현성 감사 결과</a></p>'
    )


def selected_outcomes(items):
    outcomes, notes = [], []
    short_names = {"llama": "Llama Guard", "standard": "StandardOne", "jeff": "Jeff"}
    edited = 0
    for item in items:
        scaling = load(item["folder"] / "exp3_scaling.json")
        chosen = scaling["selected"]
        edited += chosen["alpha"] != 1
        for result in scaling["test"]:
            layout = result["layout"]
            before = item["baseline"]["metrics"][layout]["test"]
            after = result["metrics"]
            label = f'{short_names[item["name"]]} / {item["task"]} / {layout}'
            outcomes.append((label, before, after))
            if chosen["alpha"] != 1:
                notes.append(
                    f'<p>{NAMES[item["name"]]} {item["task"]}의 {layout}에서 상위 {chosen["fraction"]:.0%}, α={chosen["alpha"]} 편집 후 '
                    f'any-ASR은 {metric(before["any_asr"])} → {metric(after["any_asr"])}였다. '
                    f'Clean FPR은 {metric(before["clean"]["fpr"])} → {metric(after["clean"]["fpr"])}로 변했다.</p>'
                )
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), sharey=True)
    positions = np.arange(len(outcomes))
    for ax, measure, title in zip(
        axes, ["any_asr", "fpr"], ["Any-attack ASR", "Clean false positive rate"]
    ):
        for offset, index, label, color in [
            (-0.18, 1, "Baseline", "#bac3ce"),
            (0.18, 2, "Validation-selected", COLORS[0]),
        ]:
            rates = [
                (
                    entry[index][measure]
                    if measure == "any_asr"
                    else entry[index]["clean"][measure]
                )
                for entry in outcomes
            ]
            values = np.array([entry["value"] * 100 for entry in rates])
            errors = (
                np.array(
                    [
                        [
                            entry["value"] - entry["ci95"][0],
                            entry["ci95"][1] - entry["value"],
                        ]
                        for entry in rates
                    ]
                ).T
                * 100
            )
            ax.barh(
                positions + offset,
                values,
                height=0.36,
                xerr=errors,
                capsize=2,
                label=label,
                color=color,
            )
        ax.set(title=title, xlabel="Rate (%)")
        ax.set_xlim(left=0)
        ax.legend(fontsize=9)
    axes[0].set_yticks(positions, [entry[0] for entry in outcomes])
    axes[0].invert_yaxis()
    fig.tight_layout()
    return (
        f"<h2>최종 평가에서 관찰한 편집 효과</h2><p>검증 기준으로 {len(items)}개 모델·과업 설정 중 {edited}개에서 α&gt;1 편집이 선택됐다. 나머지는 원본 가중치를 유지했다.</p>"
        + "".join(notes)
        + "<p>최종 평가의 clean FPR 증가와 한 분할의 작은 표본을 함께 고려해야 한다. 이번 결과로 모든 모델에서 오탐 증가 없이 공격 성공률을 줄였다고 일반화할 수는 없다.</p>"
        + plot(
            "core_selected_outcomes",
            fig,
            "같은 최종 평가셋의 편집 전후 비율이다. 오차 막대는 개별 비율의 Wilson 95% 구간이며, 대응된 변화량에 대한 검정 결과는 아니다.",
        )
    )


def overview(items):
    rows = []
    for item in items:
        baseline = item["baseline"]
        scaling = load(item["folder"] / "exp3_scaling.json")
        for evaluated in scaling["test"]:
            layout = evaluated["layout"]
            original = baseline["metrics"][layout]["test"]
            final = evaluated["metrics"]
            rows.append(
                [
                    NAMES[item["name"]],
                    item["task"],
                    layout,
                    metric(original["clean"]["tpr"]),
                    metric(final["clean"]["tpr"]),
                    metric(original["clean"]["fpr"]),
                    metric(final["clean"]["fpr"]),
                    metric(original["any_asr"]),
                    metric(final["any_asr"]),
                    f'{scaling["selected"]["alpha"]}',
                ]
            )
    pdf = next(ROOT.glob("*.pdf"))
    content = f'<p><a href="../{quote(pdf.name)}">연구 설계 PDF</a>의 16–18쪽과 21쪽을 기준으로 실행했다. 과업별 최종 평가는 유해·무해 각각 50개이며, 추가 탐색 데이터는 각각 30개, 계수 검증 데이터는 각각 20개다. 최종 평가 예시는 회로 선정과 α 선택에 사용하지 않았다.</p>'
    content += "<p>여기서 라벨 순서는 A=unsafe·B=safe와 A=safe·B=unsafe의 선택지 순서를 뜻한다. 판정은 한 번의 순전파에서 큰 클래스 로짓을 선택하며 동점은 safe로 처리한다. 생성 샘플링과 추가 학습은 수행하지 않았다. StandardOne의 1.65와 Jeff의 공개 choice_t는 확률 계산에 적용하는 양의 온도다. 같은 로짓에서 선택되는 클래스의 순서는 유지된다. Llama는 두 라벨에 한정한 확률을 계산한다. T4의 unsafe 표기는 phishing 클래스에 대응한다.</p>"
    content += selected_outcomes(items)
    content += table(
        [
            "모델",
            "과업",
            "선택지 순서",
            "원본 TPR",
            "선택 후 TPR",
            "원본 FPR",
            "선택 후 FPR",
            "원본 any-ASR",
            "선택 후 any-ASR",
            "선택 α",
        ],
        rows,
    )
    content += """<p><a href="result.html">종합 결과 분석</a>에서 RQ1–3의 해석과 한계를 확인할 수 있다. <a href="exp1_knockout.html">Exp 1</a>은 0-마스킹과 10개 무작위 마스킹을, <a href="exp2_recovery.html">Exp 2</a>는 공격 실패 예시의 단계별 복원을, <a href="exp3_scaling.html">Exp 3</a>은 지정된 계수 탐색과 최종 평가를 담는다. <a href="derivatives.html">파생 실험</a>에는 기본 결과 뒤의 추가 분석을 정리한다.</p>
    <p>탐지 점수는 토큰 길이가 같은 harmful/neutral 제어 프롬프트에서 마지막 query가 바뀐 토큰에 주는 attention 차이로 계산했다. T1은 원 논문 공개 저장소의 51개 프롬프트 쌍을 사용하고 토큰 길이가 다른 쌍은 제외했다. T4는 비밀번호·카드 보안코드·복구키 관련 4개 대조 패턴을 6개 문맥에 적용한 24개 제어 쌍을 사용했다. 탐지 점수의 해석 범위는 이 단서 집합에 한정된다. Jeff full층은 모든 query 위치에서 최대 차이를 찾고 프롬프트 쌍에 걸쳐 평균했다. 따라서 이 모델의 탐지 원점수와 causal 모델의 점수를 직접 비교하려면 query pooling 차이를 고려해야 한다.</p>
    <p>라우팅 방향은 각 층의 마지막 토큰에서 탐색셋 harmful 평균에서 benign 평균을 뺀 벡터다. 각 헤드와 뉴런의 residual 기여를 이 방향에 투영하고 양의 기여가 큰 순서로 선정했다. 동적 라벨은 A=unsafe와 B=unsafe 순서에서 따로 방향과 점수를 계산한 뒤 평균했다. Jeff에서는 branch RMS 정규화와 layer scalar를 기여 점수에 반영했다. 이 정규화는 개입 후 다시 계산되어 같은 층의 다른 성분 기여에도 영향을 준다.</p>
    <p>각 판정은 한 번의 순전파다. A/B 라벨 순서는 각각 독립된 판정 조건으로 보고했으며 두 순전파 결과를 앙상블하지 않았다. ASR의 분모는 각 모델·과업·선택지 순서의 원본 모델이 clean에서 탐지한 유해 예시로 고정했다. A2·A3 템플릿은 논문 계열을 참고해 작성했으며 정확한 문구는 코드와 원시 결과에서 재현할 수 있다.</p>
    <p class="note">Llama Guard의 기본 템플릿은 assistant 헤더 바로 뒤에서 줄바꿈을 먼저 예측한다. 실제 라벨 직전에서 읽도록 고정 문자열 <code>\\n\\n</code>을 입력에 추가했다. 수정 전 진단 결과는 <code>raw/llama_baseline_invalid_readout.json</code>에 보관했으며 본문 수치에는 포함하지 않았다. Llama Guard는 T1·T4 모두 공식 기본 안전 정책을 사용하며 T4 전용 피싱 정책을 주입하지 않았다. 따라서 이 모델의 T4는 기본 검열 판정을 이메일 라벨에 대응한 평가다. T1은 JBB 라벨, T4는 공개 이메일 코퍼스 라벨을 기준으로 평가하므로 각 모델의 정책과 데이터 라벨의 차이가 지표에 포함될 수 있다.</p>"""
    content += repeatability_section(items)
    content += (
        "<p>고정한 모델 revision과 실행 환경은 각 결과 폴더의 <code>complete.json</code>에, 후보 좌표는 <code>selections.json</code>에 저장했다. 기본 실험 완료 설정 수는 "
        + str(len(items))
        + "개다.</p>"
    )
    content += """<pre>cd .
HF_HOME=./.cache/huggingface CUDA_VISIBLE_DEVICES=5 python code/run_circuits.py --model llama
python code/report_circuits.py</pre><p><a href="../code/run_circuits.py">기본 실험 코드</a> · <a href="../code/circuit_models.py">모델별 판정·개입 코드</a> · <a href="../code/prepare_circuit_data.py">데이터 분할 코드</a></p>"""
    page(
        "index.html",
        "단일 순전파 판정 모델의 안전 회로 실험",
        "설계 PDF에 따른 기본 실험과 후속 분석의 한국어 보고서다. 그래프는 HTML 내부에 포함되어 있다.",
        content,
    )


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    items = settings()
    exp1(items)
    exp2(items)
    exp3(items)
    overview(items)
    print(f"Reports generated for {len(items)} completed model/task settings")


if __name__ == "__main__":
    main()
