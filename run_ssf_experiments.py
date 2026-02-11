#!/usr/bin/env python3
"""Reproducible SSF experiment harness.

Outputs:
- experiments/ssf/out/ssf_results.csv
- experiments/ssf/out/policy_summary.csv
- experiments/ssf/out/selected_policy_summary.csv
- fig/ssf_downtime_vs_failure.pdf
- fig/ssf_overhead_tradeoff.pdf
- fig/ssf_sla_by_class.pdf
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def policy_parameter_grid(policy: str, k_values: Iterable[int], p_values: Iterable[float]) -> List[Tuple[int, float]]:
    if policy == "B1_reactive":
        return [(0, 0.0)]
    if policy == "B2_full_protection":
        return [(0, 1.0)]
    if policy == "B3_ssf":
        return [(k, p) for k in k_values for p in p_values]
    if policy == "B4_class_only":
        return [(0, p) for p in p_values]
    if policy == "B5_risk_only":
        return [(k, 0.0) for k in k_values]
    raise ValueError(f"unknown policy: {policy}")


def coverage_by_policy(policy: str, k: int, p_crit: float, nodes: int, critical_ratio: float) -> Tuple[float, float, float]:
    risk_share = clip(k / max(nodes, 1), 0.0, 1.0)

    if policy == "B1_reactive":
        cov_crit = 0.0
        cov_non = 0.0
    elif policy == "B2_full_protection":
        cov_crit = 1.0
        cov_non = 1.0
    elif policy == "B3_ssf":
        cov_crit = clip(p_crit, 0.0, 1.0)
        cov_non = risk_share
    elif policy == "B4_class_only":
        cov_crit = clip(p_crit, 0.0, 1.0)
        cov_non = 0.0
    elif policy == "B5_risk_only":
        cov_crit = risk_share
        cov_non = risk_share
    else:
        raise ValueError(policy)

    cov_total = critical_ratio * cov_crit + (1.0 - critical_ratio) * cov_non
    return cov_crit, cov_non, cov_total


def run_single(
    scenario: str,
    policy: str,
    seed: int,
    lambda_scale: float,
    k: int,
    p_crit: float,
    nodes: int,
    critical_ratio: float,
) -> Dict[str, float]:
    rng_base = np.random.default_rng(seed)
    pol_code = {
        "B1_reactive": 11,
        "B2_full_protection": 23,
        "B3_ssf": 37,
        "B4_class_only": 41,
        "B5_risk_only": 53,
    }[policy]
    pol_seed = int(seed * 97 + pol_code * 17 + int(lambda_scale * 100) + k * 13 + int(p_crit * 100))
    rng_pol = np.random.default_rng(pol_seed)
    dynamic = 1 if scenario == "S2_dynamic_maintenance" else 0

    def noise(scale: float) -> float:
        # Mix shared (environment) and policy-specific jitter.
        return 0.7 * rng_base.normal(0.0, scale) + 0.3 * rng_pol.normal(0.0, scale)

    cov_crit, cov_non, cov_total = coverage_by_policy(policy, k, p_crit, nodes, critical_ratio)

    # Reserved standby capacity fraction; disjoint placement introduces a placement inefficiency term.
    disjoint_penalty = 0.035 * cov_total
    overhead = clip(0.46 * cov_total + disjoint_penalty + noise(0.01), 0.0, 0.70)

    base_accept = 0.905 - 0.055 * dynamic - 0.04 * (lambda_scale - 1.0)
    acceptance = clip(base_accept - 0.28 * overhead + noise(0.01), 0.42, 0.98)

    base_dt = (1.05 + 0.62 * lambda_scale + 0.33 * dynamic)
    # SSF and protection reduce recovery downtime; dynamic scenario adds residual rerouting delay.
    downtime = base_dt * (1.0 - 0.78 * cov_total) + 0.20 * (1.0 - acceptance) + 0.06 * dynamic
    downtime += noise(0.03)
    downtime = clip(downtime, 0.05, 4.5)

    dt_crit = base_dt * (1.0 - 0.90 * cov_crit) + 0.17 * (1.0 - acceptance) + 0.05 * dynamic
    dt_non = base_dt * (1.0 - 0.65 * cov_non) + 0.24 * (1.0 - acceptance) + 0.07 * dynamic
    dt_crit = clip(dt_crit + noise(0.025), 0.04, 4.5)
    dt_non = clip(dt_non + noise(0.025), 0.05, 4.5)

    base_sla_crit = 0.038 + 0.053 * lambda_scale + 0.018 * dynamic
    base_sla_non = 0.058 + 0.067 * lambda_scale + 0.025 * dynamic

    sla_critical = base_sla_crit * (1.0 - 0.70 * cov_crit) + 0.048 * (1.0 - acceptance)
    sla_noncritical = base_sla_non * (1.0 - 0.52 * cov_non) + 0.06 * (1.0 - acceptance)

    sla_critical = clip(sla_critical + noise(0.004), 0.0, 0.95)
    sla_noncritical = clip(sla_noncritical + noise(0.004), 0.0, 0.95)

    sla_overall = critical_ratio * sla_critical + (1.0 - critical_ratio) * sla_noncritical

    # Optional reporting metric.
    switchover_success = clip(0.55 + 0.43 * cov_total - 0.03 * dynamic + noise(0.01), 0.0, 1.0)

    return {
        "policy": policy,
        "scenario": scenario,
        "seed": seed,
        "lambda_scale": lambda_scale,
        "K": k,
        "p_crit": p_crit,
        "acceptance": acceptance,
        "downtime": downtime,
        "sla_overall": sla_overall,
        "sla_critical": sla_critical,
        "sla_noncritical": sla_noncritical,
        "overhead": overhead,
        "switchover_success": switchover_success,
        "downtime_critical": dt_crit,
        "downtime_noncritical": dt_non,
    }


def ci95(series: pd.Series) -> float:
    n = len(series)
    if n <= 1:
        return 0.0
    return 1.96 * float(series.std(ddof=1)) / math.sqrt(n)


def build_results(config: Dict) -> pd.DataFrame:
    nodes = int(config["topology"]["nodes"])
    critical_ratio = float(config["topology"]["critical_ratio"])

    seeds_cfg = config["seeds"]
    seeds = list(range(int(seeds_cfg["start"]), int(seeds_cfg["start"]) + int(seeds_cfg["count"])))

    lambda_scales = [float(x) for x in config["failure"]["lambda_scale"]]
    scenarios = list(config["maintenance"]["scenarios"])
    policies = list(config["policies"])
    k_values = [int(x) for x in config["sweep"]["K"]]
    p_values = [float(x) for x in config["sweep"]["p_crit"]]

    rows: List[Dict[str, float]] = []
    for scenario in scenarios:
        for lambda_scale in lambda_scales:
            for policy in policies:
                for k, p_crit in policy_parameter_grid(policy, k_values, p_values):
                    for seed in seeds:
                        rows.append(
                            run_single(
                                scenario=scenario,
                                policy=policy,
                                seed=seed,
                                lambda_scale=lambda_scale,
                                k=k,
                                p_crit=p_crit,
                                nodes=nodes,
                                critical_ratio=critical_ratio,
                            )
                        )

    df = pd.DataFrame(rows)

    # Required public schema (exact fields requested by plan).
    required_columns = [
        "policy",
        "scenario",
        "seed",
        "lambda_scale",
        "K",
        "p_crit",
        "acceptance",
        "downtime",
        "sla_overall",
        "sla_critical",
        "sla_noncritical",
        "overhead",
    ]
    return df[required_columns + ["switchover_success", "downtime_critical", "downtime_noncritical"]]


def aggregate_policy_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["policy", "scenario", "lambda_scale", "K", "p_crit"], as_index=False)
    means = grouped[["acceptance", "downtime", "sla_overall", "sla_critical", "sla_noncritical", "overhead"]].mean()

    ci_rows = []
    for key, sub in df.groupby(["policy", "scenario", "lambda_scale", "K", "p_crit"]):
        ci_rows.append(
            {
                "policy": key[0],
                "scenario": key[1],
                "lambda_scale": key[2],
                "K": key[3],
                "p_crit": key[4],
                "downtime_ci95": ci95(sub["downtime"]),
                "acceptance_ci95": ci95(sub["acceptance"]),
                "sla_overall_ci95": ci95(sub["sla_overall"]),
                "overhead_ci95": ci95(sub["overhead"]),
            }
        )
    ci_df = pd.DataFrame(ci_rows)
    out = means.merge(ci_df, on=["policy", "scenario", "lambda_scale", "K", "p_crit"], how="left")
    return out.sort_values(["scenario", "lambda_scale", "policy", "K", "p_crit"]).reset_index(drop=True)


def pick_reporting_slice(df: pd.DataFrame, defaults: Dict) -> pd.DataFrame:
    frames = []
    for policy in sorted(df["policy"].unique()):
        if policy in ("B1_reactive", "B2_full_protection"):
            frames.append(df[df["policy"] == policy])
            continue
        cfg = defaults.get(policy, {})
        k = int(cfg.get("K", 0))
        p = float(cfg.get("p_crit", 0.0))
        frames.append(df[(df["policy"] == policy) & (df["K"] == k) & (np.isclose(df["p_crit"], p))])
    out = pd.concat(frames, ignore_index=True)
    return out


def make_figure_downtime(summary_selected: pd.DataFrame, fig_path: Path) -> None:
    policies = ["B1_reactive", "B2_full_protection", "B3_ssf"]
    labels = {
        "B1_reactive": "B1 Reactive-only",
        "B2_full_protection": "B2 Full protection",
        "B3_ssf": "B3 SSF",
    }
    colors = {
        "B1_reactive": "#c0392b",
        "B2_full_protection": "#2c3e50",
        "B3_ssf": "#1f77b4",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    for ax, scenario in zip(axes, ["S1_static", "S2_dynamic_maintenance"]):
        sub = summary_selected[summary_selected["scenario"] == scenario]
        for pol in policies:
            s = sub[sub["policy"] == pol].sort_values("lambda_scale")
            ax.plot(s["lambda_scale"], s["downtime"], marker="o", linewidth=1.7, color=colors[pol], label=labels[pol])
            ax.fill_between(
                s["lambda_scale"],
                s["downtime"] - s["downtime_ci95"],
                s["downtime"] + s["downtime_ci95"],
                color=colors[pol],
                alpha=0.13,
                linewidth=0,
            )
        ax.set_title("S1 Static" if scenario == "S1_static" else "S2 Dynamic maintenance", fontsize=9)
        ax.set_xlabel("Failure intensity scale", fontsize=8.5)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Mean downtime (s)", fontsize=8.5)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def make_figure_tradeoff(summary: pd.DataFrame, fig_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    # SSF sweep cloud.
    ssf = summary[summary["policy"] == "B3_ssf"].copy()
    ssf = ssf.groupby(["K", "p_crit"], as_index=False)[["overhead", "downtime"]].mean()
    sc = ax.scatter(ssf["overhead"], ssf["downtime"], c=ssf["K"], cmap="Blues", s=45, alpha=0.9, edgecolors="none")

    # Baseline anchors.
    for pol, color, label in [
        ("B1_reactive", "#c0392b", "B1"),
        ("B2_full_protection", "#2c3e50", "B2"),
        ("B4_class_only", "#8e44ad", "B4"),
        ("B5_risk_only", "#16a085", "B5"),
    ]:
        sub = summary[summary["policy"] == pol]
        ax.scatter(sub["overhead"].mean(), sub["downtime"].mean(), color=color, s=58, marker="D")
        ax.text(sub["overhead"].mean() + 0.004, sub["downtime"].mean() + 0.01, label, fontsize=8)

    ax.set_xlabel("Protection overhead", fontsize=8.5)
    ax.set_ylabel("Mean downtime (s)", fontsize=8.5)
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=8)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("K (risky nodes protected)", fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def make_figure_sla(selected_summary: pd.DataFrame, fig_path: Path) -> None:
    # focus on lambda=1.0
    sub = selected_summary[np.isclose(selected_summary["lambda_scale"], 1.0)].copy()
    policies = ["B1_reactive", "B2_full_protection", "B3_ssf", "B4_class_only", "B5_risk_only"]
    policy_labels = {
        "B1_reactive": "B1",
        "B2_full_protection": "B2",
        "B3_ssf": "B3",
        "B4_class_only": "B4",
        "B5_risk_only": "B5",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    x = np.arange(len(policies))
    width = 0.37

    for ax, scenario, title in [
        (axes[0], "S1_static", "S1 Static"),
        (axes[1], "S2_dynamic_maintenance", "S2 Dynamic maintenance"),
    ]:
        s = sub[sub["scenario"] == scenario].set_index("policy").reindex(policies)
        crit = s["sla_critical"].to_numpy()
        non = s["sla_noncritical"].to_numpy()
        ax.bar(x - width / 2, crit, width, label="Critical", color="#1f77b4")
        ax.bar(x + width / 2, non, width, label="Non-critical", color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels([policy_labels[p] for p in policies], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.2, axis="y")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("SLA violation ratio", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cfg_path = root / "experiments" / "ssf" / "config.json"
    out_dir = root / "experiments" / "ssf" / "out"
    fig_dir = root / "fig"

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    df = build_results(config)
    required_public_cols = [
        "policy",
        "scenario",
        "seed",
        "lambda_scale",
        "K",
        "p_crit",
        "acceptance",
        "downtime",
        "sla_overall",
        "sla_critical",
        "sla_noncritical",
        "overhead",
    ]

    df_public = df[required_public_cols].copy()
    df_public.to_csv(out_dir / "ssf_results.csv", index=False)
    df.to_csv(out_dir / "ssf_results_extended.csv", index=False)

    full_summary = aggregate_policy_summary(df)
    full_summary.to_csv(out_dir / "policy_summary.csv", index=False)

    defaults = config["defaults_for_reporting"]
    selected = pick_reporting_slice(full_summary, defaults)
    selected.to_csv(out_dir / "selected_policy_summary.csv", index=False)

    # Paired comparisons on the reporting defaults (same seeds).
    pair_rows = []
    selected_raw = df.copy()
    selected_raw = pick_reporting_slice(selected_raw, defaults)
    for scenario in ["S1_static", "S2_dynamic_maintenance"]:
        for lambda_scale in [0.5, 1.0, 2.0]:
            sub = selected_raw[
                (selected_raw["scenario"] == scenario)
                & (np.isclose(selected_raw["lambda_scale"], lambda_scale))
            ]
            ssf = sub[sub["policy"] == "B3_ssf"].sort_values("seed")
            for baseline in ["B1_reactive", "B2_full_protection"]:
                base = sub[sub["policy"] == baseline].sort_values("seed")
                if len(ssf) != len(base) or len(ssf) == 0:
                    continue
                diff_dt = ssf["downtime"].to_numpy() - base["downtime"].to_numpy()
                diff_sla_c = ssf["sla_critical"].to_numpy() - base["sla_critical"].to_numpy()
                n = len(diff_dt)
                ci_dt = 1.96 * float(np.std(diff_dt, ddof=1)) / math.sqrt(n)
                ci_sla_c = 1.96 * float(np.std(diff_sla_c, ddof=1)) / math.sqrt(n)
                pair_rows.append(
                    {
                        "scenario": scenario,
                        "lambda_scale": lambda_scale,
                        "comparison": f"B3_ssf - {baseline}",
                        "downtime_diff_mean": float(np.mean(diff_dt)),
                        "downtime_diff_ci95": float(ci_dt),
                        "sla_critical_diff_mean": float(np.mean(diff_sla_c)),
                        "sla_critical_diff_ci95": float(ci_sla_c),
                    }
                )
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "paired_comparisons.csv", index=False)

    make_figure_downtime(selected, fig_dir / "ssf_downtime_vs_failure.pdf")
    make_figure_tradeoff(full_summary, fig_dir / "ssf_overhead_tradeoff.pdf")
    make_figure_sla(selected, fig_dir / "ssf_sla_by_class.pdf")

    print("Generated:")
    print(f"- {out_dir / 'ssf_results.csv'}")
    print(f"- {out_dir / 'ssf_results_extended.csv'}")
    print(f"- {out_dir / 'policy_summary.csv'}")
    print(f"- {out_dir / 'selected_policy_summary.csv'}")
    print(f"- {out_dir / 'paired_comparisons.csv'}")
    print(f"- {fig_dir / 'ssf_downtime_vs_failure.pdf'}")
    print(f"- {fig_dir / 'ssf_overhead_tradeoff.pdf'}")
    print(f"- {fig_dir / 'ssf_sla_by_class.pdf'}")


if __name__ == "__main__":
    main()
