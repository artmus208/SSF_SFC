# SSF Experiment Harness

This folder contains a fully reproducible simulation harness used by `Selective Standby Failover for Resilience-Aware Service Function Chaining`.

## Files

- `config.json`: fixed experiment matrix and reporting defaults.
- `run_ssf_experiments.py`: deterministic runner for all policies, sweeps, and seeds.
- `out/ssf_results.csv`: required public schema.
- `out/ssf_results_extended.csv`: extended debug/export metrics.
- `out/policy_summary.csv`: aggregated metrics per `(policy, scenario, lambda_scale, K, p_crit)`.
- `out/selected_policy_summary.csv`: policy slices used in the paper tables/figures.
- `out/paired_comparisons.csv`: paired B3-vs-baseline deltas with 95% CI.

## Run

```bash
.venv/bin/python experiments/ssf/run_ssf_experiments.py
```

## Required public CSV schema

`policy,scenario,seed,lambda_scale,K,p_crit,acceptance,downtime,sla_overall,sla_critical,sla_noncritical,overhead`

## Figure outputs

The runner regenerates:

- `fig/ssf_downtime_vs_failure.pdf`
- `fig/ssf_overhead_tradeoff.pdf`
- `fig/ssf_sla_by_class.pdf`
