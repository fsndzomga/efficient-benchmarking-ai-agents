# Efficient Benchmarking of AI Agents

Code and data for the paper *"Efficient Benchmarking of AI Agents"*.

## Abstract

Evaluating AI agents on comprehensive benchmarks is expensive because each evaluation requires interactive rollouts with tool use and multi-step reasoning. We study whether small task subsets can preserve agent rankings at substantially lower cost. Across eight benchmarks, 33 agent scaffolds, and 70+ model configurations, we find that absolute score prediction degrades under scaffold-induced distribution shift, while rank-order prediction remains stable. Exploiting this asymmetry, we propose the **Mid-Range Difficulty Filter (MR)**: evaluate new agents only on tasks with intermediate historical pass rates (30–70%). This reduces evaluation tasks by 44–70% while maintaining high rank fidelity (Spearman ρ > 0.90) under scaffold and temporal shifts.

## Repository Structure

```
├── data/
│   ├── all_benchmarks_task_heatmap_data.csv   # HAL per-task performance matrix
│   ├── all_leaderboards_costs_HAL.csv         # Per-run cost data from HAL
│   └── terminal_bench_2_0_tasks.csv           # TerminalBench 2.0 task results
├── scripts/
│   ├── core.py                    # Task selection methods (MR, Greedy, Random, etc.)
│   ├── data.py                    # Data loading utilities
│   ├── eval_loao_v2.py            # Leave-One-Agent-Out evaluation
│   ├── eval_loso_v2.py            # Leave-One-Scaffold-Out evaluation
│   ├── eval_temporal_v2.py        # Temporal expanding window evaluation
│   ├── eval_random_split_v2.py    # Random train/test split evaluation
│   └── eval_intra_scaffold_loao.py # Within-scaffold LOAO evaluation
└── results/
    ├── loao_v2/                   # LOAO results per benchmark
    ├── loso_v2/                   # LOSO results per benchmark
    ├── temporal_v2/               # Temporal results per benchmark
    ├── random_split_v2/           # Random split results per benchmark
    ├── intra_scaffold_loao/       # Within-scaffold results per benchmark
    └── *.csv                      # Aggregated tables and analysis outputs
```

## Citation

If you use this code or data, please cite:

```bibtex
@misc{ndzomga2026efficientbenchmarkingaiagents,
      title={Efficient Benchmarking of AI Agents}, 
      author={Franck Ndzomga},
      year={2026},
      eprint={2603.23749},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2603.23749}, 
}
```

## License

MIT
