#!/usr/bin/env python3
"""
LOAO v2: Fully Nested Matched-Budget Leave-One-Agent-Out Evaluation.

Key difference from v1:
- For each held-out agent (fold), compute the MR band on training agents first
- Get the fold-specific budget k_i = len(mr_selected)
- Evaluate ALL other methods (greedy, random, easiest, hardest, stratified) at THAT fold's k_i
- This is the cleanest fully nested matched-budget design

This ensures:
1. Task selection is always nested (never sees test agent)
2. Budget matching is exact per-fold (not approximate global match)
3. Results are directly comparable across methods

Usage:
    python eval_loao_v2.py --benchmark terminalbench --output results/loao_v2_terminalbench.csv
    python eval_loao_v2.py --benchmark corebench_hard --n-seeds 100 --output results/loao_v2_corebench.csv
    python eval_loao_v2.py --all --output-dir results/loao_v2/
"""

import argparse
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from core import (
    get_midrange_tasks, select_greedy_r2, select_greedy_backward, select_random,
    select_hardest, select_easiest, select_stratified,
    compute_metrics, predict_with_tasks,
)
from data import load_benchmark, list_benchmarks

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


def loao_fold_matched(mat, y, n_seeds=100, include_ablations=True):
    """
    Fully nested, fold-matched LOAO evaluation.
    
    For each held-out agent:
      1. Compute MR band on training agents → get k_i
      2. Evaluate MR with that band
      3. Evaluate all other methods at SAME k_i
    
    This is the cleanest matched-budget nested design.
    
    Assumes the benchmark has been pre-filtered to have a sufficiently large
    global MR band (k_MR >= 10). Under LOAO, removing one agent shifts pass
    rates by only ~1/(n-1), so fold-level k_i remains well-populated.
    
    Args:
        mat: Performance matrix (n_agents × n_tasks)
        y: Target scores (n_agents,)
        n_seeds: Number of random seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
    
    Returns:
        List of result dicts with per-method metrics and k statistics
    """
    n_agents = mat.shape[0]
    
    # Initialize prediction arrays for each method
    preds = {
        'MR': np.full(n_agents, np.nan),
        'Greedy-k': np.full(n_agents, np.nan),
        'Backward-k': np.full(n_agents, np.nan),
    }
    
    if include_ablations:
        preds['Easiest-k'] = np.full(n_agents, np.nan)
        preds['Hardest-k'] = np.full(n_agents, np.nan)
        preds['Stratified-k'] = np.full(n_agents, np.nan)
    
    # Random predictions: one array per seed
    rand_preds = {
        seed: np.full(n_agents, np.nan)
        for seed in range(n_seeds)
    }
    
    # Track fold-specific k values
    k_per_fold = []
    
    logger.info(f"Running fold-matched LOAO on {n_agents} agents...")
    
    for i in range(n_agents):
        # Build training set (exclude agent i)
        train_idx = [j for j in range(n_agents) if j != i]
        mat_train = mat[train_idx]
        y_train = y[train_idx]
        x_test = mat[i:i+1]
        
        # 1) Compute fold-specific MR band
        mr_selected = get_midrange_tasks(mat_train)
        k_i = len(mr_selected)
        k_per_fold.append(k_i)
        
        # Sanity check: benchmark should have been excluded upstream if MR band is too small
        if k_i == 0:
            raise ValueError(f"Empty MR band in fold {i}; benchmark should have been excluded upstream.")
        if k_i < 3:
            logger.warning(f"Very small MR band in fold {i}: k_i={k_i}")
        
        # 2) MR prediction (uses its natural band)
        preds['MR'][i] = predict_with_tasks(mat_train, y_train, x_test, mr_selected)[0]
        
        # 3) Greedy-k (forward) at SAME fold budget k_i
        greedy_selected = select_greedy_r2(mat_train, y_train, k_i)
        preds['Greedy-k'][i] = predict_with_tasks(mat_train, y_train, x_test, greedy_selected)[0]
        
        # 3b) Backward-k (backward elimination) at SAME fold budget k_i
        backward_selected = select_greedy_backward(mat_train, y_train, k_i)
        preds['Backward-k'][i] = predict_with_tasks(mat_train, y_train, x_test, backward_selected)[0]
        
        # 4) Ablation methods at SAME fold budget k_i
        if include_ablations:
            easiest_selected = select_easiest(mat_train, k_i)
            hardest_selected = select_hardest(mat_train, k_i)
            stratified_selected = select_stratified(mat_train, k_i)
            
            preds['Easiest-k'][i] = predict_with_tasks(mat_train, y_train, x_test, easiest_selected)[0]
            preds['Hardest-k'][i] = predict_with_tasks(mat_train, y_train, x_test, hardest_selected)[0]
            preds['Stratified-k'][i] = predict_with_tasks(mat_train, y_train, x_test, stratified_selected)[0]
        
        # 5) Random seeds at SAME fold budget k_i
        for seed in range(n_seeds):
            # Use seed * 1000 + i to get different random draws per fold
            rand_selected = select_random(mat.shape[1], k_i, seed=seed * 1000 + i)
            rand_preds[seed][i] = predict_with_tasks(mat_train, y_train, x_test, rand_selected)[0]
        
        # Progress logging
        if (i + 1) % 20 == 0:
            logger.debug(f"  Completed {i + 1}/{n_agents} folds")
    
    # Compute k statistics
    k_stats = {
        'k_mean': np.mean(k_per_fold),
        'k_std': np.std(k_per_fold),
        'k_min': np.min(k_per_fold),
        'k_max': np.max(k_per_fold),
        'k_median': np.median(k_per_fold),
    }
    
    logger.info(f"  k per fold: {k_stats['k_mean']:.1f} ± {k_stats['k_std']:.1f} "
                f"(range: {k_stats['k_min']}-{k_stats['k_max']})")
    
    # Aggregate metrics for each method
    results = []
    
    for method, pred_arr in preds.items():
        metrics = compute_metrics(y, pred_arr)
        n_valid = np.sum(~np.isnan(pred_arr))
        
        results.append({
            'method': method,
            'rho': metrics['rho'],
            'tau': metrics['tau'],
            'r2': metrics['r2'],
            'n_valid': n_valid,
            **k_stats,
        })
        logger.info(f"  {method}: ρ={metrics['rho']:.3f}, τ={metrics['tau']:.3f}, "
                    f"R²={metrics['r2']:.3f} (n={n_valid})")
    
    # Random-k aggregation
    rand_rhos, rand_taus, rand_r2s = [], [], []
    for seed in range(n_seeds):
        m = compute_metrics(y, rand_preds[seed])
        rand_rhos.append(m['rho'])
        rand_taus.append(m['tau'])
        rand_r2s.append(m['r2'])
    
    valid_rhos = [r for r in rand_rhos if not np.isnan(r)]
    
    if valid_rhos:
        best_idx = np.nanargmax(rand_rhos)
        worst_idx = np.nanargmin(rand_rhos)
        
        # Get MR rho for comparison
        mr_rho = results[0]['rho'] if results else np.nan
        n_ge_mr = sum(1 for r in rand_rhos if not np.isnan(r) and r >= mr_rho) if not np.isnan(mr_rho) else 0
        pct_ge_mr = 100 * n_ge_mr / len(valid_rhos) if valid_rhos else np.nan
        
        # Random-k mean±std
        results.append({
            'method': 'Random-k (mean±std)',
            'rho': np.nanmean(rand_rhos),
            'rho_std': np.nanstd(rand_rhos),
            'tau': np.nanmean(rand_taus),
            'tau_std': np.nanstd(rand_taus),
            'r2': np.nanmean(rand_r2s),
            'r2_std': np.nanstd(rand_r2s),
            'n_seeds': len(valid_rhos),
            **k_stats,
        })
        
        # Random-k best
        results.append({
            'method': 'Random-k (best)',
            'seed': best_idx,
            'rho': rand_rhos[best_idx],
            'tau': rand_taus[best_idx],
            'r2': rand_r2s[best_idx],
            **k_stats,
        })
        
        # Random-k worst
        results.append({
            'method': 'Random-k (worst)',
            'seed': worst_idx,
            'rho': rand_rhos[worst_idx],
            'tau': rand_taus[worst_idx],
            'r2': rand_r2s[worst_idx],
            **k_stats,
        })
        
        # % >= MR
        results.append({
            'method': 'Random-k (% >= MR)',
            'pct_ge_mr': pct_ge_mr,
            'n_seeds_ge_mr': n_ge_mr,
            'n_seeds_total': len(valid_rhos),
            **k_stats,
        })
        
        logger.info(f"  Random-k mean: ρ={np.nanmean(rand_rhos):.3f}±{np.nanstd(rand_rhos):.3f}")
        logger.info(f"  Random-k best: ρ={rand_rhos[best_idx]:.3f} (seed {best_idx})")
        logger.info(f"  Random-k worst: ρ={rand_rhos[worst_idx]:.3f} (seed {worst_idx})")
        logger.info(f"  Random-k %≥MR: {pct_ge_mr:.1f}% ({n_ge_mr}/{len(valid_rhos)})")
    
    return results


def evaluate_loao_v2(data, n_seeds=100, include_ablations=True):
    """
    Run LOAO v2 evaluation (fold-matched budget).
    
    Fully nested: no computation on the full matrix is used to define budgets.
    The MR band and comparison budget k_i are computed inside each LOAO fold.
    
    Args:
        data: Benchmark data dict with 'mat', 'y', optionally 'task_ids'
        n_seeds: Number of seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
    
    Returns:
        List of result dicts
    """
    mat = data['mat']
    y = data['y']
    
    logger.info(f"Benchmark: {mat.shape[0]} agents × {mat.shape[1]} tasks")
    logger.info(f"Budget k is computed per-fold from training data only (fully nested)")
    
    results = loao_fold_matched(mat, y, n_seeds=n_seeds, include_ablations=include_ablations)
    
    # Add benchmark info (but NOT global_k_mr - that would leak test data)
    for r in results:
        r['n_agents'] = mat.shape[0]
        r['n_tasks'] = mat.shape[1]
    
    return results


def main():
    parser = argparse.ArgumentParser(description='LOAO v2: Fully nested matched-budget evaluation')
    parser.add_argument('--benchmark', '-b', type=str, help='Benchmark name')
    parser.add_argument('--all', action='store_true', help='Run all benchmarks')
    parser.add_argument('--output', '-o', type=str, help='Output CSV path')
    parser.add_argument('--output-dir', type=str, help='Output directory (for --all)')
    parser.add_argument('--n-seeds', type=int, default=100, help='Number of random seeds')
    parser.add_argument('--no-ablations', action='store_true', help='Skip ablation methods')
    parser.add_argument('--data-dir', type=str, help='Data directory')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--list', action='store_true', help='List available benchmarks')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.list:
        benchmarks = list_benchmarks(args.data_dir)
        print("Available benchmarks:")
        for b in benchmarks:
            print(f"  {b}")
        return
    
    include_ablations = not args.no_ablations
    
    if args.all:
        benchmarks = list_benchmarks(args.data_dir)
        output_dir = Path(args.output_dir) if args.output_dir else Path('results/loao_v2')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_results = []
        for bench_name in benchmarks:
            logger.info(f"\n{'='*60}")
            logger.info(f"=== {bench_name} ===")
            logger.info(f"{'='*60}")
            try:
                data = load_benchmark(bench_name, args.data_dir)
                results = evaluate_loao_v2(
                    data, 
                    n_seeds=args.n_seeds, 
                    include_ablations=include_ablations
                )
                for r in results:
                    r['benchmark'] = bench_name
                all_results.extend(results)
                
                # Save per-benchmark
                df = pd.DataFrame(results)
                df.to_csv(output_dir / f'{bench_name}.csv', index=False)
                logger.info(f"Saved {output_dir / f'{bench_name}.csv'}")
            except Exception as e:
                logger.error(f"Failed on {bench_name}: {e}")
                import traceback
                traceback.print_exc()
        
        # Save combined
        df = pd.DataFrame(all_results)
        df.to_csv(output_dir / 'all.csv', index=False)
        logger.info(f"\nSaved {output_dir / 'all.csv'}")
        
        # Print summary table
        print_summary_table(df)
    
    elif args.benchmark:
        data = load_benchmark(args.benchmark, args.data_dir)
        results = evaluate_loao_v2(
            data, 
            n_seeds=args.n_seeds, 
            include_ablations=include_ablations
        )
        
        for r in results:
            r['benchmark'] = args.benchmark
        
        df = pd.DataFrame(results)
        
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
            logger.info(f"Saved {output_path}")
        else:
            print(df.to_string(index=False))
    
    else:
        parser.print_help()
        sys.exit(1)


def print_summary_table(df):
    """Print a summary table comparing methods across benchmarks."""
    print("\n" + "=" * 80)
    print("SUMMARY: LOAO v2 (Fold-Matched Budget)")
    print("=" * 80)
    
    # Filter to main methods
    main_methods = ['MR', 'Greedy-k', 'Random-k (mean±std)', 'Easiest-k', 'Hardest-k']
    
    benchmarks = df['benchmark'].unique()
    
    # Build comparison table
    rows = []
    for bench in sorted(benchmarks):
        bench_df = df[df['benchmark'] == bench]
        
        row = {'benchmark': bench}
        
        for method in main_methods:
            method_df = bench_df[bench_df['method'] == method]
            if len(method_df) > 0:
                row[f'{method}_rho'] = method_df.iloc[0]['rho']
            else:
                row[f'{method}_rho'] = np.nan
        
        # Add k stats
        mr_row = bench_df[bench_df['method'] == 'MR']
        if len(mr_row) > 0:
            row['k_mean'] = mr_row.iloc[0]['k_mean']
            row['k_range'] = f"{mr_row.iloc[0]['k_min']:.0f}-{mr_row.iloc[0]['k_max']:.0f}"
        
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    
    # Print
    print(f"\n{'Benchmark':<20} {'k (mean)':<10} {'k range':<10} "
          f"{'MR':>8} {'Greedy':>8} {'Random':>8} {'Easiest':>8} {'Hardest':>8}")
    print("-" * 90)
    
    for _, row in summary_df.iterrows():
        k_mean = row.get('k_mean', np.nan)
        k_range = row.get('k_range', '--')
        
        mr = row.get('MR_rho', np.nan)
        greedy = row.get('Greedy-k_rho', np.nan)
        rand = row.get('Random-k (mean±std)_rho', np.nan)
        easy = row.get('Easiest-k_rho', np.nan)
        hard = row.get('Hardest-k_rho', np.nan)
        
        print(f"{row['benchmark']:<20} {k_mean:<10.1f} {k_range:<10} "
              f"{mr:>8.3f} {greedy:>8.3f} {rand:>8.3f} {easy:>8.3f} {hard:>8.3f}")
    
    # Aggregate
    print("-" * 90)
    print(f"{'MEAN':<20} {'':>10} {'':>10} ", end='')
    for method in main_methods:
        col = f'{method}_rho'
        if col in summary_df.columns:
            print(f"{summary_df[col].mean():>8.3f} ", end='')
    print()
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
