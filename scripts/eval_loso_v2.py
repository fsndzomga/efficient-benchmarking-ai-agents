#!/usr/bin/env python3
"""
LOSO v2: Fully Nested Matched-Budget Leave-One-Scaffold-Out Evaluation.

Key difference from v1:
- For each held-out scaffold (fold), compute the MR band on training scaffolds first
- Get the fold-specific budget k_s = len(mr_selected)
- Evaluate ALL other methods (greedy, random, easiest, hardest, stratified) at THAT fold's k_s
- This is the cleanest fully nested matched-budget design

This ensures:
1. Task selection is always nested (never sees test scaffold's agents)
2. Budget matching is exact per-fold (not approximate global match)
3. Results are directly comparable across methods

Note: Under LOSO, the fold-level k_s may vary more than in LOAO, because leaving
out a whole scaffold can shift task pass rates more than leaving out one agent.
The k statistics (mean, std, min, max) are therefore especially important here.

Usage:
    python eval_loso_v2.py --benchmark terminalbench --output results/loso_v2_terminalbench.csv
    python eval_loso_v2.py --all --output-dir results/loso_v2/
"""

import argparse
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from core import (
    get_midrange_tasks, select_greedy_r2, select_random,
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


def loso_fold_matched(mat, y, scaffolds, n_seeds=100, include_ablations=True):
    """
    Fully nested, fold-matched LOSO evaluation.
    
    For each held-out scaffold:
      1. Compute MR band on training scaffolds' agents → get k_s
      2. Evaluate MR with that band
      3. Evaluate all other methods at SAME k_s
    
    This is the cleanest matched-budget nested design.
    
    Note: Metrics are computed by pooling predictions across all held-out scaffolds,
    so larger scaffolds contribute proportionally more test agents (micro-averaging).
    This is not "average LOSO across scaffolds" but "pooled LOSO over all held-out agents."
    
    Under LOSO, removing one scaffold can shift pass rates more than LOAO,
    so k_s may vary more across splits than k_i in LOAO.
    
    Args:
        mat: Performance matrix (n_agents × n_tasks)
        y: Target scores (n_agents,)
        scaffolds: Scaffold labels for each agent (pandas Series)
        n_seeds: Number of random seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
    
    Returns:
        List of result dicts with per-method metrics and k statistics
    """
    unique_scaffolds = scaffolds.unique()
    n_scaffolds = len(unique_scaffolds)
    
    # Accumulate predictions and ground truth across all scaffold splits
    all_preds = {
        'MR': [],
        'Greedy-k': [],
    }
    if include_ablations:
        all_preds['Easiest-k'] = []
        all_preds['Hardest-k'] = []
        all_preds['Stratified-k'] = []
    
    # Random predictions: one list per seed
    rand_preds = {seed: [] for seed in range(n_seeds)}
    
    # Ground truth for all test agents
    all_y_true = []
    
    # Track fold-specific k values
    k_per_split = []
    
    # Track skipped splits for transparent reporting
    skipped_scaffolds = []
    skipped_test_agents = 0
    n_test_agents_total = 0
    
    logger.info(f"Running fold-matched LOSO on {n_scaffolds} scaffolds ({mat.shape[0]} agents)...")
    
    for idx, held_out_scaffold in enumerate(unique_scaffolds):
        # Build train/test split
        test_mask = scaffolds == held_out_scaffold
        train_mask = ~test_mask
        
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            logger.warning(f"Empty train or test set for scaffold {held_out_scaffold}, skipping")
            continue
        
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        
        mat_train = mat[train_idx]
        y_train = y[train_idx]
        mat_test = mat[test_idx]
        y_test = y[test_idx]
        
        # Track total test agents for transparency
        n_test_agents_total += len(test_idx)
        
        # 1) Compute fold-specific MR band on training data only
        mr_selected = get_midrange_tasks(mat_train)
        k_s = len(mr_selected)
        
        # Skip splits where MR band is empty (e.g., training on 1 agent)
        # This can happen when one scaffold dominates and the other is tiny
        if k_s == 0:
            skipped_scaffolds.append(held_out_scaffold)
            skipped_test_agents += len(test_idx)
            logger.warning(f"Empty MR band for held-out scaffold {held_out_scaffold} "
                          f"(training on {len(train_idx)} agents, test on {len(test_idx)} agents); skipping this split")
            continue
        
        k_per_split.append(k_s)
        
        if k_s < 3:
            logger.warning(f"Very small MR band for scaffold {held_out_scaffold}: k_s={k_s}")
        
        # 2) MR prediction (uses its natural band)
        mr_pred = predict_with_tasks(mat_train, y_train, mat_test, mr_selected)
        all_preds['MR'].extend(mr_pred.tolist())
        
        # 3) Greedy-k at SAME fold budget k_s
        greedy_selected = select_greedy_r2(mat_train, y_train, k_s)
        greedy_pred = predict_with_tasks(mat_train, y_train, mat_test, greedy_selected)
        all_preds['Greedy-k'].extend(greedy_pred.tolist())
        
        # 4) Ablation methods at SAME fold budget k_s
        if include_ablations:
            easiest_selected = select_easiest(mat_train, k_s)
            hardest_selected = select_hardest(mat_train, k_s)
            stratified_selected = select_stratified(mat_train, k_s)
            
            all_preds['Easiest-k'].extend(
                predict_with_tasks(mat_train, y_train, mat_test, easiest_selected).tolist()
            )
            all_preds['Hardest-k'].extend(
                predict_with_tasks(mat_train, y_train, mat_test, hardest_selected).tolist()
            )
            all_preds['Stratified-k'].extend(
                predict_with_tasks(mat_train, y_train, mat_test, stratified_selected).tolist()
            )
        
        # 5) Random seeds at SAME fold budget k_s
        for seed in range(n_seeds):
            # Use split-specific seed to make each scaffold split independent
            rand_selected = select_random(mat.shape[1], k_s, seed=seed * 1000 + idx)
            rand_pred = predict_with_tasks(mat_train, y_train, mat_test, rand_selected)
            rand_preds[seed].extend(rand_pred.tolist())
        
        # Accumulate ground truth
        all_y_true.extend(y_test.tolist())
        
        # Progress logging
        if (idx + 1) % 5 == 0 or idx == n_scaffolds - 1:
            logger.debug(f"  Completed {idx + 1}/{n_scaffolds} scaffolds")
    
    # Convert to arrays for metric computation
    y_true = np.array(all_y_true)
    
    if len(y_true) == 0:
        logger.error("No valid predictions across all scaffold splits")
        return []
    
    if len(k_per_split) < n_scaffolds:
        logger.warning(f"Partial LOSO: {len(k_per_split)}/{n_scaffolds} splits had valid MR bands")
        logger.warning(f"  Skipped scaffolds: {skipped_scaffolds}")
        logger.warning(f"  Skipped test agents: {skipped_test_agents}/{n_test_agents_total}")
    
    # Compute k statistics with full transparency
    k_stats = {
        'k_mean': np.mean(k_per_split),
        'k_std': np.std(k_per_split),
        'k_min': np.min(k_per_split),
        'k_max': np.max(k_per_split),
        'k_median': np.median(k_per_split),
        'n_splits_total': n_scaffolds,
        'n_splits_used': len(k_per_split),
        'n_splits_skipped': len(skipped_scaffolds),
        'n_test_agents_total': n_test_agents_total,
        'n_test_agents_used': n_test_agents_total - skipped_test_agents,
        'n_test_agents_skipped': skipped_test_agents,
    }
    
    logger.info(f"  k per split: {k_stats['k_mean']:.1f} ± {k_stats['k_std']:.1f} "
                f"(range: {k_stats['k_min']}-{k_stats['k_max']}) across {k_stats['n_splits_used']} scaffolds")
    
    # Aggregate metrics for each method
    results = []
    
    for method, pred_list in all_preds.items():
        pred_arr = np.array(pred_list)
        metrics = compute_metrics(y_true, pred_arr)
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
        pred_arr = np.array(rand_preds[seed])
        m = compute_metrics(y_true, pred_arr)
        rand_rhos.append(m['rho'])
        rand_taus.append(m['tau'])
        rand_r2s.append(m['r2'])
    
    valid_rhos = [r for r in rand_rhos if not np.isnan(r)]
    
    if valid_rhos:
        best_idx = np.nanargmax(rand_rhos)
        worst_idx = np.nanargmin(rand_rhos)
        
        # Get MR rho for comparison (explicit lookup by method name)
        mr_rho = next((r['rho'] for r in results if r['method'] == 'MR'), np.nan)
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


def evaluate_loso_v2(data, n_seeds=100, include_ablations=True):
    """
    Run LOSO v2 evaluation (fold-matched budget).
    
    Fully nested: no computation on the full matrix is used to define budgets.
    The MR band and comparison budget k_s are computed inside each LOSO fold.
    
    Args:
        data: Benchmark data dict with 'mat', 'y', 'scaffolds'
        n_seeds: Number of seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
    
    Returns:
        List of result dicts
    """
    mat = data['mat']
    y = data['y']
    
    if 'scaffolds' not in data:
        logger.error("No 'scaffolds' key in data - cannot run LOSO")
        return []
    
    scaffolds = data['scaffolds']
    
    # Keep all non-empty scaffolds; LOSO metrics are pooled across held-out agents,
    # so single-agent scaffolds are still valid test splits.
    scaffold_counts = scaffolds.value_counts()
    n_scaffolds = len(scaffold_counts)
    
    if n_scaffolds < 2:
        logger.error(f"Only {n_scaffolds} scaffold(s) available - LOSO requires at least 2")
        return []
    
    # Check that we'll have enough test agents for meaningful metrics (need ≥2 for correlation)
    min_other_agents = mat.shape[0] - scaffold_counts.max()
    if min_other_agents < 2:
        logger.error(f"Largest scaffold has {scaffold_counts.max()} agents, leaving only "
                    f"{min_other_agents} test agent(s) - LOSO requires at least 2 test agents for correlation")
        return []
    
    logger.info(f"LOSO v2: {mat.shape[0]} agents, {mat.shape[1]} tasks, {n_scaffolds} scaffolds")
    logger.info(f"  Scaffold sizes: {dict(scaffold_counts)}")
    
    # Run fully nested evaluation
    results = loso_fold_matched(
        mat, y, scaffolds,
        n_seeds=n_seeds,
        include_ablations=include_ablations
    )
    
    return results


def print_summary_table(df):
    """Print a summary table of results."""
    if df.empty:
        print("No results to display")
        return
    
    # Extract relevant columns
    cols = ['method', 'rho', 'tau', 'r2']
    if 'rho_std' in df.columns:
        cols.insert(2, 'rho_std')
    if 'pct_ge_mr' in df.columns:
        cols.append('pct_ge_mr')
    if 'k_mean' in df.columns:
        cols.extend(['k_mean', 'k_std'])
    
    available_cols = [c for c in cols if c in df.columns]
    print(df[available_cols].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description='LOSO v2: Fully Nested Matched-Budget Leave-One-Scaffold-Out Evaluation'
    )
    parser.add_argument('--benchmark', '-b', type=str, help='Benchmark name')
    parser.add_argument('--all', action='store_true', help='Run all benchmarks with scaffold info')
    parser.add_argument('--output', '-o', type=str, help='Output CSV path')
    parser.add_argument('--output-dir', type=str, help='Output directory (for --all)')
    parser.add_argument('--n-seeds', type=int, default=100, help='Number of random seeds')
    parser.add_argument('--include-ablations', action='store_true', help='Include ablation methods')
    parser.add_argument('--data-dir', type=str, help='Data directory')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.all:
        # Find benchmarks with scaffold info
        benchmarks = list_benchmarks(args.data_dir)
        output_dir = Path(args.output_dir) if args.output_dir else Path('results/loso_v2')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_results = []
        for bench_name in benchmarks:
            logger.info(f"\n{'='*60}")
            logger.info(f"=== {bench_name} ===")
            logger.info(f"{'='*60}")
            try:
                data = load_benchmark(bench_name, args.data_dir)
                if 'scaffolds' not in data:
                    logger.info(f"  Skipping (no scaffolds)")
                    continue
                
                results = evaluate_loso_v2(
                    data,
                    n_seeds=args.n_seeds,
                    include_ablations=args.include_ablations
                )
                for r in results:
                    r['benchmark'] = bench_name
                    r['protocol'] = 'loso_v2'
                all_results.extend(results)
                
                # Save per-benchmark
                df = pd.DataFrame(results)
                df.to_csv(output_dir / f'{bench_name}.csv', index=False)
                logger.info(f"Saved {output_dir / f'{bench_name}.csv'}")
                
            except Exception as e:
                logger.error(f"Failed on {bench_name}: {e}")
                import traceback
                traceback.print_exc()
        
        if all_results:
            df = pd.DataFrame(all_results)
            df.to_csv(output_dir / 'all.csv', index=False)
            logger.info(f"\nSaved combined results: {output_dir / 'all.csv'}")
            
            print("\n" + "="*80)
            print("SUMMARY")
            print("="*80)
            for bench in df['benchmark'].unique():
                print(f"\n{bench}:")
                bench_df = df[df['benchmark'] == bench]
                print_summary_table(bench_df)
        else:
            logger.warning("No benchmarks with scaffold info found")
    
    elif args.benchmark:
        data = load_benchmark(args.benchmark, args.data_dir)
        
        if 'scaffolds' not in data:
            logger.error(f"Benchmark '{args.benchmark}' does not have scaffold info")
            sys.exit(1)
        
        results = evaluate_loso_v2(
            data,
            n_seeds=args.n_seeds,
            include_ablations=args.include_ablations
        )
        
        for r in results:
            r['benchmark'] = args.benchmark
            r['protocol'] = 'loso_v2'
        
        df = pd.DataFrame(results)
        
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
            logger.info(f"Saved {output_path}")
        
        print("\n" + "="*80)
        print(f"LOSO v2 Results: {args.benchmark}")
        print("="*80)
        print_summary_table(df)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
