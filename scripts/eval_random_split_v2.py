#!/usr/bin/env python3
"""
Random Split v2: Fully Nested Split-Matched Budget Evaluation.

Key difference from v1:
- For each random train/test split, compute the MR band on training agents first
- Get the split-specific budget k_s = len(mr_selected)
- Evaluate ALL other methods (greedy, random, easiest, hardest, stratified) at THAT split's k_s
- This is the cleanest fully nested split-matched budget design

This ensures:
1. Task selection is always nested (never sees test agents)
2. Budget matching is exact per-split (not approximate global match)
3. Results are directly comparable across methods

For each random train/test split, we recompute the mid-range band on the training
agents only and define the split-specific budget as the size of that band. All
comparison methods are evaluated at that same split-specific budget. We then report
mean and standard deviation across repeated random splits.

Usage:
    python eval_random_split_v2.py --benchmark terminalbench --output results/random_split_v2_tb.csv
    python eval_random_split_v2.py --all --output-dir results/random_split_v2/
    python eval_random_split_v2.py --benchmark gaia --train-ratio 0.7 --n-splits 100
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


def random_split_fold_matched(mat, y, train_ratio=0.8, n_splits=100, n_seeds=100, 
                               include_ablations=True, min_test=2):
    """
    Fully nested, split-matched random train/test evaluation.
    
    For each random split:
      1. Sample train/test agents
      2. Compute MR band on training agents → get k_s
      3. Evaluate MR with that band
      4. Evaluate all other methods at SAME k_s
    
    Unlike LOSO/temporal which pool predictions, random splits aggregate by
    computing mean ± std of metrics across splits (standard for resampling).
    
    Args:
        mat: Performance matrix (n_agents × n_tasks)
        y: Target scores (n_agents,)
        train_ratio: Fraction of agents for training
        n_splits: Number of random train/test splits
        n_seeds: Number of random seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
        min_test: Minimum test agents per split
    
    Returns:
        List of result dicts with per-method metrics and split/k statistics
    """
    n_agents = len(y)
    n_train = max(2, int(n_agents * train_ratio))
    
    # Initialize per-split metrics for each method
    per_method_metrics = {
        'MR': {'rho': [], 'tau': [], 'r2': []},
        'Greedy-k': {'rho': [], 'tau': [], 'r2': []},
    }
    
    if include_ablations:
        per_method_metrics['Easiest-k'] = {'rho': [], 'tau': [], 'r2': []}
        per_method_metrics['Hardest-k'] = {'rho': [], 'tau': [], 'r2': []}
        per_method_metrics['Stratified-k'] = {'rho': [], 'tau': [], 'r2': []}
    
    # Random: per-seed, per-split metrics
    rand_metrics_by_seed = {
        seed: {'rho': [], 'tau': [], 'r2': []}
        for seed in range(n_seeds)
    }
    
    # Track split-specific k values
    k_per_split = []
    
    # Bookkeeping for transparency
    n_splits_used = 0
    n_splits_skipped = 0
    skipped_reasons = {'too_few_test': 0, 'empty_mr': 0}
    
    logger.info(f"Running split-matched random split on {n_agents} agents "
                f"(train_ratio={train_ratio}, n_splits={n_splits})...")
    
    for split_idx in range(n_splits):
        rng = np.random.RandomState(split_idx)
        indices = rng.permutation(n_agents)
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]
        
        # Check minimum requirements
        if len(test_idx) < min_test:
            n_splits_skipped += 1
            skipped_reasons['too_few_test'] += 1
            continue
        
        mat_train = mat[train_idx]
        y_train = y[train_idx]
        mat_test = mat[test_idx]
        y_test = y[test_idx]
        
        # 1) Compute split-specific MR band
        mr_selected = get_midrange_tasks(mat_train)
        k_s = len(mr_selected)
        
        if k_s == 0:
            n_splits_skipped += 1
            skipped_reasons['empty_mr'] += 1
            continue
        
        k_per_split.append(k_s)
        n_splits_used += 1
        
        # 2) MR prediction (uses its natural band)
        mr_pred = predict_with_tasks(mat_train, y_train, mat_test, mr_selected)
        mr_metrics = compute_metrics(y_test, mr_pred)
        per_method_metrics['MR']['rho'].append(mr_metrics['rho'])
        per_method_metrics['MR']['tau'].append(mr_metrics['tau'])
        per_method_metrics['MR']['r2'].append(mr_metrics['r2'])
        
        # 3) Greedy-k at SAME split budget k_s
        greedy_selected = select_greedy_r2(mat_train, y_train, k_s)
        greedy_pred = predict_with_tasks(mat_train, y_train, mat_test, greedy_selected)
        greedy_metrics = compute_metrics(y_test, greedy_pred)
        per_method_metrics['Greedy-k']['rho'].append(greedy_metrics['rho'])
        per_method_metrics['Greedy-k']['tau'].append(greedy_metrics['tau'])
        per_method_metrics['Greedy-k']['r2'].append(greedy_metrics['r2'])
        
        # 4) Ablation methods at SAME split budget k_s
        if include_ablations:
            easiest_selected = select_easiest(mat_train, k_s)
            hardest_selected = select_hardest(mat_train, k_s)
            stratified_selected = select_stratified(mat_train, k_s)
            
            for method, selected in [('Easiest-k', easiest_selected), 
                                      ('Hardest-k', hardest_selected),
                                      ('Stratified-k', stratified_selected)]:
                pred = predict_with_tasks(mat_train, y_train, mat_test, selected)
                metrics = compute_metrics(y_test, pred)
                per_method_metrics[method]['rho'].append(metrics['rho'])
                per_method_metrics[method]['tau'].append(metrics['tau'])
                per_method_metrics[method]['r2'].append(metrics['r2'])
        
        # 5) Random seeds at SAME split budget k_s
        for seed in range(n_seeds):
            # Use seed * 1000 + split_idx for split-specific random draws
            rand_selected = select_random(mat.shape[1], k_s, seed=seed * 1000 + split_idx)
            rand_pred = predict_with_tasks(mat_train, y_train, mat_test, rand_selected)
            rand_metrics = compute_metrics(y_test, rand_pred)
            rand_metrics_by_seed[seed]['rho'].append(rand_metrics['rho'])
            rand_metrics_by_seed[seed]['tau'].append(rand_metrics['tau'])
            rand_metrics_by_seed[seed]['r2'].append(rand_metrics['r2'])
        
        # Progress logging
        if (split_idx + 1) % 20 == 0:
            logger.debug(f"  Completed {split_idx + 1}/{n_splits} splits")
    
    if not k_per_split:
        logger.warning("No valid splits found")
        return []
    
    # Compute k statistics
    k_stats = {
        'k_mean': np.mean(k_per_split),
        'k_std': np.std(k_per_split),
        'k_min': np.min(k_per_split),
        'k_max': np.max(k_per_split),
        'k_median': np.median(k_per_split),
    }
    
    # Bookkeeping stats
    split_stats = {
        'n_splits_total': n_splits,
        'n_splits_used': n_splits_used,
        'n_splits_skipped': n_splits_skipped,
        'splits_skipped_too_few_test': skipped_reasons['too_few_test'],
        'splits_skipped_empty_mr': skipped_reasons['empty_mr'],
        'train_ratio': train_ratio,
        'n_train_agents_per_split': n_train,
        'n_test_agents_per_split': n_agents - n_train,
    }
    
    logger.info(f"  Splits: {n_splits_used}/{n_splits} used "
                f"(skipped: {skipped_reasons['too_few_test']} too-few-test, "
                f"{skipped_reasons['empty_mr']} empty-MR)")
    logger.info(f"  k per split: {k_stats['k_mean']:.1f} ± {k_stats['k_std']:.1f} "
                f"(range: {k_stats['k_min']}-{k_stats['k_max']})")
    
    # Aggregate metrics for each method (mean ± std across splits)
    results = []
    
    for method, metrics_dict in per_method_metrics.items():
        rhos = metrics_dict['rho']
        taus = metrics_dict['tau']
        r2s = metrics_dict['r2']
        
        if len(rhos) < 3:
            logger.warning(f"{method}: only {len(rhos)} valid splits")
            continue
        
        results.append({
            'method': method,
            'rho': np.nanmean(rhos),
            'rho_std': np.nanstd(rhos),
            'tau': np.nanmean(taus),
            'tau_std': np.nanstd(taus),
            'r2': np.nanmean(r2s),
            'r2_std': np.nanstd(r2s),
            'n_valid_splits': len(rhos),
            **k_stats,
            **split_stats,
        })
        logger.info(f"  {method}: ρ={np.nanmean(rhos):.3f}±{np.nanstd(rhos):.3f}")
    
    # Random-k aggregation: first average each seed across splits, then aggregate across seeds
    # NOTE: For MR/Greedy, rho_std is variance across train/test splits.
    #       For Random-k, rho_std is variance across seeds (each seed averaged over splits).
    #       These measure different sources of variation.
    seed_mean_rhos = []
    seed_mean_taus = []
    seed_mean_r2s = []
    
    for seed in range(n_seeds):
        rhos = rand_metrics_by_seed[seed]['rho']
        taus = rand_metrics_by_seed[seed]['tau']
        r2s = rand_metrics_by_seed[seed]['r2']
        
        # Allow missing values (NaN metrics) - nanmean handles them
        seed_mean_rhos.append(np.nanmean(rhos))
        seed_mean_taus.append(np.nanmean(taus))
        seed_mean_r2s.append(np.nanmean(r2s))
    
    valid_seed_rhos = [r for r in seed_mean_rhos if not np.isnan(r)]
    
    if valid_seed_rhos:
        best_idx = np.nanargmax(seed_mean_rhos)
        worst_idx = np.nanargmin(seed_mean_rhos)
        
        # Get MR rho for comparison (explicit lookup)
        mr_rho = next((r['rho'] for r in results if r['method'] == 'MR'), np.nan)
        n_ge_mr = sum(1 for r in seed_mean_rhos if not np.isnan(r) and r >= mr_rho) if not np.isnan(mr_rho) else 0
        pct_ge_mr = 100 * n_ge_mr / len(valid_seed_rhos) if valid_seed_rhos else np.nan
        
        # Random-k mean±std (across seeds, each seed is averaged across splits)
        results.append({
            'method': 'Random-k (mean±std)',
            'rho': np.nanmean(seed_mean_rhos),
            'rho_std': np.nanstd(seed_mean_rhos),
            'tau': np.nanmean(seed_mean_taus),
            'tau_std': np.nanstd(seed_mean_taus),
            'r2': np.nanmean(seed_mean_r2s),
            'r2_std': np.nanstd(seed_mean_r2s),
            'n_seeds': len(valid_seed_rhos),
            'n_valid_splits': n_splits_used,
            **k_stats,
            **split_stats,
        })
        
        # Random-k best (best seed's mean across splits)
        results.append({
            'method': 'Random-k (best)',
            'seed': best_idx,
            'rho': seed_mean_rhos[best_idx],
            'tau': seed_mean_taus[best_idx],
            'r2': seed_mean_r2s[best_idx],
            **k_stats,
            **split_stats,
        })
        
        # Random-k worst
        results.append({
            'method': 'Random-k (worst)',
            'seed': worst_idx,
            'rho': seed_mean_rhos[worst_idx],
            'tau': seed_mean_taus[worst_idx],
            'r2': seed_mean_r2s[worst_idx],
            **k_stats,
            **split_stats,
        })
        
        # % >= MR
        results.append({
            'method': 'Random-k (% >= MR)',
            'pct_ge_mr': pct_ge_mr,
            'n_seeds_ge_mr': n_ge_mr,
            'n_seeds_total': len(valid_seed_rhos),
            **k_stats,
            **split_stats,
        })
        
        logger.info(f"  Random-k mean: ρ={np.nanmean(seed_mean_rhos):.3f}±{np.nanstd(seed_mean_rhos):.3f}")
        logger.info(f"  Random-k best: ρ={seed_mean_rhos[best_idx]:.3f} (seed {best_idx})")
        logger.info(f"  Random-k worst: ρ={seed_mean_rhos[worst_idx]:.3f} (seed {worst_idx})")
        logger.info(f"  Random-k %≥MR: {pct_ge_mr:.1f}% ({n_ge_mr}/{len(valid_seed_rhos)})")
    
    return results


def evaluate_random_split_v2(data, train_ratio=0.8, n_splits=100, n_seeds=100, 
                              include_ablations=True, min_test=2):
    """
    Run Random Split v2 evaluation (split-matched budget).
    
    Fully nested: no computation on the full matrix is used to define budgets.
    The MR band and comparison budget k_s are computed inside each random split.
    
    Args:
        data: Benchmark data dict with 'mat', 'y'
        train_ratio: Fraction of agents for training
        n_splits: Number of random train/test splits
        n_seeds: Number of seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
        min_test: Minimum test agents per split
    
    Returns:
        List of result dicts
    """
    mat = data['mat']
    y = data['y']
    
    n_agents = mat.shape[0]
    n_train = max(2, int(n_agents * train_ratio))
    n_test = n_agents - n_train
    
    if n_test < min_test:
        logger.warning(f"Not enough test agents: {n_test} (need {min_test})")
        return []
    
    logger.info(f"Benchmark: {n_agents} agents × {mat.shape[1]} tasks")
    logger.info(f"Train/test split: {n_train}/{n_test} agents ({train_ratio:.0%}/{1-train_ratio:.0%})")
    logger.info(f"Budget k is computed per-split from training data only (fully nested)")
    
    results = random_split_fold_matched(
        mat, y,
        train_ratio=train_ratio,
        n_splits=n_splits,
        n_seeds=n_seeds,
        include_ablations=include_ablations,
        min_test=min_test
    )
    
    # Add benchmark info
    for r in results:
        r['n_agents'] = mat.shape[0]
        r['n_tasks'] = mat.shape[1]
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Random Split v2: Fully nested split-matched budget evaluation')
    parser.add_argument('--benchmark', '-b', type=str, help='Benchmark name')
    parser.add_argument('--all', action='store_true', help='Run all benchmarks')
    parser.add_argument('--output', '-o', type=str, help='Output CSV path')
    parser.add_argument('--output-dir', type=str, help='Output directory (for --all)')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='Train set ratio (default: 0.8)')
    parser.add_argument('--n-splits', type=int, default=100, help='Number of random splits (default: 100)')
    parser.add_argument('--n-seeds', type=int, default=100, help='Number of random seeds for Random-k (default: 100)')
    parser.add_argument('--no-ablations', action='store_true', help='Skip ablation methods')
    parser.add_argument('--min-test', type=int, default=2, help='Minimum test agents per split')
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
        output_dir = Path(args.output_dir) if args.output_dir else Path('results/random_split_v2')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_results = []
        for bench_name in benchmarks:
            logger.info(f"\n{'='*60}")
            logger.info(f"=== {bench_name} ===")
            logger.info(f"{'='*60}")
            try:
                data = load_benchmark(bench_name, args.data_dir)
                results = evaluate_random_split_v2(
                    data,
                    train_ratio=args.train_ratio,
                    n_splits=args.n_splits,
                    n_seeds=args.n_seeds,
                    include_ablations=include_ablations,
                    min_test=args.min_test
                )
                
                if not results:
                    logger.warning(f"No valid results for {bench_name}")
                    continue
                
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
        
        if all_results:
            # Save combined
            df = pd.DataFrame(all_results)
            df.to_csv(output_dir / 'all.csv', index=False)
            logger.info(f"\nSaved {output_dir / 'all.csv'}")
            
            # Print summary table
            print_summary_table(df)
        else:
            logger.warning("No valid results found")
    
    elif args.benchmark:
        data = load_benchmark(args.benchmark, args.data_dir)
        results = evaluate_random_split_v2(
            data,
            train_ratio=args.train_ratio,
            n_splits=args.n_splits,
            n_seeds=args.n_seeds,
            include_ablations=include_ablations,
            min_test=args.min_test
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
    print("SUMMARY: Random Split v2 (Split-Matched Budget)")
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
                row[f'{method}_rho_std'] = method_df.iloc[0].get('rho_std', np.nan)
            else:
                row[f'{method}_rho'] = np.nan
                row[f'{method}_rho_std'] = np.nan
        
        # Add stats
        mr_row = bench_df[bench_df['method'] == 'MR']
        if len(mr_row) > 0:
            row['k_mean'] = mr_row.iloc[0]['k_mean']
            row['k_min'] = mr_row.iloc[0]['k_min']
            row['k_max'] = mr_row.iloc[0]['k_max']
            row['n_splits'] = mr_row.iloc[0]['n_splits_used']
        
        # % >= MR
        pct_row = bench_df[bench_df['method'] == 'Random-k (% >= MR)']
        if len(pct_row) > 0:
            row['pct_ge_mr'] = pct_row.iloc[0].get('pct_ge_mr', np.nan)
        
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    
    # Print
    print(f"\n{'Benchmark':<20} {'splits':<7} {'k(mean)':<8} {'k range':<10} "
          f"{'MR':>12} {'Greedy':>12} {'Random':>12} {'%≥MR':>6}")
    print("-" * 105)
    
    for _, row in summary_df.iterrows():
        n_splits = row.get('n_splits', '--')
        k_mean = row.get('k_mean', np.nan)
        k_min = row.get('k_min', np.nan)
        k_max = row.get('k_max', np.nan)
        k_range = f"{k_min:.0f}-{k_max:.0f}" if not np.isnan(k_min) else "--"
        
        mr = row.get('MR_rho', np.nan)
        mr_std = row.get('MR_rho_std', np.nan)
        greedy = row.get('Greedy-k_rho', np.nan)
        greedy_std = row.get('Greedy-k_rho_std', np.nan)
        rand = row.get('Random-k (mean±std)_rho', np.nan)
        rand_std = row.get('Random-k (mean±std)_rho_std', np.nan)
        pct = row.get('pct_ge_mr', np.nan)
        
        mr_str = f"{mr:.3f}±{mr_std:.2f}" if not np.isnan(mr) else "--"
        greedy_str = f"{greedy:.3f}±{greedy_std:.2f}" if not np.isnan(greedy) else "--"
        rand_str = f"{rand:.3f}±{rand_std:.2f}" if not np.isnan(rand) else "--"
        pct_str = f"{pct:.0f}%" if not np.isnan(pct) else "--"
        
        print(f"{row['benchmark']:<20} {n_splits:<7} {k_mean:<8.1f} {k_range:<10} "
              f"{mr_str:>12} {greedy_str:>12} {rand_str:>12} {pct_str:>6}")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
