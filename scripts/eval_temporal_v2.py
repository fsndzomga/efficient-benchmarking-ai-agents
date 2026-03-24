#!/usr/bin/env python3
"""
Temporal v2: Fully Nested Window-Matched Budget Expanding Window Evaluation.

Key difference from v1:
- For each temporal window (prediction date), compute the MR band on training agents first
- Get the window-specific budget k_t = len(mr_selected)
- Evaluate ALL other methods (greedy, random, easiest, hardest, stratified) at THAT window's k_t
- This is the cleanest fully nested window-matched budget design

This ensures:
1. Task selection is always nested (never sees future agents)
2. Budget matching is exact per-window (not approximate global match)
3. Results are directly comparable across methods

Under temporal expanding-window evaluation, task selection is recomputed at each
prediction date using only prior agents. The comparison budget is matched exactly
within each window to the size of that window's mid-range band.

Usage:
    python eval_temporal_v2.py --benchmark terminalbench --output results/temporal_v2_tb.csv
    python eval_temporal_v2.py --all --output-dir results/temporal_v2/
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


def temporal_window_matched(mat, y, dates, n_seeds=100, include_ablations=True,
                            min_train=3, min_test=1):
    """
    Fully nested, window-matched temporal expanding window evaluation.
    
    For each temporal window (prediction date):
      1. Compute MR band on training agents (before date) → get k_t
      2. Evaluate MR with that band
      3. Evaluate all other methods at SAME k_t
    
    Note: Metrics are computed by pooling predictions across all windows,
    so later windows (more test agents) contribute proportionally more (micro-averaging).
    
    Args:
        mat: Performance matrix (n_agents × n_tasks)
        y: Target scores (n_agents,)
        dates: Date labels for each agent (pd.Series or list)
        n_seeds: Number of random seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
        min_train: Minimum training agents per window
        min_test: Minimum test agents per window
    
    Returns:
        List of result dicts with per-method metrics and window/k statistics
    """
    # Get valid (non-null) dates and their indices
    if hasattr(dates, 'notna'):  # pd.Series
        valid_mask = dates.notna()
        valid_dates = dates[valid_mask]
        valid_indices = np.where(valid_mask.values)[0]
    else:  # list or array
        valid_mask = [d is not None for d in dates]
        valid_dates = pd.Series([d for d in dates if d is not None])
        valid_indices = np.array([i for i, d in enumerate(dates) if d is not None])
    
    n_valid = len(valid_indices)
    if n_valid < min_train + min_test:
        logger.warning(f"Not enough agents with dates: {n_valid} (need {min_train + min_test})")
        return []
    
    # Work only with valid-date subset
    mat_valid = mat[valid_indices]
    y_valid = y[valid_indices]
    dates_valid = valid_dates.values if hasattr(valid_dates, 'values') else np.array(list(valid_dates))
    
    unique_dates = sorted(set(dates_valid))
    n_windows_total = len(unique_dates)
    
    # Initialize pooled predictions for each method
    all_y_true = []
    preds = {
        'MR': [],
        'Greedy-k': [],
    }
    
    if include_ablations:
        preds['Easiest-k'] = []
        preds['Hardest-k'] = []
        preds['Stratified-k'] = []
    
    # Random predictions: one list per seed
    rand_preds = {seed: [] for seed in range(n_seeds)}
    
    # Track window-specific k values
    k_per_window = []
    
    # Bookkeeping for transparency
    n_windows_used = 0
    n_windows_skipped = 0
    skipped_reasons = {'too_few_train': 0, 'too_few_test': 0, 'empty_mr': 0}
    n_test_agents_total = 0
    n_test_agents_used = 0
    
    logger.info(f"Running window-matched temporal on {n_windows_total} unique dates ({n_valid} agents with dates)...")
    
    for window_idx, split_date in enumerate(unique_dates):
        train_mask = dates_valid < split_date
        test_mask = dates_valid == split_date
        
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        
        n_test_agents_total += len(test_idx)
        
        # Check minimum requirements
        if len(train_idx) < min_train:
            n_windows_skipped += 1
            skipped_reasons['too_few_train'] += 1
            continue
        
        if len(test_idx) < min_test:
            n_windows_skipped += 1
            skipped_reasons['too_few_test'] += 1
            continue
        
        mat_train = mat_valid[train_idx]
        y_train = y_valid[train_idx]
        mat_test = mat_valid[test_idx]
        y_test = y_valid[test_idx]
        
        # 1) Compute window-specific MR band
        mr_selected = get_midrange_tasks(mat_train)
        k_t = len(mr_selected)
        
        if k_t == 0:
            n_windows_skipped += 1
            skipped_reasons['empty_mr'] += 1
            continue
        
        k_per_window.append(k_t)
        n_windows_used += 1
        n_test_agents_used += len(test_idx)
        
        # Pool ground truth
        all_y_true.extend(y_test.tolist())
        
        # 2) MR prediction (uses its natural band)
        mr_pred = predict_with_tasks(mat_train, y_train, mat_test, mr_selected)
        preds['MR'].extend(mr_pred.tolist())
        
        # 3) Greedy-k at SAME window budget k_t
        greedy_selected = select_greedy_r2(mat_train, y_train, k_t)
        greedy_pred = predict_with_tasks(mat_train, y_train, mat_test, greedy_selected)
        preds['Greedy-k'].extend(greedy_pred.tolist())
        
        # 4) Ablation methods at SAME window budget k_t
        if include_ablations:
            easiest_selected = select_easiest(mat_train, k_t)
            hardest_selected = select_hardest(mat_train, k_t)
            stratified_selected = select_stratified(mat_train, k_t)
            
            easiest_pred = predict_with_tasks(mat_train, y_train, mat_test, easiest_selected)
            hardest_pred = predict_with_tasks(mat_train, y_train, mat_test, hardest_selected)
            stratified_pred = predict_with_tasks(mat_train, y_train, mat_test, stratified_selected)
            
            preds['Easiest-k'].extend(easiest_pred.tolist())
            preds['Hardest-k'].extend(hardest_pred.tolist())
            preds['Stratified-k'].extend(stratified_pred.tolist())
        
        # 5) Random seeds at SAME window budget k_t
        # Use seed * 1000 + window_idx for window-specific random draws
        for seed in range(n_seeds):
            rand_selected = select_random(mat_valid.shape[1], k_t, seed=seed * 1000 + window_idx)
            rand_pred = predict_with_tasks(mat_train, y_train, mat_test, rand_selected)
            rand_preds[seed].extend(rand_pred.tolist())
        
        # Progress logging
        if (window_idx + 1) % 10 == 0:
            logger.debug(f"  Completed {window_idx + 1}/{n_windows_total} windows")
    
    if not k_per_window:
        logger.warning("No valid windows found")
        return []
    
    # Convert to arrays
    y_true = np.array(all_y_true)
    
    # Compute k statistics
    k_stats = {
        'k_mean': np.mean(k_per_window),
        'k_std': np.std(k_per_window),
        'k_min': np.min(k_per_window),
        'k_max': np.max(k_per_window),
        'k_median': np.median(k_per_window),
    }
    
    # Bookkeeping stats
    window_stats = {
        'n_windows_total': n_windows_total,
        'n_windows_used': n_windows_used,
        'n_windows_skipped': n_windows_skipped,
        'windows_skipped_too_few_train': skipped_reasons['too_few_train'],
        'windows_skipped_too_few_test': skipped_reasons['too_few_test'],
        'windows_skipped_empty_mr': skipped_reasons['empty_mr'],
        'n_test_agents_total': n_test_agents_total,
        'n_test_agents_used': n_test_agents_used,
        'n_test_agents_skipped': n_test_agents_total - n_test_agents_used,
    }
    
    logger.info(f"  Windows: {n_windows_used}/{n_windows_total} used "
                f"(skipped: {skipped_reasons['too_few_train']} too-few-train, "
                f"{skipped_reasons['too_few_test']} too-few-test, "
                f"{skipped_reasons['empty_mr']} empty-MR)")
    logger.info(f"  Test agents: {n_test_agents_used}/{n_test_agents_total} used")
    logger.info(f"  k per window: {k_stats['k_mean']:.1f} ± {k_stats['k_std']:.1f} "
                f"(range: {k_stats['k_min']}-{k_stats['k_max']})")
    
    # Need at least 3 pooled test agents for meaningful correlation
    if len(y_true) < 3:
        logger.warning(f"Only {len(y_true)} pooled test agents, need ≥3 for correlation")
        return []
    
    # Aggregate metrics for each method
    results = []
    
    for method, pred_list in preds.items():
        if len(pred_list) != len(y_true):
            logger.warning(f"{method}: prediction count mismatch ({len(pred_list)} vs {len(y_true)})")
            continue
        
        pred_arr = np.array(pred_list)
        metrics = compute_metrics(y_true, pred_arr)
        
        results.append({
            'method': method,
            'rho': metrics['rho'],
            'tau': metrics['tau'],
            'r2': metrics['r2'],
            'n_test_agents': len(y_true),
            **k_stats,
            **window_stats,
        })
        logger.info(f"  {method}: ρ={metrics['rho']:.3f}, τ={metrics['tau']:.3f}, "
                    f"R²={metrics['r2']:.3f}")
    
    # Random-k aggregation
    rand_rhos, rand_taus, rand_r2s = [], [], []
    for seed in range(n_seeds):
        if len(rand_preds[seed]) != len(y_true):
            raise ValueError(
                f"Random seed {seed}: prediction count mismatch "
                f"({len(rand_preds[seed])} vs {len(y_true)})"
            )
        pred_arr = np.array(rand_preds[seed])
        m = compute_metrics(y_true, pred_arr)
        rand_rhos.append(m['rho'])
        rand_taus.append(m['tau'])
        rand_r2s.append(m['r2'])
    
    valid_rhos = [r for r in rand_rhos if not np.isnan(r)]
    
    if valid_rhos:
        best_idx = np.nanargmax(rand_rhos)
        worst_idx = np.nanargmin(rand_rhos)
        
        # Get MR rho for comparison (explicit lookup, not brittle index)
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
            'n_test_agents': len(y_true),
            **k_stats,
            **window_stats,
        })
        
        # Random-k best
        results.append({
            'method': 'Random-k (best)',
            'seed': best_idx,
            'rho': rand_rhos[best_idx],
            'tau': rand_taus[best_idx],
            'r2': rand_r2s[best_idx],
            **k_stats,
            **window_stats,
        })
        
        # Random-k worst
        results.append({
            'method': 'Random-k (worst)',
            'seed': worst_idx,
            'rho': rand_rhos[worst_idx],
            'tau': rand_taus[worst_idx],
            'r2': rand_r2s[worst_idx],
            **k_stats,
            **window_stats,
        })
        
        # % >= MR
        results.append({
            'method': 'Random-k (% >= MR)',
            'pct_ge_mr': pct_ge_mr,
            'n_seeds_ge_mr': n_ge_mr,
            'n_seeds_total': len(valid_rhos),
            **k_stats,
            **window_stats,
        })
        
        logger.info(f"  Random-k mean: ρ={np.nanmean(rand_rhos):.3f}±{np.nanstd(rand_rhos):.3f}")
        logger.info(f"  Random-k best: ρ={rand_rhos[best_idx]:.3f} (seed {best_idx})")
        logger.info(f"  Random-k worst: ρ={rand_rhos[worst_idx]:.3f} (seed {worst_idx})")
        logger.info(f"  Random-k %≥MR: {pct_ge_mr:.1f}% ({n_ge_mr}/{len(valid_rhos)})")
    
    return results


def evaluate_temporal_v2(data, n_seeds=100, include_ablations=True, min_train=3, min_test=1):
    """
    Run Temporal v2 evaluation (window-matched budget).
    
    Fully nested: no computation on the full matrix is used to define budgets.
    The MR band and comparison budget k_t are computed inside each temporal window.
    
    Args:
        data: Benchmark data dict with 'mat', 'y', 'dates'
        n_seeds: Number of seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
        min_train: Minimum training agents per window
        min_test: Minimum test agents per window
    
    Returns:
        List of result dicts
    """
    mat = data['mat']
    y = data['y']
    
    if 'dates' not in data or data['dates'] is None:
        logger.error("No 'dates' key in data - cannot run temporal evaluation")
        return []
    
    dates = data['dates']
    
    # Count valid dates
    if hasattr(dates, 'notna'):  # pd.Series
        n_valid_dates = dates.notna().sum()
        n_unique_dates = dates.dropna().nunique()
    else:
        n_valid_dates = sum(1 for d in dates if d is not None)
        n_unique_dates = len(set(d for d in dates if d is not None))
    
    if n_valid_dates < min_train + min_test:
        logger.warning(f"Not enough agents with dates: {n_valid_dates}")
        return []
    
    logger.info(f"Benchmark: {mat.shape[0]} agents × {mat.shape[1]} tasks")
    logger.info(f"Agents with dates: {n_valid_dates} ({n_unique_dates} unique dates)")
    logger.info(f"Budget k is computed per-window from training data only (fully nested)")
    
    results = temporal_window_matched(
        mat, y, dates, 
        n_seeds=n_seeds, 
        include_ablations=include_ablations,
        min_train=min_train,
        min_test=min_test
    )
    
    # Add benchmark info
    for r in results:
        r['n_agents'] = mat.shape[0]
        r['n_tasks'] = mat.shape[1]
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Temporal v2: Fully nested window-matched budget evaluation')
    parser.add_argument('--benchmark', '-b', type=str, help='Benchmark name')
    parser.add_argument('--all', action='store_true', help='Run all benchmarks with date info')
    parser.add_argument('--output', '-o', type=str, help='Output CSV path')
    parser.add_argument('--output-dir', type=str, help='Output directory (for --all)')
    parser.add_argument('--n-seeds', type=int, default=100, help='Number of random seeds')
    parser.add_argument('--no-ablations', action='store_true', help='Skip ablation methods')
    parser.add_argument('--min-train', type=int, default=3, help='Min training agents per window')
    parser.add_argument('--min-test', type=int, default=1, help='Min test agents per window')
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
        output_dir = Path(args.output_dir) if args.output_dir else Path('results/temporal_v2')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_results = []
        for bench_name in benchmarks:
            logger.info(f"\n{'='*60}")
            logger.info(f"=== {bench_name} ===")
            logger.info(f"{'='*60}")
            try:
                data = load_benchmark(bench_name, args.data_dir)
                
                if 'dates' not in data or data['dates'] is None:
                    logger.info(f"Skipping {bench_name}: no date information")
                    continue
                
                # Check if enough agents have dates
                dates = data['dates']
                if hasattr(dates, 'notna'):
                    n_valid = dates.notna().sum()
                else:
                    n_valid = sum(1 for d in dates if d is not None)
                
                if n_valid < args.min_train + args.min_test:
                    logger.info(f"Skipping {bench_name}: only {n_valid} agents with dates")
                    continue
                
                results = evaluate_temporal_v2(
                    data, 
                    n_seeds=args.n_seeds, 
                    include_ablations=include_ablations,
                    min_train=args.min_train,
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
            logger.warning("No benchmarks with valid temporal data found")
    
    elif args.benchmark:
        data = load_benchmark(args.benchmark, args.data_dir)
        results = evaluate_temporal_v2(
            data, 
            n_seeds=args.n_seeds, 
            include_ablations=include_ablations,
            min_train=args.min_train,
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
    print("SUMMARY: Temporal v2 (Window-Matched Budget)")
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
        
        # Add stats
        mr_row = bench_df[bench_df['method'] == 'MR']
        if len(mr_row) > 0:
            row['k_mean'] = mr_row.iloc[0]['k_mean']
            row['k_min'] = mr_row.iloc[0]['k_min']
            row['k_max'] = mr_row.iloc[0]['k_max']
            row['n_windows'] = mr_row.iloc[0]['n_windows_used']
            row['pooled_test'] = mr_row.iloc[0]['n_test_agents_used']
        
        # % >= MR
        pct_row = bench_df[bench_df['method'] == 'Random-k (% >= MR)']
        if len(pct_row) > 0:
            row['pct_ge_mr'] = pct_row.iloc[0].get('pct_ge_mr', np.nan)
        
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    
    # Print
    print(f"\n{'Benchmark':<20} {'windows':<8} {'pooled':<8} {'k (mean)':<8} {'k range':<10} "
          f"{'MR':>8} {'Greedy':>8} {'Random':>8} {'%≥MR':>6}")
    print("-" * 105)
    
    for _, row in summary_df.iterrows():
        n_windows = row.get('n_windows', '--')
        pooled_test = row.get('pooled_test', '--')
        k_mean = row.get('k_mean', np.nan)
        k_min = row.get('k_min', np.nan)
        k_max = row.get('k_max', np.nan)
        k_range = f"{k_min:.0f}-{k_max:.0f}" if not np.isnan(k_min) else "--"
        
        mr = row.get('MR_rho', np.nan)
        greedy = row.get('Greedy-k_rho', np.nan)
        rand = row.get('Random-k (mean±std)_rho', np.nan)
        pct = row.get('pct_ge_mr', np.nan)
        
        pct_str = f"{pct:.0f}%" if not np.isnan(pct) else "--"
        
        print(f"{row['benchmark']:<20} {n_windows:<8} {pooled_test:<8} {k_mean:<8.1f} {k_range:<10} "
              f"{mr:>8.3f} {greedy:>8.3f} {rand:>8.3f} {pct_str:>6}")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
