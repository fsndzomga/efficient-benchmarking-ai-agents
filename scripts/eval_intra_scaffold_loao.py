#!/usr/bin/env python3
"""
Intra-Scaffold LOAO: Fully Nested Matched-Budget LOAO within each scaffold.

For scaffolds with >10 agents, run LOAO v2-style evaluation restricted to that
scaffold's agents. This reveals which methods win within each scaffold, controlling
for scaffold-specific variance and model differences.

Key features:
- Only scaffolds with >N agents are evaluated (default N=10)
- MR band is computed from training agents within each scaffold fold
- Budget k_i is fully nested (per-fold, per-scaffold)
- Reports per-scaffold results to compare method effectiveness

Usage:
    python eval_intra_scaffold_loao.py --benchmark terminalbench --output results/intra_scaffold_loao.csv
    python eval_intra_scaffold_loao.py --all --output-dir results/intra_scaffold_loao/
    python eval_intra_scaffold_loao.py --min-agents 5 --output results/intra_scaffold_min5.csv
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


def loao_fold_matched_single_scaffold(mat, y, n_seeds=100, include_ablations=True, scaffold_name=""):
    """
    Fully nested, fold-matched LOAO evaluation on a single scaffold's agents.
    
    Identical to LOAO v2, but restricted to agents within one scaffold.
    
    For each held-out agent:
      1. Compute MR band on training agents → get k_i
      2. Evaluate MR with that band
      3. Evaluate all other methods at SAME k_i
    
    Args:
        mat: Performance matrix for this scaffold (n_agents × n_tasks)
        y: Target scores for this scaffold (n_agents,)
        n_seeds: Number of random seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
        scaffold_name: Name of scaffold (for logging)
    
    Returns:
        List of result dicts with per-method metrics and k statistics
    """
    n_agents = mat.shape[0]
    
    if n_agents < 3:
        logger.warning(f"Scaffold {scaffold_name}: too few agents ({n_agents}), skipping")
        return []
    
    # Initialize prediction arrays for each method
    preds = {
        'MR': np.full(n_agents, np.nan),
        'Greedy-k': np.full(n_agents, np.nan),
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
    empty_mr_folds = 0
    
    for i in range(n_agents):
        # Build training set (exclude agent i)
        train_idx = [j for j in range(n_agents) if j != i]
        mat_train = mat[train_idx]
        y_train = y[train_idx]
        x_test = mat[i:i+1]
        
        # 1) Compute fold-specific MR band
        mr_selected = get_midrange_tasks(mat_train)
        k_i = len(mr_selected)
        
        if k_i == 0:
            empty_mr_folds += 1
            continue  # Skip this fold
        
        k_per_fold.append(k_i)
        
        # 2) MR prediction (uses its natural band)
        preds['MR'][i] = predict_with_tasks(mat_train, y_train, x_test, mr_selected)[0]
        
        # 3) Greedy-k at SAME fold budget k_i
        greedy_selected = select_greedy_r2(mat_train, y_train, k_i)
        preds['Greedy-k'][i] = predict_with_tasks(mat_train, y_train, x_test, greedy_selected)[0]
        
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
            # Use seed * 1000 + i for independence
            rand_selected = select_random(mat.shape[1], k_i, seed=seed * 1000 + i)
            rand_preds[seed][i] = predict_with_tasks(mat_train, y_train, x_test, rand_selected)[0]
    
    if not k_per_fold:
        logger.warning(f"Scaffold {scaffold_name}: all folds had empty MR bands")
        return []
    
    # Compute k statistics
    k_stats = {
        'k_mean': np.mean(k_per_fold),
        'k_std': np.std(k_per_fold),
        'k_min': np.min(k_per_fold),
        'k_max': np.max(k_per_fold),
        'k_median': np.median(k_per_fold),
    }
    
    # Count valid predictions
    n_valid = int(np.sum(~np.isnan(preds['MR'])))
    
    if n_valid < 2:
        logger.warning(f"Scaffold {scaffold_name}: only {n_valid} valid predictions, need ≥2 for correlation")
        return []
    
    # Aggregate metrics for each method
    results = []
    
    for method, pred_arr in preds.items():
        valid_mask = ~np.isnan(pred_arr)
        if np.sum(valid_mask) < 2:
            continue
        metrics = compute_metrics(y[valid_mask], pred_arr[valid_mask])
        
        results.append({
            'method': method,
            'rho': metrics['rho'],
            'tau': metrics['tau'],
            'r2': metrics['r2'],
            'n_valid': int(np.sum(valid_mask)),
            **k_stats,
        })
    
    if not results:
        return []
    
    # Random-k aggregation
    rand_rhos, rand_taus, rand_r2s = [], [], []
    for seed in range(n_seeds):
        pred_arr = rand_preds[seed]
        valid_mask = ~np.isnan(pred_arr)
        if np.sum(valid_mask) >= 2:
            m = compute_metrics(y[valid_mask], pred_arr[valid_mask])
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
    
    return results


def evaluate_intra_scaffold_loao(data, min_agents=10, n_seeds=100, include_ablations=True):
    """
    Run LOAO v2 evaluation within each scaffold separately.
    
    Only scaffolds with >= min_agents are evaluated.
    
    Args:
        data: Benchmark data dict with 'mat', 'y', 'scaffolds'
        min_agents: Minimum agents per scaffold to include
        n_seeds: Number of seeds for Random-k
        include_ablations: Include Easiest-k, Hardest-k, Stratified-k
    
    Returns:
        List of result dicts with scaffold-specific results
    """
    mat = data['mat']
    y = data['y']
    scaffolds = data.get('scaffolds')
    
    if scaffolds is None:
        logger.error("No scaffold information available for this benchmark")
        return []
    
    # Get scaffold sizes
    scaffold_counts = scaffolds.value_counts()
    eligible_scaffolds = scaffold_counts[scaffold_counts >= min_agents].index.tolist()
    
    logger.info(f"Benchmark: {mat.shape[0]} agents × {mat.shape[1]} tasks")
    logger.info(f"Scaffolds: {len(scaffold_counts)} total, {len(eligible_scaffolds)} with >= {min_agents} agents")
    
    if not eligible_scaffolds:
        logger.warning(f"No scaffolds with >= {min_agents} agents")
        return []
    
    all_results = []
    
    for scaffold in eligible_scaffolds:
        scaffold_mask = scaffolds == scaffold
        scaffold_indices = np.where(scaffold_mask)[0]
        n_scaffold_agents = len(scaffold_indices)
        
        mat_scaffold = mat[scaffold_indices]
        y_scaffold = y[scaffold_indices]
        
        logger.info(f"\n--- {scaffold} ({n_scaffold_agents} agents) ---")
        
        results = loao_fold_matched_single_scaffold(
            mat_scaffold, y_scaffold, 
            n_seeds=n_seeds, 
            include_ablations=include_ablations,
            scaffold_name=scaffold
        )
        
        for r in results:
            r['scaffold'] = scaffold
            r['n_scaffold_agents'] = n_scaffold_agents
            r['n_tasks'] = mat.shape[1]
        
        all_results.extend(results)
        
        # Log summary for this scaffold
        if results:
            mr_result = next((r for r in results if r['method'] == 'MR'), None)
            greedy_result = next((r for r in results if r['method'] == 'Greedy-k'), None)
            rand_result = next((r for r in results if r['method'] == 'Random-k (mean±std)'), None)
            
            if mr_result:
                logger.info(f"  MR: ρ={mr_result['rho']:.3f}, k_mean={mr_result['k_mean']:.1f}")
            if greedy_result:
                logger.info(f"  Greedy-k: ρ={greedy_result['rho']:.3f}")
            if rand_result:
                logger.info(f"  Random-k: ρ={rand_result['rho']:.3f}±{rand_result.get('rho_std', 0):.3f}")
    
    return all_results


def print_scaffold_summary(df, benchmark_name=""):
    """Print summary table comparing methods across scaffolds."""
    if df.empty:
        print("No results to display")
        return
    
    print(f"\n{'='*90}")
    print(f"Intra-Scaffold LOAO Results: {benchmark_name}")
    print(f"{'='*90}")
    
    # Build comparison table
    scaffolds = df['scaffold'].unique()
    
    # Main methods to compare
    main_methods = ['MR', 'Greedy-k', 'Random-k (mean±std)', 'Easiest-k', 'Hardest-k']
    
    print(f"\n{'Scaffold':<30} {'n':<5} {'k_mean':<8} {'MR':>8} {'Greedy':>8} {'Rand(μ)':>10} {'Rand(⌊)':>8} {'Winner':<12}")
    print("-" * 100)
    
    mr_wins = 0
    greedy_wins = 0
    rand_wins = 0
    other_wins = 0
    
    for scaffold in sorted(scaffolds):
        scaffold_df = df[df['scaffold'] == scaffold]
        
        n_agents = scaffold_df['n_scaffold_agents'].iloc[0] if 'n_scaffold_agents' in scaffold_df.columns else '--'
        
        # Get k_mean
        mr_row = scaffold_df[scaffold_df['method'] == 'MR']
        k_mean = mr_row.iloc[0]['k_mean'] if len(mr_row) > 0 else np.nan
        
        # Get rho for each method
        mr_rho = scaffold_df[scaffold_df['method'] == 'MR']['rho'].values[0] if len(scaffold_df[scaffold_df['method'] == 'MR']) > 0 else np.nan
        greedy_rho = scaffold_df[scaffold_df['method'] == 'Greedy-k']['rho'].values[0] if len(scaffold_df[scaffold_df['method'] == 'Greedy-k']) > 0 else np.nan
        rand_mean_row = scaffold_df[scaffold_df['method'] == 'Random-k (mean±std)']
        rand_rho = rand_mean_row.iloc[0]['rho'] if len(rand_mean_row) > 0 else np.nan
        rand_std = rand_mean_row.iloc[0].get('rho_std', 0) if len(rand_mean_row) > 0 else 0
        
        # Use WORST-case random for winner determination (conservative)
        rand_worst_row = scaffold_df[scaffold_df['method'] == 'Random-k (worst)']
        rand_worst_rho = rand_worst_row.iloc[0]['rho'] if len(rand_worst_row) > 0 else np.nan
        
        # Determine winner (Random only wins if worst-case beats others)
        rhos = {'MR': mr_rho, 'Greedy-k': greedy_rho, 'Random-k': rand_worst_rho}
        valid_rhos = {k: v for k, v in rhos.items() if not np.isnan(v)}
        
        if valid_rhos:
            winner = max(valid_rhos, key=valid_rhos.get)
            if winner == 'MR':
                mr_wins += 1
            elif winner == 'Greedy-k':
                greedy_wins += 1
            else:
                rand_wins += 1
        else:
            winner = '--'
        
        # Format random with std
        rand_str = f"{rand_rho:.3f}±{rand_std:.2f}" if not np.isnan(rand_rho) else '--'
        rand_worst_str = f"{rand_worst_rho:.3f}" if not np.isnan(rand_worst_rho) else '--'
        
        # Truncate scaffold name if too long
        scaffold_display = scaffold[:28] + '..' if len(scaffold) > 30 else scaffold
        
        print(f"{scaffold_display:<30} {n_agents:<5} {k_mean:<8.1f} "
              f"{mr_rho:>8.3f} {greedy_rho:>8.3f} {rand_str:>10} {rand_worst_str:>8} {winner:<12}")
    
    print("-" * 100)
    total = mr_wins + greedy_wins + rand_wins
    print(f"{'WINS':<30} {'':>5} {'':>8} {mr_wins:>8} {greedy_wins:>8} {'':>10} {rand_wins:>8}")
    if total > 0:
        print(f"{'WIN %':<30} {'':>5} {'':>8} {100*mr_wins/total:>7.0f}% {100*greedy_wins/total:>7.0f}% {'':>10} {100*rand_wins/total:>7.0f}%")
    
    print("\nNote: Winner determined using worst-case Random (conservative)")
    print("\n")


def main():
    parser = argparse.ArgumentParser(description='Intra-Scaffold LOAO: LOAO v2 within each scaffold')
    parser.add_argument('--benchmark', '-b', type=str, help='Benchmark name')
    parser.add_argument('--all', action='store_true', help='Run all benchmarks')
    parser.add_argument('--output', '-o', type=str, help='Output CSV path')
    parser.add_argument('--output-dir', type=str, help='Output directory (for --all)')
    parser.add_argument('--min-agents', type=int, default=10, help='Minimum agents per scaffold (default: 10)')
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
        output_dir = Path(args.output_dir) if args.output_dir else Path('results/intra_scaffold_loao')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_results = []
        for bench_name in benchmarks:
            logger.info(f"\n{'='*60}")
            logger.info(f"=== {bench_name} ===")
            logger.info(f"{'='*60}")
            try:
                data = load_benchmark(bench_name, args.data_dir)
                
                if 'scaffolds' not in data or data['scaffolds'] is None:
                    logger.warning(f"Skipping {bench_name}: no scaffold information")
                    continue
                
                results = evaluate_intra_scaffold_loao(
                    data, 
                    min_agents=args.min_agents,
                    n_seeds=args.n_seeds, 
                    include_ablations=include_ablations
                )
                
                if not results:
                    logger.warning(f"No eligible scaffolds in {bench_name}")
                    continue
                
                for r in results:
                    r['benchmark'] = bench_name
                all_results.extend(results)
                
                # Save per-benchmark
                df = pd.DataFrame(results)
                df.to_csv(output_dir / f'{bench_name}.csv', index=False)
                logger.info(f"Saved {output_dir / f'{bench_name}.csv'}")
                
                # Print summary for this benchmark
                print_scaffold_summary(df, bench_name)
                
            except Exception as e:
                logger.error(f"Failed on {bench_name}: {e}")
                import traceback
                traceback.print_exc()
        
        if all_results:
            # Save combined
            df = pd.DataFrame(all_results)
            df.to_csv(output_dir / 'all.csv', index=False)
            logger.info(f"\nSaved {output_dir / 'all.csv'}")
            
            # Print overall summary
            print_overall_summary(df)
    
    elif args.benchmark:
        data = load_benchmark(args.benchmark, args.data_dir)
        results = evaluate_intra_scaffold_loao(
            data, 
            min_agents=args.min_agents,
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
        
        print_scaffold_summary(df, args.benchmark)
    
    else:
        parser.print_help()
        sys.exit(1)


def print_overall_summary(df):
    """Print overall summary across all benchmarks."""
    print("\n" + "=" * 80)
    print("OVERALL SUMMARY: Intra-Scaffold LOAO")
    print("=" * 80)
    
    # Count wins across all scaffolds
    scaffolds = df.groupby(['benchmark', 'scaffold']).first().reset_index()
    
    mr_wins = 0
    greedy_wins = 0
    rand_wins = 0
    
    for _, scaffold_row in scaffolds.iterrows():
        bench = scaffold_row['benchmark']
        scaffold = scaffold_row['scaffold']
        
        scaffold_df = df[(df['benchmark'] == bench) & (df['scaffold'] == scaffold)]
        
        mr_rho = scaffold_df[scaffold_df['method'] == 'MR']['rho'].values
        greedy_rho = scaffold_df[scaffold_df['method'] == 'Greedy-k']['rho'].values
        rand_worst_row = scaffold_df[scaffold_df['method'] == 'Random-k (worst)']
        rand_worst_rho = rand_worst_row['rho'].values if len(rand_worst_row) > 0 else []
        
        rhos = {}
        if len(mr_rho) > 0 and not np.isnan(mr_rho[0]):
            rhos['MR'] = mr_rho[0]
        if len(greedy_rho) > 0 and not np.isnan(greedy_rho[0]):
            rhos['Greedy-k'] = greedy_rho[0]
        if len(rand_worst_rho) > 0 and not np.isnan(rand_worst_rho[0]):
            rhos['Random-k'] = rand_worst_rho[0]
        
        if rhos:
            winner = max(rhos, key=rhos.get)
            if winner == 'MR':
                mr_wins += 1
            elif winner == 'Greedy-k':
                greedy_wins += 1
            else:
                rand_wins += 1
    
    total_scaffolds = len(scaffolds)
    total_wins = mr_wins + greedy_wins + rand_wins
    
    print(f"\nTotal scaffolds evaluated: {total_scaffolds}")
    print(f"\nMethod wins (highest ρ within scaffold):")
    print(f"  MR:      {mr_wins:>3} ({100*mr_wins/total_wins if total_wins else 0:.1f}%)")
    print(f"  Greedy:  {greedy_wins:>3} ({100*greedy_wins/total_wins if total_wins else 0:.1f}%)")
    print(f"  Random:  {rand_wins:>3} ({100*rand_wins/total_wins if total_wins else 0:.1f}%)")
    
    # Average metrics across scaffolds
    print(f"\nMean ρ across scaffolds:")
    for method in ['MR', 'Greedy-k', 'Random-k (mean±std)']:
        method_df = df[df['method'] == method]
        if not method_df.empty:
            mean_rho = method_df['rho'].mean()
            std_rho = method_df['rho'].std()
            print(f"  {method:<20}: {mean_rho:.3f} ± {std_rho:.3f}")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
