#!/usr/bin/env python3
"""
Core utilities for paper experiments.

TAXONOMY:

Task Selection Methods:
  Main paper (Section 3):
    - MR: all tasks with pass rate in [0.30, 0.70]
    - Greedy-k (k = |S_MR|): matched-budget greedy
    - Random-k (k = |S_MR|): matched-budget random, report best/worst/mean±std
  
  Ablations (Appendix):
    - Hardest-k: mechanism baseline (shows extreme-difficulty failure)
    - Easiest-k, Stratified-k: additional difficulty-aware baselines
    - Greedy-15, Greedy-20: fixed-k variants

Evaluation Protocols (spanning different forms of shift):
  - Within-Scaffold LOAO (scaffolds with ≥10 agents)
  - LOAO (mixed scaffolds)
  - Random 70/30 split
  - LOSO (scaffold shift)
  - Temporal (temporal shift)

Metrics (always report all three):
  - Spearman's ρ
  - Kendall's τ
  - R²
"""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# TASK SELECTION METHODS
# ═══════════════════════════════════════════════════════════════════════════════

def get_midrange_tasks(mat, lo=0.30, hi=0.70):
    """
    Mid-Range (MR): Select ALL tasks with pass rate in [lo, hi].
    No parameters beyond the band definition. Fully deterministic.
    """
    pass_rates = mat.mean(axis=0)
    return np.where((pass_rates >= lo) & (pass_rates <= hi))[0]


def select_greedy_r2(mat_train, y_train, k):
    """
    Greedy-k: Forward selection optimizing LOO-CV R² with Ridge (α=1.0).
    Use k=15 for Greedy-15, k=20 for Greedy-20, k=|S_MR| for Greedy-k.
    """
    n_agents, n_tasks = mat_train.shape
    k = min(k, n_tasks)
    alpha = 1.0
    
    selected = []
    remaining = list(range(n_tasks))
    
    for _ in range(k):
        best_task, best_r2 = None, -np.inf
        
        for task in remaining:
            test_selected = selected + [task]
            X = mat_train[:, test_selected]
            
            XtX = X.T @ X + alpha * np.eye(len(test_selected))
            try:
                XtX_inv = np.linalg.inv(XtX)
                H = X @ XtX_inv @ X.T
                h_diag = np.diag(H)
                
                beta = XtX_inv @ X.T @ y_train
                y_pred = X @ beta
                
                loo_residuals = (y_train - y_pred) / (1 - h_diag + 1e-10)
                
                ss_res = np.sum(loo_residuals ** 2)
                ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else -np.inf
            except:
                r2 = -np.inf
            
            if r2 > best_r2:
                best_r2, best_task = r2, task
        
        if best_task is not None:
            selected.append(best_task)
            remaining.remove(best_task)
    
    return np.array(selected)


def select_greedy_backward(mat_train, y_train, k):
    """
    Backward Elimination: Start with all tasks, iteratively remove the task
    whose removal leads to the best LOO-CV R² with Ridge (α=1.0).
    
    This is the complement to forward selection (select_greedy_r2).
    Backward elimination can sometimes find better solutions because:
    - Forward selection can get stuck with early choices that block better combos
    - Backward can detect redundant tasks that hurt when combined
    
    Args:
        mat_train: Training performance matrix (n_agents × n_tasks)
        y_train: Target scores (n_agents,)
        k: Target number of tasks to keep
    
    Returns:
        np.array of selected task indices
    """
    n_agents, n_tasks = mat_train.shape
    k = min(k, n_tasks)
    alpha = 1.0
    
    # Start with all tasks
    selected = list(range(n_tasks))
    
    # Iteratively remove tasks until we have k
    while len(selected) > k:
        best_task_to_remove = None
        best_r2 = -np.inf
        
        for task in selected:
            # Try removing this task
            test_selected = [t for t in selected if t != task]
            
            if len(test_selected) == 0:
                continue
                
            X = mat_train[:, test_selected]
            
            XtX = X.T @ X + alpha * np.eye(len(test_selected))
            try:
                XtX_inv = np.linalg.inv(XtX)
                H = X @ XtX_inv @ X.T
                h_diag = np.diag(H)
                
                beta = XtX_inv @ X.T @ y_train
                y_pred = X @ beta
                
                loo_residuals = (y_train - y_pred) / (1 - h_diag + 1e-10)
                
                ss_res = np.sum(loo_residuals ** 2)
                ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else -np.inf
            except:
                r2 = -np.inf
            
            if r2 > best_r2:
                best_r2 = r2
                best_task_to_remove = task
        
        if best_task_to_remove is not None:
            selected.remove(best_task_to_remove)
        else:
            break
    
    return np.array(selected)


def select_random(n_tasks, k, seed=None):
    """Random-k: Select k random tasks."""
    rng = np.random.RandomState(seed)
    return rng.choice(n_tasks, min(k, n_tasks), replace=False)


def select_hardest(mat, k):
    """Hardest-k: Select k tasks with lowest pass rate."""
    pass_rates = mat.mean(axis=0)
    return np.argsort(pass_rates)[:k]


def select_easiest(mat, k):
    """Easiest-k: Select k tasks with highest pass rate."""
    pass_rates = mat.mean(axis=0)
    return np.argsort(pass_rates)[-k:]


def select_stratified(mat, k):
    """
    Stratified-k: Deterministic proportional allocation across coarse difficulty bins
    so the reduced suite approximately preserves the benchmark's overall 
    difficulty distribution.
    
    This is NOT random sampling - it deterministically selects evenly-spaced
    tasks within each bin based on pass-rate ordering.
    
    Bins: [0, 0.33), [0.33, 0.67), [0.67, 1.0]
    """
    pass_rates = mat.mean(axis=0)
    n_tasks = len(pass_rates)
    
    # Define bins
    bins = [(0, 0.33), (0.33, 0.67), (0.67, 1.0)]
    
    # Get tasks in each bin
    bin_tasks = []
    for lo, hi in bins:
        mask = (pass_rates >= lo) & (pass_rates < hi)
        if hi == 1.0:  # Include 1.0 in last bin
            mask = (pass_rates >= lo) & (pass_rates <= hi)
        bin_tasks.append(np.where(mask)[0])
    
    # Calculate proportional allocation
    bin_counts = [len(bt) for bt in bin_tasks]
    total = sum(bin_counts)
    
    if total == 0:
        return np.array([])
    
    # Allocate k tasks proportionally
    selected = []
    remaining_k = k
    
    for i, (bt, count) in enumerate(zip(bin_tasks, bin_counts)):
        if count == 0:
            continue
        
        # Proportional allocation with at least 1 if bin is non-empty
        n_select = max(1, int(np.round(k * count / total)))
        n_select = min(n_select, remaining_k, count)
        
        if n_select > 0:
            # Select evenly spaced tasks from bin
            indices = np.linspace(0, len(bt) - 1, n_select, dtype=int)
            selected.extend(bt[indices])
            remaining_k -= n_select
    
    return np.array(selected[:k])


def get_canonical_tasks(mat, y, method, k=None, seed=None, task_ids=None):
    """
    Get canonical task selection for a method on the full matrix.
    
    Args:
        mat: Performance matrix
        y: Target scores
        method: Selection method ('mr', 'greedy', 'random', etc.)
        k: Number of tasks (for methods that need it)
        seed: Random seed (for 'random' method)
        task_ids: List of actual task IDs/names (e.g., UUIDs)
    
    Returns dict with:
        - indices: np.array of task indices
        - task_ids_str: comma-separated string of actual task IDs (if task_ids provided)
        - indices_str: comma-separated string of indices (fallback)
    """
    if method == 'mr':
        indices = get_midrange_tasks(mat)
    elif method == 'greedy':
        indices = select_greedy_r2(mat, y, k)
    elif method == 'random':
        indices = select_random(mat.shape[1], k, seed=seed)
    elif method == 'hardest':
        indices = select_hardest(mat, k)
    elif method == 'easiest':
        indices = select_easiest(mat, k)
    elif method == 'stratified':
        indices = select_stratified(mat, k)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    sorted_indices = sorted(indices)
    result = {
        'indices': indices,
        'indices_str': ','.join(map(str, sorted_indices)),
    }
    
    if task_ids is not None:
        selected_ids = [task_ids[i] for i in sorted_indices]
        result['task_ids'] = selected_ids
        result['task_ids_str'] = ','.join(selected_ids)
    
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# TASK SELECTION SIMILARITY
# ═══════════════════════════════════════════════════════════════════════════════

def compute_task_similarity(set_a, set_b):
    """
    Compute similarity metrics between two task sets.
    
    Args:
        set_a: Set/list/array of task IDs (strings or indices)
        set_b: Set/list/array of task IDs
    
    Returns dict with:
        - jaccard: |A ∩ B| / |A ∪ B| (0-1, higher = more similar)
        - overlap_coef: |A ∩ B| / min(|A|, |B|) (0-1, robust to size diff)
        - dice: 2|A ∩ B| / (|A| + |B|) (0-1, F1-like)
        - intersection: count of shared tasks
        - union: count of total unique tasks
        - size_a, size_b: sizes of input sets
        - pct_a_in_b: % of A's tasks that appear in B
        - pct_b_in_a: % of B's tasks that appear in A
    """
    a = set(set_a) if not isinstance(set_a, set) else set_a
    b = set(set_b) if not isinstance(set_b, set) else set_b
    
    intersection = len(a & b)
    union = len(a | b)
    size_a, size_b = len(a), len(b)
    
    return {
        'jaccard': intersection / union if union > 0 else 0.0,
        'overlap_coef': intersection / min(size_a, size_b) if min(size_a, size_b) > 0 else 0.0,
        'dice': 2 * intersection / (size_a + size_b) if (size_a + size_b) > 0 else 0.0,
        'intersection': intersection,
        'union': union,
        'size_a': size_a,
        'size_b': size_b,
        'pct_a_in_b': 100 * intersection / size_a if size_a > 0 else 0.0,
        'pct_b_in_a': 100 * intersection / size_b if size_b > 0 else 0.0,
    }


def parse_task_ids_str(task_ids_str):
    """Parse comma-separated task IDs string back to set."""
    if not task_ids_str or pd.isna(task_ids_str):
        return set()
    return set(task_ids_str.split(','))


def compute_pairwise_similarity(results_df, task_ids_col='task_ids'):
    """
    Compute pairwise task selection similarity from results DataFrame.
    
    Args:
        results_df: DataFrame with 'method' and task_ids_col columns
        task_ids_col: Column name containing comma-separated task IDs
    
    Returns:
        DataFrame with pairwise Jaccard similarities
    """
    methods = results_df[results_df[task_ids_col].notna()]['method'].unique()
    
    # Build task sets per method
    task_sets = {}
    for method in methods:
        row = results_df[results_df['method'] == method].iloc[0]
        task_sets[method] = parse_task_ids_str(row[task_ids_col])
    
    # Compute pairwise similarities
    rows = []
    for m1 in methods:
        for m2 in methods:
            if m1 <= m2:  # Upper triangle only
                sim = compute_task_similarity(task_sets[m1], task_sets[m2])
                rows.append({
                    'method_a': m1,
                    'method_b': m2,
                    **sim
                })
    
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS (always compute all three)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred):
    """
    Compute all three metrics: Spearman's ρ, Kendall's τ, R².
    Returns dict with keys: rho, tau, r2
    """
    valid = ~np.isnan(y_pred) & ~np.isnan(y_true)
    if valid.sum() < 3:
        return {'rho': np.nan, 'tau': np.nan, 'r2': np.nan}
    
    y_t, y_p = y_true[valid], y_pred[valid]
    
    # Spearman's ρ
    rho, _ = spearmanr(y_t, y_p)
    
    # Kendall's τ
    tau, _ = kendalltau(y_t, y_p)
    
    # R²
    ss_res = np.sum((y_t - y_p) ** 2)
    ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    
    return {'rho': rho, 'tau': tau, 'r2': r2}


def predict_with_tasks(mat_train, y_train, mat_test, selected_tasks, alpha=1.0):
    """Fit Ridge on training, predict on test."""
    if len(selected_tasks) == 0:
        return np.full(mat_test.shape[0], np.nan)
    
    X_train = mat_train[:, selected_tasks]
    X_test = mat_test[:, selected_tasks]
    k = len(selected_tasks)
    
    XtX = X_train.T @ X_train + alpha * np.eye(k)
    try:
        beta = np.linalg.solve(XtX, X_train.T @ y_train)
        return (X_test @ beta).flatten()
    except:
        return np.full(mat_test.shape[0], np.nan)


# ═══════════════════════════════════════════════════════════════════════════════
# RANDOM-K EVALUATION (always report best, worst, mean±std)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_random_k(mat, y, k, eval_fn, n_seeds=100):
    """
    Evaluate Random-k with multiple seeds.
    Always returns: best_seed, worst_seed, best_metrics, worst_metrics, mean±std
    
    Paper reports 100 seeds; use n_seeds=100 for final results.
    
    Args:
        mat: Performance matrix
        y: Target scores
        k: Number of tasks to select
        eval_fn: Function that takes (mat, y, selected_tasks) -> metrics dict
        n_seeds: Number of random seeds (default=100 to match paper claims)
    
    Returns:
        dict with all metrics for reporting
    """
    all_results = []
    
    for seed in range(n_seeds):
        selected = select_random(mat.shape[1], k, seed=seed)
        metrics = eval_fn(mat, y, selected)
        metrics['seed'] = seed
        all_results.append(metrics)
    
    # Aggregate by rho (primary ranking metric)
    rhos = [r['rho'] for r in all_results]
    taus = [r['tau'] for r in all_results]
    r2s = [r['r2'] for r in all_results]
    
    valid_rhos = [(i, r) for i, r in enumerate(rhos) if not np.isnan(r)]
    
    if not valid_rhos:
        return {
            'best_seed': np.nan, 'worst_seed': np.nan,
            'best_rho': np.nan, 'worst_rho': np.nan,
            'best_tau': np.nan, 'worst_tau': np.nan,
            'best_r2': np.nan, 'worst_r2': np.nan,
            'rho_mean': np.nan, 'rho_std': np.nan,
            'tau_mean': np.nan, 'tau_std': np.nan,
            'r2_mean': np.nan, 'r2_std': np.nan,
        }
    
    best_idx = max(valid_rhos, key=lambda x: x[1])[0]
    worst_idx = min(valid_rhos, key=lambda x: x[1])[0]
    
    return {
        'best_seed': best_idx,
        'worst_seed': worst_idx,
        'best_rho': rhos[best_idx],
        'worst_rho': rhos[worst_idx],
        'best_tau': taus[best_idx],
        'worst_tau': taus[worst_idx],
        'best_r2': r2s[best_idx],
        'worst_r2': r2s[worst_idx],
        'rho_mean': np.nanmean(rhos),
        'rho_std': np.nanstd(rhos),
        'tau_mean': np.nanmean(taus),
        'tau_std': np.nanstd(taus),
        'r2_mean': np.nanmean(r2s),
        'r2_std': np.nanstd(r2s),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TASK SELECTION DISPATCH
# ═══════════════════════════════════════════════════════════════════════════════

def select_tasks(mat_train, y_train, method, k=None, seed=None):
    """
    Unified task selection dispatch.
    
    Methods:
        'mr' -> Mid-Range
        'greedy-15' -> Greedy-15
        'greedy-20' -> Greedy-20
        'greedy-k' -> Greedy-k (requires k)
        'random-k' -> Random-k (requires k and seed)
        'hardest-k' -> Hardest-k (requires k)
        'easiest-k' -> Easiest-k (requires k)
        'stratified-k' -> Stratified-k (requires k)
        'all' -> All tasks
    """
    method = method.lower()
    
    if method == 'mr':
        return get_midrange_tasks(mat_train)
    elif method == 'greedy-15':
        return select_greedy_r2(mat_train, y_train, 15)
    elif method == 'greedy-20':
        return select_greedy_r2(mat_train, y_train, 20)
    elif method == 'greedy-k':
        return select_greedy_r2(mat_train, y_train, k)
    elif method == 'random-k':
        return select_random(mat_train.shape[1], k, seed=seed)
    elif method == 'hardest-k':
        return select_hardest(mat_train, k)
    elif method == 'easiest-k':
        return select_easiest(mat_train, k)
    elif method == 'stratified-k':
        return select_stratified(mat_train, k)
    elif method == 'all':
        return np.arange(mat_train.shape[1])
    else:
        raise ValueError(f"Unknown method: {method}")


# ═══════════════════════════════════════════════════════════════════════════════
# METHOD/PROTOCOL TAXONOMY
# ═══════════════════════════════════════════════════════════════════════════════

# Main paper methods (Section 3)
MAIN_METHODS = ['MR', 'Greedy-k', 'Random-k']

# Ablation baselines (Appendix)
# Hardest-k: mechanism baseline showing extreme-difficulty failure
# Easiest-k, Stratified-k: additional difficulty-aware baselines
# Greedy-15, Greedy-20: fixed-k variants (never beat Greedy-k in our experiments)
ABLATION_METHODS = ['Hardest-k', 'Easiest-k', 'Stratified-k', 'Greedy-15', 'Greedy-20']

# All methods for comprehensive code runs
ALL_METHODS = MAIN_METHODS + ABLATION_METHODS

# Evaluation protocols spanning different forms of distribution shift
# Note: ordering is approximate - random-split is not strictly "between" LOAO and LOSO
EVAL_PROTOCOLS = [
    'within-scaffold-loao',  # No shift (greedy's best case)
    'loao',                  # Mixed scaffolds
    'random-split',          # Random 70/30 partition
    'loso',                  # Scaffold shift  
    'temporal',              # Temporal shift
]


# ═══════════════════════════════════════════════════════════════════════════════
# FORMATTING HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def format_metrics(m, include_r2=True):
    """Format metrics dict for display."""
    parts = [f"ρ={m['rho']:.3f}", f"τ={m['tau']:.3f}"]
    if include_r2:
        parts.append(f"R²={m['r2']:.3f}")
    return ', '.join(parts)


def format_random_metrics(r):
    """Format random-k metrics with best/worst and mean±std."""
    lines = [
        f"  Best (seed {r['best_seed']:.0f}): ρ={r['best_rho']:.3f}, τ={r['best_tau']:.3f}, R²={r['best_r2']:.3f}",
        f"  Worst (seed {r['worst_seed']:.0f}): ρ={r['worst_rho']:.3f}, τ={r['worst_tau']:.3f}, R²={r['worst_r2']:.3f}",
        f"  Mean±std: ρ={r['rho_mean']:.3f}±{r['rho_std']:.3f}, τ={r['tau_mean']:.3f}±{r['tau_std']:.3f}",
    ]
    return '\n'.join(lines)
