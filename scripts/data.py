#!/usr/bin/env python3
"""
Data loading utilities.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import re
import logging

logger = logging.getLogger(__name__)


def parse_date_from_name(name):
    """
    Extract date from agent name.
    
    Supports formats:
    - "Name (Month Year)" -> e.g., "GPT-4 (March 2024)"
    - "YYYY-MM-DD" -> ISO format
    - "Major.Minor" -> Version-like, maps to 2020+major, month=minor
    
    Returns datetime or None if unparseable.
    """
    # Format: "Name (Month Year)"
    match = re.search(r'\(([A-Za-z]+)\s+(\d{4})\)', name)
    if match:
        months = {
            'january': 1, 'february': 2, 'march': 3, 'april': 4, 
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12,
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'jun': 6, 
            'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
        }
        month = months.get(match.group(1).lower(), 1)
        return datetime(int(match.group(2)), month, 1)
    
    # Format: "YYYY-MM-DD"
    match = re.search(r'(\d{4})-(\d{2})-(\d{2})', name)
    if match:
        try:
            return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except:
            pass
    
    # Format: "X.Y" version-like (e.g., Claude 3.5)
    match = re.search(r'(\d+)\.(\d+)', name)
    if match:
        major, minor = int(match.group(1)), int(match.group(2))
        # Map to date: 2020 + major, month = minor (clamped)
        return datetime(2020 + major, min(12, max(1, minor)), 1)
    
    return None


def parse_scaffold_from_name(name):
    """Extract scaffold from name like 'Scaffold (Model)'."""
    if '(' in name:
        return name.split('(')[0].strip()
    return name.split()[0] if ' ' in name else name

# Default data directory (workspace root)
DEFAULT_DATA_DIR = Path(__file__).parent.parent.parent.parent


def load_hal_benchmarks(data_dir=None):
    """Load all HAL benchmarks with scaffold and date information."""
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    csv_path = data_dir / 'all_benchmarks_task_heatmap_data.csv'
    
    logger.info(f"Loading HAL benchmarks from {csv_path}")
    hal_df = pd.read_csv(csv_path)
    
    benchmarks = {}
    for bench in sorted(hal_df['benchmark_name'].unique()):
        sub = hal_df[hal_df['benchmark_name'] == bench]
        matrix = sub.pivot_table(index='Agent Name', columns='Task ID', 
                                  values='Success', aggfunc='first')
        matrix = matrix.dropna(axis=1, how='all').fillna(0.0)
        
        mat = matrix.values
        n_agents, n_tasks = mat.shape
        
        if n_agents < 8 or n_tasks < 10:
            logger.debug(f"Skipping {bench}: {n_agents} agents, {n_tasks} tasks (too small)")
            continue
        
        agent_names = list(matrix.index)
        
        # Parse scaffolds and dates from agent names
        scaffolds = [parse_scaffold_from_name(name) for name in agent_names]
        dates = [parse_date_from_name(name) for name in agent_names]
        
        # Count how many dates were successfully parsed
        valid_dates = sum(1 for d in dates if d is not None)
        
        benchmarks[bench] = {
            'mat': mat,
            'y': mat.mean(axis=1),
            'n_agents': n_agents,
            'n_tasks': n_tasks,
            'agent_names': agent_names,
            'scaffolds': pd.Series(scaffolds, index=agent_names),
            'dates': pd.Series(dates, index=agent_names),
            'task_ids': list(matrix.columns),
        }
        logger.debug(f"Loaded {bench}: {n_agents} agents, {n_tasks} tasks, {valid_dates} with dates")
    
    logger.info(f"Loaded {len(benchmarks)} HAL benchmarks")
    return benchmarks


def load_terminalbench(data_dir=None):
    """Load TerminalBench 2.0 with scaffold and date information."""
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    csv_path = data_dir / 'terminal_bench_2_0_tasks.csv'
    
    logger.info(f"Loading TerminalBench from {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Column shift: model->agent name, date->model name, agent_org->date
    def parse_rate(x):
        if isinstance(x, str) and '%' in x:
            return float(x.replace('%', '')) / 100
        try:
            return float(x)
        except:
            return np.nan
    
    df['rate'] = df['resolution_rate'].apply(parse_rate)
    df['full_agent'] = df['model'] + ' - ' + df['date'].astype(str)
    df['scaffold'] = df['model']
    
    pivot = df.pivot_table(index='full_agent', columns='task', values='rate', aggfunc='first')
    pivot = pivot.dropna(axis=1, how='all').fillna(0.0)
    
    agent_names = list(pivot.index)
    agent_scaffolds = df.groupby('full_agent')['scaffold'].first()
    agent_date_strs = df.groupby('full_agent')['agent_org'].first()
    
    # Parse dates from agent_org column (format: YYYY-MM-DD)
    def parse_date(date_str):
        try:
            return datetime.strptime(str(date_str), '%Y-%m-%d')
        except:
            return None
    
    dates = [parse_date(agent_date_strs.get(a, '')) for a in agent_names]
    valid_dates = sum(1 for d in dates if d is not None)
    
    data = {
        'mat': pivot.values,
        'y': pivot.values.mean(axis=1),
        'n_agents': len(pivot),
        'n_tasks': pivot.shape[1],
        'agent_names': agent_names,
        'scaffolds': pd.Series([agent_scaffolds.get(a, 'unknown') for a in agent_names], index=agent_names),
        'dates': pd.Series(dates, index=agent_names),
        'task_ids': list(pivot.columns),  # Consistent key name across all benchmarks
    }
    
    logger.info(f"Loaded TerminalBench: {data['n_agents']} agents, {data['n_tasks']} tasks, {len(set(data['scaffolds']))} scaffolds, {valid_dates} with dates")
    return data


def load_benchmark(name, data_dir=None):
    """Load a single benchmark by name."""
    if name.lower() == 'terminalbench':
        return load_terminalbench(data_dir)
    else:
        benchmarks = load_hal_benchmarks(data_dir)
        if name not in benchmarks:
            available = list(benchmarks.keys())
            raise ValueError(f"Unknown benchmark: {name}. Available: {available}")
        return benchmarks[name]


def list_benchmarks(data_dir=None):
    """List all available benchmark names."""
    benchmarks = load_hal_benchmarks(data_dir)
    return ['terminalbench'] + list(benchmarks.keys())
