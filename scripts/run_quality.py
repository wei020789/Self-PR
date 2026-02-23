#!/usr/bin/env python3
"""Batch-run radon analysis on multiple JSONL files and print aggregated table.

Reads a set of JSONL files from `quality_analysis/`, runs radon metrics on the `completion`
field of each record, writes per-file outputs to `quality_analysis/radon/` as JSONL and CSV,
and prints a markdown table with averaged metrics for quick comparison.
"""
import os
import json
import csv
from statistics import mean
import importlib.util

# Load analyze_code from scripts/radon_metrics.py by file path to avoid import issues
_this_dir = os.path.dirname(__file__)
_radon_metrics_path = os.path.join(_this_dir, 'radon_metrics.py')
spec = importlib.util.spec_from_file_location('radon_metrics', _radon_metrics_path)
radon_metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(radon_metrics)
analyze_code = radon_metrics.analyze_code
import subprocess
import tempfile
import shutil
from pathlib import Path
import re


INPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'quality_analysis')
INPUT_DIR = os.path.abspath(INPUT_DIR)
RADON_DIR = os.path.join(INPUT_DIR, 'radon')

FILES = {
    'Human.jsonl': 'Human',
    'gpt-4o-mini-baseline.jsonl': 'Baseline',
    'gpt-4o-mini-self-PR.jsonl': 'Self-PR',
}

NUMERIC_FIELDS = ['mi', 'max_cc', 'avg_cc', 'num_cc_blocks', 'loc', 'lloc', 'sloc', 'comments', 'blank']


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def analyze_file(input_path, out_jsonl, out_csv, code_field='completion'):
    rows = []
    with open(input_path, 'r', encoding='utf-8') as inf, open(out_jsonl, 'w', encoding='utf-8') as oj:
        for line in inf:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue

            code = rec.get(code_field, '')
            metrics = analyze_code(code)

            out_rec = {}
            if 'task_id' in rec:
                out_rec['task_id'] = rec['task_id']
            out_rec.update(metrics)
            out_rec['code'] = code

            oj.write(json.dumps(out_rec, ensure_ascii=False) + '\n')

            rows.append({
                'task_id': out_rec.get('task_id', ''),
                **{k: out_rec.get(k) for k in NUMERIC_FIELDS}
            })

    # write csv
    fieldnames = ['task_id'] + NUMERIC_FIELDS
    with open(out_csv, 'w', encoding='utf-8', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # compute averages
    avg = {}
    for nf in NUMERIC_FIELDS:
        vals = [r[nf] for r in rows if r.get(nf) is not None]
        try:
            avg[nf] = mean(vals) if vals else None
        except Exception:
            avg[nf] = None

    return avg


# Load shared quality tool helpers (bandit/pylint) from file path
_quality_tools_path = os.path.join(_this_dir, 'quality_tools.py')
spec2 = importlib.util.spec_from_file_location('quality_tools', _quality_tools_path)
quality_tools = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(quality_tools)
ensure_dir = quality_tools.ensure_dir
run_bandit_for_jsonl = quality_tools.run_bandit_for_jsonl
run_pylint_for_jsonl = quality_tools.run_pylint_for_jsonl


def main():
    ensure_dir(RADON_DIR)

    # Prepare bandit output dir
    BANDIT_DIR = os.path.join(INPUT_DIR, 'bandit')
    ensure_dir(BANDIT_DIR)
    # Prepare pylint output dir
    PYLINT_DIR = os.path.join(INPUT_DIR, 'pylint')
    ensure_dir(PYLINT_DIR)

    results = {}
    bandit_results = {}
    pylint_results = {}
    for fname, label in FILES.items():
        input_path = os.path.join(INPUT_DIR, fname)
        if not os.path.exists(input_path):
            print(f"Warning: input file not found: {input_path}")
            continue

        base = os.path.splitext(fname)[0]
        out_jsonl = os.path.join(RADON_DIR, f"{base}_radon.jsonl")
        out_csv = os.path.join(RADON_DIR, f"{base}_radon.csv")

        print(f"Analyzing {fname} -> {os.path.relpath(out_jsonl)} , {os.path.relpath(out_csv)}")
        avg = analyze_file(input_path, out_jsonl, out_csv)
        results[label] = avg

        # Run bandit analysis for this JSONL
        try:
            bavg = run_bandit_for_jsonl(input_path, BANDIT_DIR, label)
            bandit_results[label] = bavg
        except Exception as e:
            print(f"Bandit analysis skipped/failed for {fname}: {e}")

        # Run pylint analysis for this JSONL
        try:
            pavg = run_pylint_for_jsonl(input_path, PYLINT_DIR, label)
            pylint_results[label] = pavg
        except Exception as e:
            print(f"Pylint analysis skipped/failed for {fname}: {e}")


    # Print aggregated ASCII table
    metrics_display = [
        ('mi', 'MI'),
        ('max_cc', 'Max CC'),
        ('avg_cc', 'Avg CC'),
        ('num_cc_blocks', '# CC Blocks'),
        ('loc', 'LOC'),
        ('lloc', 'LLOC'),
        ('sloc', 'SLOC'),
        ('comments', 'Comments'),
        ('blank', 'Blank'),
    ]

    labels = [v for v in FILES.values() if v in results]

    # Build table rows
    header = ['Metric'] + labels
    rows = []
    for key, disp in metrics_display:
        row = [disp]
        for lbl in labels:
            val = results.get(lbl, {}).get(key)
            if val is None:
                cell = ''
            else:
                # Format: two decimals; for very small numbers, use three decimals
                try:
                    if abs(val) < 0.01 and val != 0:
                        cell = f"{val:.3f}"
                    else:
                        cell = f"{val:.2f}"
                except Exception:
                    cell = str(val)
            row.append(cell)
        rows.append(row)

    # compute column widths
    cols = [header] + rows
    col_widths = [0] * len(header)
    for r in cols:
        for i, c in enumerate(r):
            col_widths[i] = max(col_widths[i], len(str(c)))

    # helper to format a row
    def fmt_row(r):
        return '| ' + ' | '.join(str(c).ljust(col_widths[i]) for i, c in enumerate(r)) + ' |'

    # print table
    print('\n' + fmt_row(header))
    # separator
    sep = '| ' + ' | '.join('-' * col_widths[i] for i in range(len(header))) + ' |'
    print(sep)
    for r in rows:
        print(fmt_row(r))

    # Print Bandit comparison table if available
    if bandit_results:
        print('\nBandit results:')
        b_header = ['Metric'] + [lbl for lbl in FILES.values() if lbl in bandit_results]
        b_rows = []
        for metric_key, metric_disp in [('total', 'Total Issues'), ('HIGH', 'HIGH'), ('MEDIUM', 'MEDIUM'), ('LOW', 'LOW')]:
            row = [metric_disp]
            for lbl in [lbl for lbl in FILES.values() if lbl in bandit_results]:
                val = bandit_results[lbl].get(metric_key, '')
                row.append(str(val))
            b_rows.append(row)

        # compute widths
        cols = [b_header] + b_rows
        widths = [0] * len(b_header)
        for r in cols:
            for i, c in enumerate(r):
                widths[i] = max(widths[i], len(str(c)))

        def fmt(r):
            return '| ' + ' | '.join(str(c).ljust(widths[i]) for i, c in enumerate(r)) + ' |'

        print(fmt(b_header))
        print('| ' + ' | '.join('-' * widths[i] for i in range(len(b_header))) + ' |')
        for r in b_rows:
            print(fmt(r))

    # Print Pylint comparison table if available
    if pylint_results:
        print('\nPylint results:')
        p_header = ['Metric'] + [lbl for lbl in FILES.values() if lbl in pylint_results]
        p_rows = []
        for metric_key, metric_disp in [('score', 'Avg Score'), ('total', 'Total Issues'), ('error', 'ERROR'), ('warning', 'WARNING'), ('refactor', 'REFACTOR'), ('convention', 'CONVENTION')]:
            row = [metric_disp]
            for lbl in [lbl for lbl in FILES.values() if lbl in pylint_results]:
                val = pylint_results[lbl].get(metric_key, '')
                if isinstance(val, float):
                    cell = f"{val:.2f}"
                else:
                    cell = str(val)
                row.append(cell)
            p_rows.append(row)

        # compute widths
        cols = [p_header] + p_rows
        widths = [0] * len(p_header)
        for r in cols:
            for i, c in enumerate(r):
                widths[i] = max(widths[i], len(str(c)))

        def fmtp(r):
            return '| ' + ' | '.join(str(c).ljust(widths[i]) for i, c in enumerate(r)) + ' |'

        print(fmtp(p_header))
        print('| ' + ' | '.join('-' * widths[i] for i in range(len(p_header))) + ' |')
        for r in p_rows:
            print(fmtp(r))


if __name__ == '__main__':
    main()
