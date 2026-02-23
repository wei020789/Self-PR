#!/usr/bin/env python3
"""Shared helpers for running external quality tools (Bandit, Pylint).

This module provides small helpers that extract code snippets from a JSONL,
write them to a temporary directory, invoke the external CLI tools, and
produce compact JSON/CSV summaries. It is designed to be imported by
`radon_batch.py` by file path to avoid package import issues.
"""
import os
import json
import csv
import tempfile
import shutil
import subprocess
from pathlib import Path
import re


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def run_bandit_for_jsonl(input_path, bandit_out_dir, label, code_field='completion'):
    ensure_dir(bandit_out_dir)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        count = 0
        with open(input_path, 'r', encoding='utf-8') as inf:
            for i, line in enumerate(inf):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                code = rec.get(code_field, '')
                filename = rec.get('task_id') or f'{label}_{i}'
                safe_name = ''.join(c if c.isalnum() or c in '._-' else '_' for c in filename)
                py_path = td_path / f'{safe_name}.py'
                with open(py_path, 'w', encoding='utf-8') as pf:
                    pf.write(code or '\n')
                count += 1

        if count == 0:
            return {'total': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0}

        if shutil.which('bandit') is None:
            raise RuntimeError('bandit CLI not found in PATH')

        out_json = os.path.join(bandit_out_dir, f'{label}_bandit.json')
        cmd = ['bandit', '-r', str(td_path), '-f', 'json', '-o', out_json]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode not in (0, 1):
            raise RuntimeError(f'bandit failed: {proc.stderr}')

        with open(out_json, 'r', encoding='utf-8') as bj:
            bjobj = json.load(bj)

        results = bjobj.get('results', [])
        total = len(results)
        counts = {'HIGH': 0, 'MEDIUM': 0, 'LOW': 0}
        for r in results:
            sev = (r.get('issue_severity') or '').upper()
            if sev in counts:
                counts[sev] += 1

        out_csv = os.path.join(bandit_out_dir, f'{label}_bandit_summary.csv')
        with open(out_csv, 'w', encoding='utf-8', newline='') as cf:
            writer = csv.DictWriter(cf, fieldnames=['label', 'total', 'HIGH', 'MEDIUM', 'LOW'])
            writer.writeheader()
            writer.writerow({'label': label, 'total': total, **counts})

        return {'total': total, **counts}


def run_pylint_for_jsonl(input_path, pylint_out_dir, label, code_field='completion'):
    ensure_dir(pylint_out_dir)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        py_files = []
        with open(input_path, 'r', encoding='utf-8') as inf:
            for i, line in enumerate(inf):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                code = rec.get(code_field, '')
                filename = rec.get('task_id') or f'{label}_{i}'
                safe_name = ''.join(c if c.isalnum() or c in '._-' else '_' for c in filename)
                py_path = td_path / f'{safe_name}.py'
                with open(py_path, 'w', encoding='utf-8') as pf:
                    pf.write(code or '\n')
                py_files.append(str(py_path))

        if not py_files:
            out_csv = os.path.join(pylint_out_dir, f'{label}_pylint_summary.csv')
            with open(out_csv, 'w', encoding='utf-8', newline='') as cf:
                writer = csv.DictWriter(cf, fieldnames=['label', 'score', 'total', 'error', 'warning', 'refactor', 'convention'])
                writer.writeheader()
                writer.writerow({'label': label, 'score': '', 'total': 0, 'error': 0, 'warning': 0, 'refactor': 0, 'convention': 0})
            return {'score': None, 'total': 0, 'error': 0, 'warning': 0, 'refactor': 0, 'convention': 0}

        if shutil.which('pylint') is None:
            raise RuntimeError('pylint CLI not found in PATH')

        out_json = os.path.join(pylint_out_dir, f'{label}_pylint.json')

        cmd = ['pylint', '-f', 'json'] + py_files
        proc = subprocess.run(cmd, capture_output=True, text=True)

        raw = proc.stdout.strip() or proc.stderr.strip()
        try:
            msgs = json.loads(raw) if raw else []
        except Exception:
            msgs = []

        try:
            with open(out_json, 'w', encoding='utf-8') as oj:
                oj.write(raw if raw else '[]')
        except Exception:
            pass

        counts = {'error': 0, 'warning': 0, 'refactor': 0, 'convention': 0}
        for m in msgs:
            typ = (m.get('type') or '').lower()
            if typ in counts:
                counts[typ] += 1

        total = sum(counts.values())

        score = None
        cmd2 = ['pylint'] + py_files
        proc2 = subprocess.run(cmd2, capture_output=True, text=True)
        out2 = (proc2.stdout or '') + '\n' + (proc2.stderr or '')
        m = re.search(r"rated at\s+([-+]?\d+\.\d+)/10", out2)
        if m:
            try:
                score = float(m.group(1))
            except Exception:
                score = None

        out_csv = os.path.join(pylint_out_dir, f'{label}_pylint_summary.csv')
        with open(out_csv, 'w', encoding='utf-8', newline='') as cf:
            writer = csv.DictWriter(cf, fieldnames=['label', 'score', 'total', 'error', 'warning', 'refactor', 'convention'])
            writer.writeheader()
            writer.writerow({'label': label, 'score': score or '', 'total': total, **counts})

        return {'score': score, 'total': total, **counts}
