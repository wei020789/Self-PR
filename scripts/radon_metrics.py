#!/usr/bin/env python3
"""Compute Radon metrics for code snippets stored in a JSONL file.

Reads each JSON object per line, extracts the code from a configurable field
(default: "completion"), computes radon metrics (MI, CC details, raw metrics),
and writes a JSONL and a CSV summarizing the metrics.
"""
import argparse
import json
import csv
from statistics import mean

from radon.raw import analyze as raw_analyze
from radon.complexity import cc_visit
from radon.metrics import mi_visit


def analyze_code(code: str):
    try:
        mi = mi_visit(code, True)
    except Exception:
        mi = None

    try:
        raw = raw_analyze(code)
        loc = raw.loc
        lloc = raw.lloc
        sloc = raw.sloc
        comments = raw.comments
        multi = raw.multi
        blank = raw.blank
    except Exception:
        loc = lloc = sloc = comments = multi = blank = None

    try:
        cc_blocks = cc_visit(code)
        cc_details = []
        cc_values = []
        for b in cc_blocks:
            cc_values.append(getattr(b, 'complexity', 0))
            cc_details.append({
                'name': getattr(b, 'name', None),
                'complexity': getattr(b, 'complexity', None),
                'lineno': getattr(b, 'lineno', None),
            })
        max_cc = max(cc_values) if cc_values else 0
        avg_cc = mean(cc_values) if cc_values else 0
        num_cc_blocks = len(cc_values)
    except Exception:
        cc_details = []
        max_cc = avg_cc = num_cc_blocks = 0

    return {
        'mi': mi,
        'max_cc': max_cc,
        'avg_cc': avg_cc,
        'num_cc_blocks': num_cc_blocks,
        'cc_details': cc_details,
        'loc': loc,
        'lloc': lloc,
        'sloc': sloc,
        'comments': comments,
        'multi': multi,
        'blank': blank,
    }


def process(input_path, output_jsonl, output_csv, code_field):
    rows_for_csv = []
    with open(input_path, 'r', encoding='utf-8') as inf, open(output_jsonl, 'w', encoding='utf-8') as outf:
        for line in inf:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                # Skip invalid JSON lines
                continue

            code = rec.get(code_field, '')
            metrics = analyze_code(code)

            out_rec = {}
            # preserve task id if available
            if 'task_id' in rec:
                out_rec['task_id'] = rec['task_id']
            out_rec['code'] = code
            out_rec.update(metrics)

            outf.write(json.dumps(out_rec, ensure_ascii=False) + '\n')

            rows_for_csv.append({
                'task_id': out_rec.get('task_id', ''),
                'mi': metrics.get('mi'),
                'max_cc': metrics.get('max_cc'),
                'avg_cc': metrics.get('avg_cc'),
                'num_cc_blocks': metrics.get('num_cc_blocks'),
                'loc': metrics.get('loc'),
                'lloc': metrics.get('lloc'),
                'sloc': metrics.get('sloc'),
                'comments': metrics.get('comments'),
                'blank': metrics.get('blank'),
            })

    # Write CSV
    fieldnames = ['task_id', 'mi', 'max_cc', 'avg_cc', 'num_cc_blocks', 'loc', 'lloc', 'sloc', 'comments', 'blank']
    with open(output_csv, 'w', encoding='utf-8', newline='') as csvf:
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows_for_csv:
            writer.writerow(r)

        # Compute averages for numeric columns and print to console
        numeric_fields = ['mi', 'max_cc', 'avg_cc', 'num_cc_blocks', 'loc', 'lloc', 'sloc', 'comments', 'blank']
        avg_row = {'task_id': 'AVERAGE'}
        for nf in numeric_fields:
            vals = [v[nf] for v in rows_for_csv if v.get(nf) is not None]
            try:
                avg_val = sum(vals) / len(vals) if vals else None
            except Exception:
                avg_val = None
            avg_row[nf] = avg_val

        # Print averages to stdout (not written to CSV)
        import json as _json
        print('Averages:', _json.dumps(avg_row, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description='Compute radon metrics for code in JSONL')
    parser.add_argument('--input', '-i', required=True, help='Input JSONL file with code records')
    parser.add_argument('--code_field', '-f', default='completion', help='Field name that contains the code')
    parser.add_argument('--prefix', '-p', default=None, help='Output filename prefix (without extension). If omitted, uses input basename + _radon')

    args = parser.parse_args()

    # Derive output filenames in the same directory as input
    import os
    input_path = args.input
    basedir = os.path.dirname(os.path.abspath(input_path)) or '.'
    if args.prefix:
        prefix = args.prefix
    else:
        base = os.path.splitext(os.path.basename(input_path))[0]
        prefix = f"{base}_radon"

    output_jsonl = os.path.join(basedir, f'{prefix}.jsonl')
    output_csv = os.path.join(basedir, f'{prefix}.csv')

    process(input_path, output_jsonl, output_csv, args.code_field)


if __name__ == '__main__':
    main()
