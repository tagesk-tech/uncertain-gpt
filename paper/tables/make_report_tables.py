#!/usr/bin/env python3
"""Select compact report tables from the retained, generated result fragments."""
import argparse
from decimal import Decimal, DivisionByZero, InvalidOperation
from pathlib import Path
import tempfile

METHODS = ('BBB', 'Vadam', 'LowR', 'Ens')
SPLITS = ('val', 'test')


def rows(path, columns):
    text = path.read_text()
    _, marker, body = text.partition(r'\midrule')
    body, end, _ = body.partition(r'\bottomrule')
    if not marker or not end:
        raise ValueError(f'{path}: expected a generated booktabs table')
    result = []
    for line in body.splitlines():
        if '&' not in line:
            continue
        cells = [v.strip() for v in line.strip().rstrip('\\').split('&')]
        if len(cells) != columns:
            raise ValueError(f'{path}: expected {columns} columns')
        result.append(cells)
    return result


def indexed(records, indices):
    result = {}
    for row in records:
        key = tuple(row[i] for i in indices)
        if key in result:
            raise ValueError(f'duplicate result row: {key}')
        result[key] = row
    return result


def generate(directory):
    fusion = indexed(rows(directory / 'tab-fusion.tex', 10), (0, 1))
    quality = indexed(rows(directory / 'tab-quality.tex', 6), (0, 1))
    uncertainty = indexed(rows(directory / 'tab-uncertainty.tex', 6), (0, 1))
    spread = rows(directory / 'tab-posterior.tex', 9)
    for method in METHODS:
        if (method, '1') not in fusion:
            raise ValueError(f'missing batch-one result: {method}')
        for split in SPLITS:
            key = (method, split)
            if key not in quality or key not in uncertainty:
                raise ValueError(f'missing quality or uncertainty result: {key}')
            if quality[key][2] != uncertainty[key][2]:
                raise ValueError(f'sample counts disagree: {key}')

    fusion_tex = [r'\begin{table}[t]', r'\centering\small',
                  r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lrrrr}',
                  r'\toprule',
                  r'& \multicolumn{2}{c}{Parameter work (ms)} & \multicolumn{2}{c}{Full step (ms)} \\',
                  r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
                  r'Method & Before & After & Before & After \\', r'\midrule']
    for method in METHODS:
        row = fusion[(method, '1')]
        fusion_tex.append(' & '.join([method, row[2], row[3], row[5], row[6]]) + r' \\')
    fusion_tex += [r'\bottomrule', r'\end{tabular}',
                   r'\caption{Recorded fusion timings at $B=1$, $T=64$. BBB: Bayes by Backprop; LowR: rank-8 low-rank; Ens: one ensemble member. The ensemble code is unchanged between sweeps.}',
                   r'\label{tab:fusion}', r'\end{table}']

    quality_tex = [r'\begin{table}[t]', r'\centering\small',
                   r'\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{llrrrr}',
                   r'\toprule', r'Method & Split & $S$ & NLPD & ECE & $U_{\rm epi}$ \\',
                   r'\midrule']
    for method in METHODS:
        for split in SPLITS:
            row, uq = quality[(method, split)], uncertainty[(method, split)]
            quality_tex.append(' & '.join([method, split, row[2], row[4], row[5], uq[5]]) + r' \\')
    quality_tex += [r'\bottomrule', r'\end{tabular}',
                    r'\caption{Mixture NLPD and epistemic uncertainty are in nats. ECE is dimensionless. Each split contains 16,384 evaluated positions. The $S$ column states the draw count; ensemble draws are trained members.}',
                    r'\label{tab:quality}', r'\end{table}']

    bbb = fusion[('BBB', '1')]
    values = {'BBBStepBefore': bbb[5], 'BBBStepAfter': bbb[6],
              'BBBRegionBefore': bbb[2], 'BBBRegionAfter': bbb[3],
              'BBBSpeedup': bbb[4]}
    # 10 -> 8 means 20% shorter, not 25%: the unfused time is the denominator.
    try:
        before, after = Decimal(bbb[5]), Decimal(bbb[6])
        values['BBBReduction'] = f'{100 * (before-after) / before:.2f}'
    except (InvalidOperation, DivisionByZero, ValueError):
        values['BBBReduction'] = r'\NA'
    try:
        greatest = max(Decimal(row[4].replace(r'\%', '').strip()) for row in spread)
        values['PosteriorSpread'] = f'{greatest}'+r'\%'
    except (InvalidOperation, DivisionByZero, ValueError):
        values['PosteriorSpread'] = r'\NA'
    macro_tex = ['% Derived from retained generated fragments; do not edit.']
    macro_tex += [rf'\newcommand{{\{key}}}{{{value}}}' for key, value in values.items()]

    outputs = {'report-fusion.tex': fusion_tex, 'report-quality.tex': quality_tex,
               'report-values.tex': macro_tex}
    for name, lines in outputs.items():
        (directory / name).write_text('\n'.join(lines)+'\n')


def selftest():
    # A manufactured public-output contract: all methods and both splits survive,
    # the 10->8 timing reduction is 20%, and each metric keeps its correct column.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)

        def fragment(name, data):
            lines = [r'\midrule'] + [' & '.join(r)+r' \\' for r in data] + [r'\bottomrule']
            (directory/name).write_text('\n'.join(lines))

        f = [[m,'1','4','2','2.00','10','8','40','25','0.625'] for m in METHODS]
        q = [[m,s,'7','9.9999','1.2345','0.0123'] for m in METHODS for s in SPLITS]
        u = [[m,s,'7','1.5','1.4','0.1000'] for m in METHODS for s in SPLITS]
        fragment('tab-fusion.tex', f)
        fragment('tab-quality.tex', q)
        fragment('tab-uncertainty.tex', u)
        fragment('tab-posterior.tex', [['BBB','1--2','4','4.1',r'2.5\%','10','5','1','1']])
        generate(directory)
        text = (directory/'report-quality.tex').read_text()
        for method in METHODS:
            for split in SPLITS:
                assert f'{method} & {split} & 7 & 1.2345 & 0.0123 & 0.1000' in text
        values = (directory/'report-values.tex').read_text()
        assert r'\newcommand{\BBBReduction}{20.00}' in values
        assert r'\newcommand{\PosteriorSpread}{2.5\%}' in values

        q[0][4] = r'\NA'
        fragment('tab-quality.tex', q)
        generate(directory)
        assert r'BBB & val & 7 & \NA & 0.0123 & 0.1000' in (directory/'report-quality.tex').read_text()

        for broken in (u + [u[0]], [[*u[0][:2], '8', *u[0][3:]], *u[1:]], u[:-1]):
            fragment('tab-uncertainty.tex', broken)
            try:
                generate(directory)
            except ValueError:
                pass
            else:
                raise AssertionError('duplicate, mismatched-S, or missing-split evidence accepted')
        print('compact report generator selftest: passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        generate(Path(__file__).resolve().parent / 'generated')
        print('compact report tables generated from retained fragments')
