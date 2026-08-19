#!/usr/bin/env python
"""
SurgVeo inter-rater reliability.

Two-way random-effects, absolute-agreement, AVERAGE-measures ICC — ICC(2,k), k = 2.
In pingouin this is reported as ICC(A,k). This form is used because the unit of
analysis throughout the manuscript (Table 1, all figures, the CLMM response) is the
mean of the two evaluators per clip, not an individual evaluator's rating.

Unit of analysis (target) = one clip x prompt condition x time point x SPP dimension.
Raters = the two specialty-matched surgeons for that track.

Also reports quadratic-weighted Cohen's kappa, which is appropriate for an ordinal
1-5 scale (unweighted kappa treats 1-vs-5 and 1-vs-2 as equally severe disagreements).

Input: all_ratings_long.csv
"""
import pandas as pd
import pingouin as pg
from sklearn.metrics import cohen_kappa_score

DIMS = ['VPP', 'IOP', 'EFP', 'SIP']
DIM_NAMES = {
    'VPP': 'Visual Perceptual Plausibility',
    'IOP': 'Instrument Operation Plausibility',
    'EFP': 'Environment Feedback Plausibility',
    'SIP': 'Surgical Intent Plausibility',
}
TRACKS = ['Laparoscopic Hysterectomy', 'Endoscopic Pituitary Surgery']
MODELS = ['Veo-3', 'Wan2.2']


def reliability(df, dims):
    """ICC(2,k), ICC(2,1) and quadratic-weighted kappa for one subset."""
    m = df.melt(id_vars=['model', 'clip', 'version', 'time_point', 'rater'],
                value_vars=dims, var_name='dim', value_name='Score')
    m['Sample'] = (m['model'] + '|' + m['clip'] + '|' + m['version'] + '|'
                   + m['time_point'].astype(str) + '|' + m['dim'])

    icc = pg.intraclass_corr(data=m, targets='Sample', raters='rater',
                             ratings='Score', nan_policy='omit')
    ak = icc[icc['Type'] == 'ICC(A,k)'].iloc[0]   # = ICC(2,k)
    a1 = icc[icc['Type'] == 'ICC(A,1)'].iloc[0]   # = ICC(2,1)

    wide = m.pivot(index='Sample', columns='rater', values='Score').dropna()
    kappa = cohen_kappa_score(wide['R1'].astype(int), wide['R2'].astype(int),
                              weights='quadratic')

    return {
        'n_targets': int(ak['df1']) + 1,
        'ICC2k': ak['ICC'], 'ICC2k_lo': ak['CI95'][0], 'ICC2k_hi': ak['CI95'][1],
        'ICC21': a1['ICC'], 'ICC21_lo': a1['CI95'][0], 'ICC21_hi': a1['CI95'][1],
        'F': ak['F'], 'p': ak['pval'], 'kappa_quadratic': kappa,
    }


def main():
    long = pd.read_csv('all_ratings_long.csv')
    rows = []

    # pooled across all four dimensions, both prompt conditions, all time points
    for tr in TRACKS:
        for mo in MODELS:
            sub = long[(long['model'] == mo) & (long['track'] == tr)]
            rows.append({'track': tr, 'model': mo, 'dimension': 'All (pooled)',
                         **reliability(sub, DIMS)})
        rows.append({'track': tr, 'model': 'Both pooled', 'dimension': 'All (pooled)',
                     **reliability(long[long['track'] == tr], DIMS)})

    # per dimension
    for tr in TRACKS:
        for mo in MODELS:
            sub = long[(long['model'] == mo) & (long['track'] == tr)]
            for d in DIMS:
                rows.append({'track': tr, 'model': mo, 'dimension': DIM_NAMES[d],
                             **reliability(sub, [d])})

    out = pd.DataFrame(rows)
    out.to_csv('icc_results.csv', index=False)

    pd.set_option('display.width', 200)
    show = out[['track', 'model', 'dimension', 'n_targets',
                'ICC2k', 'ICC2k_lo', 'ICC2k_hi', 'kappa_quadratic']].round(3)
    print(show.to_string(index=False))


if __name__ == '__main__':
    main()
