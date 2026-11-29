"""Generic summaries of paired small-sample comparisons."""
import numpy as np
import pandas as pd
from .intervals import wilson_interval as wilson

def summarize_efficiency(frame, *, repetitions=2000, seed=2026112603):
    """Paired repeat-block summaries conditional on the supplied fixed data.

    Expects application/input/channel/probability/family/n/repeat identifiers
    and the diagnostic columns emitted by the independent efficiency study.
    Pointwise intervals are descriptive, with no multiplicity correction.

    Parameters
    ----------
    frame : DataFrame
        Repeat-level efficiency records with application/input/channel/probability/family/n/repeat identifiers and diagnostic columns.
    repetitions : int
        Number of bootstrap replications; minimum is operation-specific.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.

    Returns
    -------
    tuple of DataFrames
        Aggregate summaries and condition-level summaries.
    """
    rows=[]; condition_rows=[]
    for columns,g in frame.groupby(['application','input','channel','probability','family','n']):
        row=dict(zip(['application','input','channel','probability','family','n'],columns))
        for baseline in ('empirical','kde'):
            count=int(g['beats_'+baseline].sum()); lo,hi=wilson(count,len(g))
            row.update({f'win_{baseline}':count/len(g),f'win_{baseline}_lower':lo,f'win_{baseline}_upper':hi})
        row.update(relative_w1_median=g.relative_w1.median(),coverage95=g.coverage95.mean(),coverage99=g.coverage99.mean(),
                   fallbacks=int(g.fallback.sum()),failures=int(g.failed.sum()),attempts=len(g))
        condition_rows.append(row)
    for columns,g in frame.groupby(['application','channel','family','n']):
        row=dict(zip(['application','channel','family','n'],columns))
        grouped=g.groupby('repeat')
        rng=np.random.default_rng(seed)
        selections=rng.integers(0,len(grouped),size=(repetitions,len(grouped)))
        for baseline in ('empirical','kde'):
            shares=grouped['beats_'+baseline].mean().sort_index().to_numpy()
            lo,hi=np.quantile(shares[selections].mean(axis=1),[.025,.975])
            row.update({f'win_{baseline}':float(shares.mean()),f'win_{baseline}_lower':float(lo),f'win_{baseline}_upper':float(hi),
                        f'tie_{baseline}':g['ties_'+baseline].mean()})
        genuine=g.kind.isin(['parametric','extended_parametric'])
        row.update(relative_w1_median=g.relative_w1.median(),w1_mean=g.w1.mean(),coverage95=g.coverage95.mean(),coverage99=g.coverage99.mean(),
            fallbacks=int(g.fallback.sum()),failures=int(g.failed.sum()),attempts=len(g),
            genuine_parametric_fits=int(genuine.sum()),genuine_wins_kde=int((genuine&g.beats_kde).sum()),
            zero_empirical_denominators=int(g.zero_empirical_denominator.sum()))
        row['supported_vs_empirical']=bool(row['relative_w1_median']<1 and row['win_empirical_lower']>.5)
        rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(condition_rows)
