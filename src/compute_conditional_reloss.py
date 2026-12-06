"""Secondary analysis of frozen 2026 core summary metrics: conditional re-loss among attained runs.

Reads only the frozen summary table `results_summary/external_2026_core_summary.csv` and
computes the integer re-loss count and conditional re-loss rate restricted to attained runs
(undefined / NaN when attained_count == 0). Writes `results_summary/external_2026_conditional_reloss.csv`.
"""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from pathlib import Path
import numpy as np
import pandas as pd


PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_CSV = PKG_ROOT / 'results_summary' / 'external_2026_core_summary.csv'
OUT_CSV = PKG_ROOT / 'results_summary' / 'external_2026_conditional_reloss.csv'


def compute_conditional_reloss(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['network', 'scenario', 'method', 'records', 'attained_count', 'attained_pct', 're_loss_pct']].copy()
    raw_count = out['records'].astype(float) * out['re_loss_pct'].astype(float) / 100.0
    int_count = np.rint(raw_count).astype(int)
    max_round_err = float(np.max(np.abs(raw_count - int_count)))
    if max_round_err > 1e-6:
        raise ValueError(f'Non-integer re-loss count implied by summary table (max diff {max_round_err:.3e})')

    out['re_loss_count'] = int_count
    out['unconditional_re_loss_pct'] = out['re_loss_pct'].astype(float)
    cond = np.where(
        out['attained_count'].astype(int) > 0,
        100.0 * int_count.astype(float) / out['attained_count'].astype(float),
        np.nan,
    )
    out['conditional_re_loss_pct'] = cond
    out['max_round_err'] = max_round_err
    return out[
        [
            'network',
            'scenario',
            'method',
            'records',
            'attained_count',
            'attained_pct',
            're_loss_count',
            'unconditional_re_loss_pct',
            'conditional_re_loss_pct',
        ]
    ]


def main() -> None:
    df = pd.read_csv(SRC_CSV)
    res = compute_conditional_reloss(df)
    res.to_csv(OUT_CSV, index=False)
    undef_rows = int(res['conditional_re_loss_pct'].isna().sum())
    print(
        f'CONDITIONAL_RELOSS_COMPUTED rows={len(res)} undefined_rows={undef_rows} out={OUT_CSV}',
        flush=True,
    )


if __name__ == '__main__':
    main()
