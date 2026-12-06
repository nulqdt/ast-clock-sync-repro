"""Freeze all algorithms, parameters, 2026 external dates, scenarios, seeds,
and statistical comparison plan BEFORE executing any 2026 external observation.

Creates immutable manifest:
  02_Public_Reproducibility_Package/configs/external_2026_freeze.json
"""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from prepare_development_products import sha
from constructive_observers import METHODS as CONSTRUCTIVE_METHODS, LOCKED_CONFIG as CONSTRUCTIVE_CFG
from external_sota_observers import METHODS as SOTA_METHODS, LOCKED_SOTA_CONFIG


def main():
    prod_rows = list(csv.DictReader((ROOT / 'configs/external_2026_products.csv').open(encoding='utf-8-sig')))
    dates_4h = sorted({r['date'] for r in prod_rows if r['window'] == '4h'})
    dates_24h = sorted({r['date'] for r in prod_rows if r['window'] == '24h'})
    dates_matched = sorted({r['date'] for r in prod_rows if r['window'] == 'matched_4h'})
    assert len(dates_4h) == 20 and len(dates_24h) == 6 and len(dates_matched) == 6

    source_files = [
        'src/constructive_observers.py',
        'src/external_sota_observers.py',
        'src/external_filter_observers.py',
        'src/aerospace_metrics_helper.py',
        'src/product_observations.py',
        'src/dynamic_link_transport.py',
        'src/link_scheduler.py',
        'src/formal_study.py',
        'src/prepare_external_2026_products.py',
        'baseline/实验/src/error_aware_observer.py',
        'baseline/实验/src/network_model.py',
        'baseline/实验/src/numerics.py',
    ]

    freeze = {
        'status': 'FROZEN_BEFORE_2026_EXTERNAL_OUTCOMES',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'dates_4h': dates_4h,
        'dates_24h': dates_24h,
        'dates_matched_gfz': dates_matched,
        'systems': ['gps', 'galileo', 'bds3'],
        'core_scenarios': ['normal', 'clock_jump', 'frequency_010', 'bias_5sigma', 'storm_100'],
        'core_networks': ['T0_geometry', 'T1_cap4', 'T1_cap1', 'T2_cap4', 'T2_cap1'],
        'core_repetitions': 3,
        'randomized_scenarios': ['rand_jump', 'rand_freq', 'rand_compound'],
        'randomized_networks': ['T0_geometry', 'T1_cap4', 'T1_cap1', 'T2_cap4'],
        'randomized_repetitions': 3,
        'long24h_scenarios': ['normal', 'rand_compound'],
        'long24h_networks': ['T0_geometry', 'T1_cap4'],
        'long24h_repetitions': 1,
        'matched_gfz_scenarios': ['normal', 'clock_jump', 'storm_100'],
        'matched_gfz_networks': ['T0_geometry', 'T1_cap4'],
        'matched_gfz_repetitions': 2,
        'oosm_sensitivity_scenarios': ['normal', 'clock_jump', 'storm_100'],
        'oosm_sensitivity_networks': ['T2_cap4', 'T2_cap1'],
        'oosm_sensitivity_repetitions': 1,
        'methods': [
            'fixed', 'robust', 'ea_adts', 'recovery_huber',
            'kalman_q0.001_a0.5', 'student_t_q0.001_a0.5',
            'dkcf', 'rdif',
            'bdsr', 'bdsr_async', 'bdsr_async_plus',
        ],
        'constructive_locked_config': CONSTRUCTIVE_CFG,
        'sota_locked_config': LOCKED_SOTA_CONFIG,
        'edge_filter_locked_config': {
            'kalman': {'process_sd_ns_per_step': 0.001, 'consensus_gain': 0.5},
            'student_t': {'process_sd_ns_per_step': 0.001, 'consensus_gain': 0.5, 'nu': 3.0},
        },
        'statistical_plan': {
            'bootstrap_level': 'hierarchical_date_cluster',
            'independent_date_clusters': 20,
            'bootstrap_resamples': 10000,
            'bootstrap_seed': 2026120301,
            'multiple_comparison_adjustment': 'Holm-Bonferroni',
            'primary_contrasts': [
                {'network': 'T0_geometry', 'scenario': 'normal', 'method': 'bdsr_async_plus', 'comparator': 'ea_adts', 'metric': 'tail_mean_rmse_ns'},
                {'network': 'T0_geometry', 'scenario': 'clock_jump', 'method': 'bdsr', 'comparator': 'robust', 'metric': 'restricted_confirmation_s'},
                {'network': 'T0_geometry', 'scenario': 'storm_100', 'method': 'bdsr_async_plus', 'comparator': 'recovery_huber', 'metric': 'tail_mean_rmse_ns'},
                {'network': 'T0_geometry', 'scenario': 'storm_100', 'method': 'bdsr_async_plus', 'comparator': 'rdif', 'metric': 'post_fault_mean_rmse_ns'},
                {'network': 'T0_geometry', 'scenario': 'rand_compound', 'method': 'bdsr_async_plus', 'comparator': 'dkcf', 'metric': 'tail_mean_rmse_ns'},
                {'network': 'T1_cap4', 'scenario': 'storm_100', 'method': 'bdsr_async_plus', 'comparator': 'student_t_q0.001_a0.5', 'metric': 'tail_mean_rmse_ns'},
                {'network': 'T1_cap1', 'scenario': 'storm_100', 'method': 'bdsr_async_plus', 'comparator': 'bdsr_async', 'metric': 'offline_attained'},
                {'network': 'T2_cap4', 'scenario': 'storm_100', 'method': 'bdsr_async_plus', 'comparator': 'bdsr_async', 'metric': 'offline_attained'},
                {'network': 'T2_cap1', 'scenario': 'clock_jump', 'method': 'bdsr_async_plus', 'comparator': 'bdsr_async', 'metric': 'offline_attained'},
            ],
        },
        'source_sha256': {rel: sha(ROOT / rel) for rel in source_files},
        'products_manifest_sha256': sha(ROOT / 'configs/external_2026_products.csv'),
    }

    out_path = ROOT / 'configs/external_2026_freeze.json'
    out_path.write_text(json.dumps(freeze, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'EXTERNAL_2026_FROZEN dates={len(dates_4h)} methods={len(freeze["methods"])} contrasts={len(freeze["statistical_plan"]["primary_contrasts"])}', flush=True)


if __name__ == '__main__':
    main()
