"""Register the fixed study and freeze it after a full development replay.

Run without options to register; --freeze admits the untouched reserved dates
only after the checks have passed. This file is itself included in the freeze.
"""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,subprocess,sys
import yaml
from formal_study import ROOT,DESIGN,FREEZE,sha,load_design,require_freeze

SOURCES=[
 'src/formal_study.py','src/register_final_study.py','src/prepare_final_products.py',
 'src/run_final_study.py','src/summarize_final_study.py','src/test_formal_study.py',
 'src/prepare_development_products.py','src/product_observations.py',
 'src/dynamic_link_transport.py','src/link_scheduler.py',
 'src/run_dynamic_development.py','src/run_validation_selection.py',
 'src/run_external_baseline_development.py','src/external_filter_observers.py',
 'src/coherence_history_observer.py',
 'baseline/实验/src/error_aware_observer.py','baseline/实验/src/network_model.py',
 'baseline/实验/src/numerics.py']
DEPENDENCIES=[
 'configs/dynamic_development_protocol.json','configs/external_baseline_development.json',
 'configs/coherence_history_development.json','configs/validation_selection_protocol.json',
 'configs/dataset_manifest.csv','results/validation_selection/selection.json',
 'results/validation_selection/verification.json']


def read(relative):return json.loads((ROOT/relative).read_text(encoding='utf-8'))


def register():
    if FREEZE.exists():
        require_freeze();print('FINAL_DESIGN_ALREADY_FROZEN');return
    if DESIGN.exists():
        d=load_design();print('FINAL_DESIGN_ALREADY_REGISTERED',d['reserved_outputs']);return
    split=read('configs/test_split.json');selection=read('results/validation_selection/selection.json')
    evidence=read('results/validation_selection/verification.json')
    assert not split['test_experiments_executed']
    assert selection['complete_numeric_replay_pass'] and selection['status']=='VALIDATION_SELECTION_COMPLETE'
    assert evidence['status']=='PASS' and evidence['outputs']==4860
    for field in ('metrics_sha256','records_sha256'):
        assert evidence[field]==selection[field]
        assert evidence[field]==sha(ROOT/'results/validation_selection'/field.replace('_sha256','.csv'))
    cfg=read('configs/dynamic_development_protocol.json');base=cfg['base_configuration']
    cases={c['name']:c for c in base['scenarios']}
    specifications=[
      ('normal','normal','Nominal product-driven tracking with uniform declared observation precision.'),
      ('heterogeneous_5','heterogeneous_5','Unequal terminal or link precision: known standard-deviation classes in ratio 1:sqrt(5):5.'),
      ('clock_jump','clock_jump','Concurrent timing-state discontinuities on three nodes, testing phase reacquisition.'),
      ('frequency_010','normal','A persistent fractional-frequency step on the first ordered node, testing drift tracking without a phase reset label.'),
      ('bias_5sigma','bias_5sigma','Persistent signed and geometry-dependent link bias, representing unresolved delay calibration over the whole window.'),
      ('node_burst_only','storm_100','Intermittent node-associated degradation of timing observations and conditional packet loss.'),
      ('block_70','block_70','A fixed randomly selected 70% of opportunity edges unavailable during a 30-minute service outage.'),
      ('storm_100','storm_100','Combined phase steps, heterogeneous link precision, persistent bias, node-associated bursts and outages.')]
    scenarios=[]
    for name,parent,hypothesis in specifications:
        definition=deepcopy(cases[parent]);definition['name']=name
        if name=='node_burst_only':
            definition.update(heterogeneous=False,quality_ratio=1.,bias_scale=0.,failure_rate=0.,jump=False,
                              phase_event=False,family='node_correlated_burst')
        if name=='storm_100':definition['family']='mixed_correlated_stress'
        if name=='frequency_010':definition['family']='frequency_step'
        repeats=30 if name=='storm_100' else 10
        definition['runs']=repeats
        scenarios.append(dict(name=name,parent_definition=parent,hypothesis=hypothesis,
            observation_definition=definition,repetitions_per_date_system=repeats,
            frequency_step_ns_per_sample=.1 if name=='frequency_010' else 0.,frequency_node_index=0))
    original=['consensus','fixed','robust','ea_adts','recovery_huber','quality_huber','no_history']
    selected=[{k:r[k] for k in ('method','family','q','alpha')} for r in selection['selected']]
    candidate=['chr','chr_one_round'];methods=original+candidate+[r['method'] for r in selected]
    inputs=len(split['reserved_test'])*3*sum(c['repetitions_per_date_system'] for c in scenarios)
    contrasts=[]
    for method,comparator,scenario,metric in [
      ('recovery_huber','robust','clock_jump','restricted_confirmation_s'),
      ('ea_adts','robust','clock_jump','restricted_confirmation_s'),
      ('ea_adts','robust','storm_100','tail_mean_rmse_ns'),
      ('recovery_huber','robust','storm_100','tail_mean_rmse_ns'),
      ('chr','ea_adts','storm_100','tail_mean_rmse_ns'),
      ('chr','ea_adts','storm_100','not_attained')]:
        contrasts.append(dict(scenario=scenario,network='T0_geometry',method=method,comparator=comparator,metric=metric))
    d=dict(status='REGISTERED_BEFORE_RESERVED_OUTCOMES',registered_utc=datetime.now(timezone.utc).isoformat(),
        reserved_dates=split['reserved_test'],systems=['gps','galileo','bds3'],networks=list(cfg['modes']),
        development_check_date=split['development'][0],scenarios=scenarios,original_controls=original,
        candidate_arms=candidate,selected_external=selected,method_order=methods,
        reserved_input_records=inputs,reserved_outputs=inputs*len(methods)*len(cfg['modes']),
        development_check_inputs=24,development_check_outputs=24*len(methods)*len(cfg['modes']),
        allocation='Ten independent disturbance realizations per ordinary date-system-scenario cell, thirty for mixed stress; fixed before reserved outcomes. No precision-based or result-dependent stopping.',
        units=dict(phase='ns',saved_drift='ns per 30-s step',reference_drift='ns/s',
                   frequency_step_fractional=(.1e-9/30),reference_ns=base['public_protocol']['reference_ns']),
        metrics=dict(physical_threshold_ns=base['metrics']['threshold_ns']*base['public_protocol']['reference_ns'],
            hold_samples=15,confirmation_offset_s=420.,confirmation_horizon_s=7170.,
            evaluation_anchor_s=7200.,disturbance_comparison_window_s=[7200.,10800.],late_window_samples=100,
            nominal_interpretation='The 7200-s anchor is an evaluation convention in scenarios without a timed fault; it is not a physical recovery event.',
            censoring='Use first 15-point interval satisfying the physical threshold. Confirmation is its end, 420 s after onset. Nonattainment is reported separately; capped confirmation equals 7170 s.'),
        statistics=dict(bootstrap_draws=2000,bootstrap_seed=20261117,primary_contrasts=contrasts,
            pairing='Same date, constellation, scenario, repetition and network for each method comparison.',
            interval='Unadjusted marginal 95% paired percentile bootstrap; resample realizations within each of twelve fixed date-system strata and weight strata equally. Conditional Monte Carlo uncertainty, not uncertainty over the orbital population.',
            interpretation='Report full distributions, nonattainment and per-system results. The six intervals do not constitute a simultaneous familywise claim or a universal method ranking.'),
        observation_scope='Reference trajectories are CODE precise estimated products. Relative observations are constructed with declared stress. Node correlation means shared burst volatility and availability, not a common additive electromagnetic signal.',
        node_burst_scope='The isolated node-burst case retains the existing 0.15 conditional blackout probability, but removes the separate 0.3 deletion, phase steps, bias and quality heterogeneity. It isolates the node-associated failure package, not noise alone.',
        design_basis='Retain original physical scales and mechanism stress levels; frequency increment is the existing 0.1 ns/sample prior-study setting. These are controlled test amplitudes, not measured hardware failure magnitudes.',
        online_information='No true state, injected-fault label or future observation enters any observer. Late packets are recorded and excluded from all current-epoch observer updates.',
        candidate_policy='One fixed three-round CHR candidate and its one-round ablation; no variant, parameter or seed may be changed after viewing reserved outcomes.',
        source_sha256={p:sha(ROOT/p) for p in SOURCES},dependency_sha256={p:sha(ROOT/p) for p in DEPENDENCIES})
    assert inputs==1200 and d['reserved_outputs']==66000 and len(methods)==11
    DESIGN.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8')
    print('FINAL_DESIGN_REGISTERED',inputs,'inputs;',d['reserved_outputs'],'outputs')


def freeze():
    if FREEZE.exists():require_freeze();print('FINAL_FREEZE_ALREADY_PRESENT');return
    d=load_design();split=read('configs/test_split.json')
    assert not split['test_experiments_executed']
    assert not list((ROOT/'results/final_study').glob('*.npz'))
    subprocess.run([sys.executable,'-B',str(ROOT/'src/test_formal_study.py')],check=True,cwd=ROOT)
    e=read('results/final_development_check/verification.json')
    assert e['status']=='PASS' and e['scope']=='ALL_REGISTERED_OUTPUTS_RECOMPUTED'
    assert e['role']=='development_check' and e['design_sha256']==sha(DESIGN)
    assert e['input_records']==d['development_check_inputs'] and e['outputs']==d['development_check_outputs']
    for field in ('metrics_sha256','records_sha256'):
        assert e[field]==sha(ROOT/'results/final_development_check'/field.replace('_sha256','.csv'))
    f=dict(status='FROZEN_BEFORE_RESERVED_OUTCOMES',frozen_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=sha(DESIGN),development_check_verified=True,validation_selection_verified=True,
        development_verification_sha256=sha(ROOT/'results/final_development_check/verification.json'),
        reserved_dates=d['reserved_dates'],selected_external=d['selected_external'],
        policy='No outcome-dependent changes to methods, parameters, scenarios, seeds, counts or primary contrasts.')
    FREEZE.write_text(json.dumps(f,indent=2),encoding='utf-8')
    split.update(algorithm_frozen=True,protocol_frozen=True,final_protocol='configs/final_study_design.json',
                 final_freeze='configs/final_study_freeze.json')
    (ROOT/'configs/test_split.json').write_text(json.dumps(split,indent=2),encoding='utf-8')
    path=ROOT/'configs/experiment_registry.yaml';registry=yaml.safe_load(path.read_text(encoding='utf-8'))
    registry.update(status='FROZEN_RESERVED_TEST_NOT_RUN',protocol_note='Final study frozen after validation selection and full development numerical replay.',
                    reserved_test_execution_allowed=True,
                    final_study=dict(design='configs/final_study_design.json',freeze='configs/final_study_freeze.json',
                                     input_records=d['reserved_input_records'],outputs=d['reserved_outputs'],status='NOT_RUN'))
    path.write_text(yaml.safe_dump(registry,allow_unicode=True,sort_keys=False),encoding='utf-8')
    print('FINAL_STUDY_FROZEN',d['reserved_input_records'],d['reserved_outputs'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',action='store_true');args=ap.parse_args()
    freeze() if args.freeze else register()
