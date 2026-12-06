function render_v2_figures(outDir, pngDir)
% Publication-grade vector figure suite for Elsevier Aerospace Science and Technology.
% Standalone public version: reads strictly from files inside this reproducibility package.
% Outputs vector PDFs to outDir (default: <package_root>/figures/Fig1.pdf .. Fig9.pdf)
% and optional 400-DPI PNG / FIG copies when pngDir is provided.

srcDir = fileparts(mfilename('fullpath'));
pubRoot = fileparts(srcDir);
if nargin < 1 || strlength(string(outDir)) == 0
    outDir = fullfile(pubRoot, 'figures');
end
if nargin < 2
    pngDir = "";
end
outDir = char(outDir);
pngDir = char(pngDir);
if ~exist(outDir, 'dir'), mkdir(outDir); end
if ~isempty(pngDir) && ~exist(pngDir, 'dir'), mkdir(pngDir); end

% Okabe-Ito colorblind-safe palette
cBlue   = [0.00 0.45 0.70];
cOrange = [0.84 0.37 0.00];
cGreen  = [0.00 0.62 0.45];
cPurple = [0.55 0.35 0.65];
cRed    = [0.80 0.20 0.15];
cCyan   = [0.25 0.70 0.88];
cDark   = [0.15 0.15 0.15];
cGray   = [0.50 0.50 0.50];

% Load verified data tables strictly from pubRoot
S25_fin  = readtable(fullfile(pubRoot, 'results', 'final_study', 'summary.csv'), 'TextType', 'string');
S25_ext  = readtable(fullfile(pubRoot, 'results', 'extension_study', 'summary.csv'), 'TextType', 'string');
S25_new  = readtable(fullfile(pubRoot, 'results_summary', 'reserved_2025_extended_methods.csv'), 'TextType', 'string');
P_phys   = readtable(fullfile(pubRoot, 'results_summary', 'clock_trajectory_physics_12dates.csv'), 'TextType', 'string');
P_interv = readtable(fullfile(pubRoot, 'results_summary', 'galileo_causal_intervention.csv'), 'TextType', 'string');
P_diag   = readtable(fullfile(pubRoot, 'results', 'dynamic_development', 'galileo_diagnostic_plot.csv'), 'TextType', 'string');

auxDir   = fullfile(pubRoot, 'results_summary');
P2_trace = readtable(fullfile(auxDir, 'phase2_error_trace.csv'), 'TextType', 'string');
P2_thm2  = readtable(fullfile(auxDir, 'phase2_thm2_by_tau.csv'), 'TextType', 'string');
P4_abl   = readtable(fullfile(auxDir, 'bdsr_ablation_dev_val.csv'), 'TextType', 'string');
P4_sens  = readtable(fullfile(auxDir, 'bdsr_sensitivity_dev_val.csv'), 'TextType', 'string');
Sw_res   = readtable(fullfile(auxDir, 'switching_regime_results.csv'), 'TextType', 'string');

E26_core = readtable(fullfile(pubRoot, 'results_summary', 'external_2026_core_summary.csv'), 'TextType', 'string');
E26_date = readtable(fullfile(pubRoot, 'results_summary', 'external_2026_by_date.csv'), 'TextType', 'string');
E26_date.date = string(E26_date.date);
E26_rand = readtable(fullfile(pubRoot, 'results_summary', 'external_2026_random_fault_summary.csv'), 'TextType', 'string');
E26_24h  = readtable(fullfile(pubRoot, 'results_summary', 'external_2026_24h_summary.csv'), 'TextType', 'string');
E26_gfz  = readtable(fullfile(pubRoot, 'results_summary', 'external_2026_matched_gfz_summary.csv'), 'TextType', 'string');
E26_oosm = readtable(fullfile(pubRoot, 'results_summary', 'external_2026_oosm_sensitivity.csv'), 'TextType', 'string');
E26_boot = readtable(fullfile(pubRoot, 'results_summary', 'external_2026_hierarchical_bootstrap_holm.csv'), 'TextType', 'string');
V_cost   = readtable(fullfile(pubRoot, 'results_summary', 'v2_computational_cost.csv'), 'TextType', 'string');

% =========================================================================
% Figure 1: Causal Verification & Mechanism-Guided Switching Architecture
% =========================================================================
f = canvas(19.8, 15.8);
tbox(f, [0.025 0.81 0.30 0.14], {'2025 CODE MGEX Split (12 Dates)', 'Dev (4) -> Val (4) -> Reserved (4)', 'GPS / Galileo / BDS-3; 30 s grid'}, [0.92 0.95 0.99]);
tbox(f, [0.350 0.81 0.30 0.14], {'Frozen Protocol & Baseline Lock', '25 SHA-256 locked baseline files', 'DKCF / RDIF / BDSR locked on Dev+Val'}, [0.93 0.97 0.93]);
tbox(f, [0.675 0.81 0.30 0.14], {'2026 External Validation (20 Dates)', 'Jan-Oct 2026 + 24h + 6-date GFZ', 'Core, Randomized Faults, OOSM'}, [0.99 0.95 0.91]);
tarrow(f, [0.328 0.347], [0.88 0.88]);
tarrow(f, [0.653 0.672], [0.88 0.88]);

tbox(f, [0.04 0.60 0.92 0.13], {'Strict Causal Transport & Shared Observation Interface', ...
    'Geometry -> Link Cap -> Hold/Acquisition -> Fresh-Epoch Delivery (Late Masked)', ...
    'Zero truth, fault labels, or future packets enter any online estimator'}, [0.96 0.96 0.96]);
tarrow(f, [0.50 0.50], [0.805 0.735]);

tbox(f, [0.025 0.31 0.455 0.21], {'Track A: BDSR / BDSR-Async (Finite-Diff)', ...
    '• Drift-scaled C_d & coupled gate g_d (no history)', ...
    '• Precision-weighted spatial quarantine & reset', ...
    '• 3-point secant drift reset at quarantine release', ...
    '• Fresh-epoch peer buffer (W = 8) on gaps'}, [0.93 0.96 0.99]);
tbox(f, [0.520 0.31 0.455 0.21], {'BDSR-Async+: Coordinated Switching', ...
    '• Parallel Track B: Student-t edge filter (q = 0.001)', ...
    '• Coordinated quorum EMA q_bar (deg >= 3)', ...
    '• Track A if k < 30 or q_bar >= 0.50; else Track B', ...
    '• Post-confirmatory 2025: LWW-Bitset & handoff'}, [0.94 0.98 0.94]);
tarrow(f, [0.25 0.25], [0.595 0.525]);
tarrow(f, [0.75 0.75], [0.595 0.525]);

tbox(f, [0.04 0.05 0.92 0.19], {'Analytical & Empirical Evaluation Boundaries', ...
    '• Block-coupled dynamics, Rayleigh recovery, LTV, secant & async bounds', ...
    '• 20-date cluster bootstrap, Holm & 2^20 sign-flip + 2025 switching diagnostics', ...
    '• Comparison vs DKCF, RDIF, Student-t + 24h TDEV + host-PC CPU/RAM budget'}, [0.95 0.95 0.98]);
tarrow(f, [0.25 0.38], [0.305 0.245]);
tarrow(f, [0.75 0.62], [0.305 0.245]);
saveFig(f, outDir, pngDir, 'Fig1');

% =========================================================================
% Figure 2: Reference-Clock Drift-Dipole Mechanism & Intervention
% =========================================================================
f = canvas(19.0, 12.6);
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); hold(ax, 'on');
sysList = ["gps", "bds3", "galileo"];
sysCols = {cBlue, cGreen, cOrange};
sysLabs = {'GPS (pass)', 'BDS-3 (pass)', 'Galileo'};
for s = 1:3
    sub = P_phys(P_phys.system == sysList(s), :);
    if s < 3
        scatter(ax, sub.lpinv_d_rms_0_15_ns, sub.fiedler_d_proj_0_60, 38, sysCols{s}, 'filled', 'DisplayName', sysLabs{s});
    else
        passG = sub(sub.omco_fail == "False", :);
        failG = sub(sub.omco_fail == "True", :);
        scatter(ax, passG.lpinv_d_rms_0_15_ns, passG.fiedler_d_proj_0_60, 46, cOrange, 'o', 'LineWidth', 1.3, 'DisplayName', 'Galileo (pass)');
        scatter(ax, failG.lpinv_d_rms_0_15_ns, failG.fiedler_d_proj_0_60, 58, cRed, '^', 'filled', 'DisplayName', 'Galileo (OMCO fail)');
    end
end
styleAx(ax);
xlabel(ax, 'L^+ d_{0:15} dipole RMS (ns)');
ylabel(ax, 'Early Fiedler drift projection');
title(ax, '(a) Reference-clock dipole regimes (12 dates)');
legend(ax, 'Location', 'northwest', 'FontSize', 7, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
dEa = P_diag(P_diag.day == 20250710 & P_diag.method == "ea_adts", :);
dRob = P_diag(P_diag.day == 20250710 & P_diag.method == "robust", :);
plot(ax, dEa.time_s / 3600, abs(dEa.phase_error_ns) + 1e-3, '-', 'Color', cRed, 'LineWidth', 1.3, 'DisplayName', 'Full OMCO (coupled)');
plot(ax, dRob.time_s / 3600, abs(dRob.phase_error_ns) + 1e-3, '--', 'Color', cOrange, 'LineWidth', 1.2, 'DisplayName', 'Huber-only');
set(ax, 'YScale', 'log'); styleAx(ax); xlabel(ax, 'Window time (h)'); ylabel(ax, 'Phase error |e| (ns)');
title(ax, '(b) Nominal Galileo E14/E11 collapse');
legend(ax, 'Location', 'northwest', 'FontSize', 7, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
means = zeros(1, 4);
s1 = P_interv(P_interv.date_role == "failing_reserved" & P_interv.intervention == "baseline", :);
s2 = P_interv(P_interv.date_role == "failing_reserved" & P_interv.intervention == "neutralize_E14_E11", :);
s3 = P_interv(P_interv.date_role == "passing_reserved" & P_interv.intervention == "baseline", :);
s4 = P_interv(P_interv.date_role == "passing_reserved" & P_interv.intervention == "inject_dipole_on_normal_pair", :);
sets4 = {s1, s2, s3, s4};
bCols = [cRed; cGreen; cBlue; cOrange];
for k = 1:4
    means(k) = mean(sets4{k}.omco_tail_mean_ns);
    bar(ax, k, max(means(k), 0.01), 0.58, 'FaceColor', bCols(k, :), 'EdgeColor', 'none');
    text(ax, k, means(k) * 1.4, sprintf('%.2f ns', means(k)), 'HorizontalAlignment', 'center', 'FontSize', 7);
end
set(ax, 'YScale', 'log', 'XTick', 1:4, 'XTickLabel', {'Fail (Orig)', 'Neutralize', 'Pass (Orig)', 'Inject'});
ylim(ax, [0.01 120]); styleAx(ax); xtickangle(ax, 22); set(ax, 'FontSize', 7.5);
ylabel(ax, 'Full OMCO tail RMSE (ns)');
title(ax, '(c) E14/E11 intervention (132 runs)');
saveFig(f, outDir, pngDir, 'Fig2');

% =========================================================================
% Figure 3: Analytical Verification (Actual BDSR & BDSR-Async Bounds)
% =========================================================================
f = canvas(19.0, 9.6);
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); hold(ax, 'on');
plot(ax, P2_trace.time_s / 3600, P2_trace.ea_phase_rmse_ns, '-', 'Color', cRed, 'LineWidth', 1.2, 'DisplayName', 'Full OMCO');
plot(ax, P2_trace.time_s / 3600, P2_trace.bdsr_phase_rmse_ns, '-', 'Color', cBlue, 'LineWidth', 1.3, 'DisplayName', 'BDSR');
xline(ax, 2.0, ':', 'Color', cDark, 'LineWidth', 1.0, 'HandleVisibility', 'off');
set(ax, 'YScale', 'log'); styleAx(ax);
xlabel(ax, 'Window time (h)'); ylabel(ax, 'Phase error RMSE (ns)');
title(ax, '(a) Post-jump phase contraction');
legend(ax, 'Location', 'northwest', 'FontSize', 7, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
plot(ax, P2_trace.time_s / 3600, P2_trace.ea_drift_rmse_ps_s, '-', 'Color', cRed, 'LineWidth', 1.2, 'DisplayName', 'Full OMCO');
plot(ax, P2_trace.time_s / 3600, P2_trace.bdsr_drift_rmse_ps_s, '-', 'Color', cBlue, 'LineWidth', 1.3, 'DisplayName', 'BDSR (joint reset)');
xline(ax, 2.0, ':', 'Color', cDark, 'LineWidth', 1.0, 'HandleVisibility', 'off');
set(ax, 'YScale', 'log'); styleAx(ax);
xlabel(ax, 'Window time (h)'); ylabel(ax, 'Drift error RMSE (ps/s)');
title(ax, '(b) Drift contraction & joint reset');
legend(ax, 'Location', 'northwest', 'FontSize', 7.2, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
plot(ax, P2_thm2.tau, P2_thm2.emp_mean_ns, '-o', 'Color', cBlue, 'LineWidth', 1.3, 'MarkerSize', 4.5, 'DisplayName', 'Algo mean error');
plot(ax, P2_thm2.tau, P2_thm2.bnd_mean_ns, '--s', 'Color', cOrange, 'LineWidth', 1.2, 'MarkerSize', 4.5, 'DisplayName', 'Thm. 2 bound (mean)');
plot(ax, P2_thm2.tau, P2_thm2.emp_q95_ns, '-^', 'Color', cGreen, 'LineWidth', 1.2, 'MarkerSize', 4.5, 'DisplayName', 'Algo q95 error');
plot(ax, P2_thm2.tau, P2_thm2.bnd_q95_ns, ':d', 'Color', cRed, 'LineWidth', 1.3, 'MarkerSize', 4.5, 'DisplayName', 'Thm. 2 bound (q95)');
for ti = 1:height(P2_thm2)
    tauVal = P2_thm2.tau(ti);
    cntVal = round(P2_thm2.count(ti));
    multY = 1.24;
    if mod(ti, 2) == 1, multY = 1.82; end
    yPos = max(P2_thm2.bnd_q95_ns(ti), P2_thm2.bnd_mean_ns(ti)) * multY;
    if tauVal == 8
        text(ax, tauVal - 0.18, 2.85, 'n=1*', 'HorizontalAlignment', 'center', 'FontSize', 6.8, 'FontWeight', 'bold', 'Color', cRed);
    else
        text(ax, tauVal, yPos, sprintf('n=%d', cntVal), 'HorizontalAlignment', 'center', 'FontSize', 6.6, 'Color', cDark);
    end
end
text(ax, 0.05, 2.20, '*\tau=8: n=1 (non-rep.)', 'HorizontalAlignment', 'left', 'FontSize', 6.6, 'Color', cRed);
set(ax, 'YScale', 'log', 'XTick', min(P2_thm2.tau):max(P2_thm2.tau));
styleAx(ax); ylim(ax, [0.09 220]); xlim(ax, [min(P2_thm2.tau)-0.45 max(P2_thm2.tau)+0.45]);
xlabel(ax, 'Buffer age \tau (30 s epochs)'); ylabel(ax, 'Propagation error (ns)');
title(ax, sprintf('(c) BDSR-Async Thm. 2 (0/%d viol.)', round(sum(P2_thm2.count))), 'FontSize', 8.5);
legend(ax, 'Location', 'southwest', 'FontSize', 7.0, 'Box', 'off');
saveFig(f, outDir, pngDir, 'Fig3');

% =========================================================================
% Figure 4: 2025 Reserved-Set Multi-Objective & All-Method Comparison
% =========================================================================
mOrder = ["fixed","robust","recovery_huber","ea_adts","kalman_q0.001_a0.5","student_t_q0.001_a0.5","dkcf","rdif","bdsr","bdsr_async","bdsr_async_plus"];
mLabs  = {'Uniform','Huber','Rec.+Huber','Full OMCO','Gaussian','Student-t','DKCF','RDIF','BDSR','BDSR-A','BDSR-A+'};
S25_all = merge25Tables(S25_fin, S25_ext, S25_new);

f = canvas(19.6, 16.0);
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) Multi-objective trade-off: T0 jump confirmation (s) vs T0 storm_100 tail RMSE (ns)
ax = nexttile(tl); hold(ax, 'on');
confJ = getMetricVec(S25_all, "T0_geometry", "clock_jump", mOrder, 'restricted_confirmation_s');
strmE = getMetricVec(S25_all, "T0_geometry", "storm_100", mOrder, 'tail_mean_ns');
pCols = {cGray, [0.4 0.4 0.4], cCyan, cRed, [0.6 0.4 0.2], cOrange, cPurple, [0.0 0.55 0.55], cBlue, [0 0.35 0.6], cGreen};
for ii = 1:numel(mOrder)
    scatter(ax, confJ(ii), strmE(ii), 50, pCols{ii}, 'filled');
end
% Non-overlapping manual offsets for multi-objective readability
pDx = [1.05 1.04 -180 0.90 0.88 1.05 0.88 1.04 -120 1.05 1.05];
pDy = [0.85 1.12 1.15 0.72 0.80 1.10 0.82 0.90 0.80 1.18 1.00];
% Use explicit non-overlapping coordinates with thin leader lines for dense cluster
lblIdx = [1 2 3 4 5 6 7 8 9 11];
posX = [740 1030 580 1490 1750 1050 1630 1050 475 585];
posY = [0.145 0.215 0.345 7.20 0.175 0.420 0.100 0.068 0.088 0.195];
for ii = 1:numel(lblIdx)
    k = lblIdx(ii);
    txt = mLabs{k}; if k == 11, txt = 'BDSR-A / A+'; end
    if ismember(k, [1 9 11])
        plot(ax, [confJ(k) posX(ii)], [strmE(k) posY(ii)], '-', 'Color', cGray, 'LineWidth', 0.6);
    end
    text(ax, posX(ii), posY(ii), txt, 'FontSize', 7.0);
end
set(ax, 'YScale', 'log'); styleAx(ax); xlim(ax, [420 2200]); ylim(ax, [0.05 16]);
xlabel(ax, 'T0 step-jump confirmation (s)'); ylabel(ax, 'T0 mixed-stress tail RMSE (ns)');
title(ax, '(a) 2025 recovery speed vs mixed-stress precision');

% (b) T0 storm_100 tail RMSE bars
ax = nexttile(tl); hold(ax, 'on');
vals = getMetricVec(S25_all, "T0_geometry", "storm_100", mOrder, 'tail_mean_ns');
bar(ax, 1:numel(mOrder), vals, 0.58, 'FaceColor', cOrange, 'EdgeColor', 'none');
set(ax, 'YScale', 'log', 'XTick', 1:numel(mOrder), 'XTickLabel', mLabs, 'FontSize', 7.4); styleAx(ax); xtickangle(ax, 42); ylim(ax, [0.05 18]);
ylabel(ax, 'Late-window RMSE (ns)'); title(ax, '(b) T0 mixed-stress tail RMSE (n=360)');

% (c) Heatmap across 8 scenarios under T0
ax = nexttile(tl);
sc8 = ["normal","heterogeneous_5","clock_jump","frequency_010","bias_5sigma","node_burst_only","block_70","storm_100"];
sc8Lab = {'Normal','Het-5','Step','Freq','Bias-5s','Burst','Blk-70%','Mixed'};
Z = zeros(numel(mOrder), numel(sc8));
for ii = 1:numel(mOrder)
    for jj = 1:numel(sc8)
        v = getMetricVec(S25_all, "T0_geometry", sc8(jj), mOrder(ii), 'tail_mean_ns');
        Z(ii, jj) = v(1);
    end
end
imagesc(ax, log10(max(Z, 0.01))); clim(ax, [-1.8 1.5]); colormap(ax, flipud(gray(256)));
set(ax, 'XTick', 1:8, 'XTickLabel', sc8Lab, 'YTick', 1:numel(mOrder), 'YTickLabel', mLabs, 'FontSize', 7, 'TickLength', [0 0]);
xtickangle(ax, 35);
for ii = 1:numel(mOrder)
    for jj = 1:numel(sc8)
        clr = 'k'; if log10(max(Z(ii, jj), 0.01)) > 0.1, clr = 'w'; end
        text(ax, jj, ii, sprintf('%.2f', Z(ii, jj)), 'HorizontalAlignment', 'center', 'FontSize', 6.8, 'Color', clr);
    end
end
title(ax, '(c) T0 late-window RMSE (ns) across 8 scenarios');

% (d) T1/4 storm_100 attainment (%)
ax = nexttile(tl); hold(ax, 'on');
att4 = getMetricVec(S25_all, "T1_cap4", "storm_100", mOrder, 'attained_pct');
bar(ax, 1:numel(mOrder), att4, 0.58, 'FaceColor', cGreen, 'EdgeColor', 'none');
set(ax, 'XTick', 1:numel(mOrder), 'XTickLabel', mLabs, 'FontSize', 7.4); styleAx(ax); xtickangle(ax, 42); ylim(ax, [0 108]);
ylabel(ax, 'Sustained attainment (%)'); title(ax, '(d) T1/4 mixed-stress attainment (%)');
saveFig(f, outDir, pngDir, 'Fig4');

% =========================================================================
% Figure 5: Dev/Val Component Ablation & Sensitivity (Non-Monotonic Step)
% =========================================================================
f = canvas(19.2, 12.2);
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); hold(ax, 'on');
vNames = ["V0_recovery_huber","V1_add_decoupled_drift","V2_add_precision_center","V3_full_bdsr","V4_full_bdsr_async","LOO1_no_decoupled_drift","LOO2_no_precision_center","LOO3_no_drift_reset"];
vLabs  = {'V0 R+H','V1 +D-Scale','V2 +PrecC','V3 BDSR','V4 BDSR-A','LOO-DScale','LOO-PrecC','LOO-Reset'};
vTail = zeros(1, numel(vNames)); vPost = zeros(1, numel(vNames));
for k = 1:numel(vNames)
    sub = P4_abl(P4_abl.variant == vNames(k), :);
    vTail(k) = mean(sub.tail_mean_rmse_ns);
    vPost(k) = mean(sub.post_fault_mean_rmse_ns);
end
b = bar(ax, [vTail; vPost]', 'grouped');
b(1).FaceColor = cBlue; b(2).FaceColor = cOrange;
set(ax, 'XTick', 1:numel(vNames), 'XTickLabel', vLabs); styleAx(ax); xtickangle(ax, 42); ylim(ax, [0 1.22]);
text(ax, 2.5, 0.72, sprintf('V1->V2: %.3f->%.3f ns', vTail(2), vTail(3)), 'HorizontalAlignment', 'center', 'FontSize', 7.2, 'Color', cDark);
ylabel(ax, 'Mean RMSE across Dev/Val (ns)'); title(ax, '(a) Non-monotonic Dev/Val ablation');
legend(ax, {'Late-window RMSE', 'Post-fault RMSE'}, 'Location', 'northeast', 'FontSize', 7.2, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
sk = P4_sens(P4_sens.parameter == "huber_kappa", :);
yyaxis(ax, 'left');
plot(ax, sk.value, sk.tail_mean_ns, '-o', 'Color', cBlue, 'LineWidth', 1.4, 'MarkerSize', 5);
ylabel(ax, 'Late-window RMSE (ns)'); set(ax, 'YColor', cBlue); ylim(ax, [0 7.2]);
yyaxis(ax, 'right');
plot(ax, sk.value, sk.attained_pct, '--s', 'Color', cOrange, 'LineWidth', 1.4, 'MarkerSize', 5);
ylabel(ax, 'Sustained attainment (%)'); set(ax, 'YColor', cOrange); ylim(ax, [35 76]);
xline(ax, 2.5, ':', 'Color', cDark, 'LineWidth', 1.1);
styleAx(ax); xlabel(ax, 'Huber threshold \kappa');
title(ax, '(b) Sensitivity to Huber threshold \kappa');

ax = nexttile(tl); hold(ax, 'on');
pList = ["drift_scale_ratio","drift_gate_mult","slope_tol_floor","async_window","async_drift_prop_sd"];
nomVals = [0.5, 1.5, 6.0, 8.0, 0.25];
pLabs = {'s_{d,0}/s_0','g_d mult','r_{tol}','W','\sigma_d'};
pCols = {cBlue, cOrange, cGreen, cPurple, cCyan};
xline(ax, 1.0, ':', 'Color', cDark, 'LineWidth', 1.0, 'HandleVisibility', 'off');
for pp = 1:numel(pList)
    sp = P4_sens(P4_sens.parameter == pList(pp), :);
    xRatio = sp.value ./ nomVals(pp);
    plot(ax, xRatio, sp.tail_mean_ns, '-o', 'Color', pCols{pp}, 'LineWidth', 1.2, 'MarkerSize', 4, 'DisplayName', pLabs{pp});
end
set(ax, 'XScale', 'log'); styleAx(ax);
xlim(ax, [0.20 4.8]); ylim(ax, [0.18 0.28]);
set(ax, 'XTick', [0.25 0.5 1 2 4], 'XTickLabel', {'0.25\times','0.5\times','1\times (Nom)','2\times','4\times'});
xlabel(ax, 'Value relative to nominal (v / v_{nom})'); ylabel(ax, 'Late-window RMSE (ns)');
title(ax, '(c) Parameter sensitivity plateaus');
legend(ax, 'Location', 'northeast', 'FontSize', 7.2, 'Box', 'off');
saveFig(f, outDir, pngDir, 'Fig5');

% =========================================================================
% Figure 6: Constrained Scheduling, Dynamic Switching, & Causal OOSM
% =========================================================================
f = canvas(19.2, 14.8);
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
nets5 = ["T0_geometry","T1_cap4","T1_cap1","T2_cap4","T2_cap1"];
netLabs = {'T0','T1/4','T1/1','T2/4','T2/1'};
pick6 = ["ea_adts","dkcf","rdif","student_t_q0.001_a0.5","bdsr_async","bdsr_async_plus"];
pick6Lab = {'Full OMCO','DKCF','RDIF','Student-t','BDSR-Async','BDSR-Async+'};
pick6Col = {cGray, cPurple, cCyan, cOrange, cBlue, cGreen};

ax = nexttile(tl); hold(ax, 'on');
for m = 1:numel(pick6)
    vv = zeros(1, 5);
    for ni = 1:5
        tmp = getMetricVec(S25_all, nets5(ni), "storm_100", pick6(m), 'attained_pct');
        vv(ni) = tmp(1);
    end
    plot(ax, 1:5, vv, '-o', 'Color', pick6Col{m}, 'LineWidth', 1.3, 'MarkerSize', 4.5, 'DisplayName', pick6Lab{m});
end
set(ax, 'XTick', 1:5, 'XTickLabel', netLabs); styleAx(ax); ylim(ax, [-3 105]);
ylabel(ax, 'Sustained attainment (%)'); title(ax, '(a) 2025 mixed-stress attainment (5 networks)');
legend(ax, 'Location', 'southwest', 'FontSize', 7.0, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
t21Sc = ["normal","clock_jump","frequency_010","bias_5sigma"];
t21Lab = {'Normal','Jump','Freq','Bias-5s'};
M21 = zeros(4, 4);
subM = ["ea_adts","bdsr_async","student_t_q0.001_a0.5","bdsr_async_plus"];
for s = 1:4
    for m = 1:4
        tmp = getMetricVec(S25_all, "T2_cap1", t21Sc(s), subM(m), 'attained_pct');
        M21(s, m) = tmp(1);
    end
end
b2 = bar(ax, M21, 'grouped');
b2(1).FaceColor = cGray; b2(2).FaceColor = cBlue; b2(3).FaceColor = cOrange; b2(4).FaceColor = cGreen;
set(ax, 'XTick', 1:4, 'XTickLabel', t21Lab); styleAx(ax); ylim(ax, [0 128]);
ylabel(ax, 'Sustained attainment (%)'); title(ax, '(b) 2025 T2/1: finite-diff collapse vs edge memory');
legend(ax, {'Full OMCO','BDSR-Async','Student-t','BDSR-Async+'}, 'Location', 'north', 'NumColumns', 2, 'FontSize', 6.5, 'Box', 'off');

% (c) Controlled Within-Record Dynamic Switching, LWW-Bitset & Post-Confirmatory Bumpless Handoff (2025)
ax = nexttile(tl); hold(ax, 'on');
swStrat = ["fixed_bdsr_async","static_initial_select","fixed_student_t","fixed_rdif","dynamic_bdsr_async_plus","lww_bitset_async_plus","bumpless_handoff_async_plus"];
swLab   = {'Fixed BDSR-A','Static init','Fixed Stud-t','Fixed RDIF','Coordinated','LWW-Bitset','Bumpless (post)'};
swCols  = {cBlue, cGray, cOrange, cCyan, cGreen, [0.1 0.45 0.1], cPurple};
Vsw = zeros(2, numel(swStrat));
Asw = zeros(2, numel(swStrat));
trPairs = ["T0_to_T2_cap1","T2_cap1_to_T0"];
scPairs = ["clock_jump","storm_100"];
for s = 1:2
    for m = 1:numel(swStrat)
        r = Sw_res(Sw_res.transition == trPairs(s) & Sw_res.scenario == scPairs(s) & Sw_res.strategy == swStrat(m), :);
        Vsw(s, m) = r.post_mean_ns;
        Asw(s, m) = r.attained_pct;
    end
end
bsw = bar(ax, Vsw, 'grouped');
for m = 1:numel(swStrat), bsw(m).FaceColor = swCols{m}; end
set(ax, 'YScale', 'log', 'XTick', 1:2, 'XTickLabel', {'T0 -> T2/1 (Step)', 'T2/1 -> T0 (Mixed)'});
styleAx(ax); ylim(ax, [0.15 75]);
text(ax, 1.0, 2.7, 'Static: 0% att  |  Coord/LWW: 97.2%', 'HorizontalAlignment', 'center', 'FontSize', 6.8, 'Color', cDark);
text(ax, 2.0, 4.4, 'Coord: 1.04 ns  |  Bumpless: 1.00 ns', 'HorizontalAlignment', 'center', 'FontSize', 6.8, 'Color', cDark);
ylabel(ax, 'Post-fault RMSE (ns)'); title(ax, '(c) Switching: coordinated, LWW-Bitset & handoff');
legend(ax, swLab, 'Location', 'north', 'NumColumns', 2, 'FontSize', 6.8, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
oosmM = ["student_t_q0.001_a0.5","student_t_oosm","bdsr_async_plus","bdsr_async_plus_oosm"];
oosmL = {'Student-t','Student-t OOSM','BDSR-A+','BDSR-A+ OOSM'};
O4 = zeros(2, 4);
oNets = ["T2_cap4","T2_cap1"];
for ni = 1:2
    for m = 1:4
        r = E26_oosm(E26_oosm.network == oNets(ni) & E26_oosm.scenario == "storm_100" & E26_oosm.method == oosmM(m), :);
        O4(ni, m) = r.attained_pct;
    end
end
b3 = bar(ax, O4, 'grouped');
b3(1).FaceColor = cOrange; b3(2).FaceColor = cRed; b3(3).FaceColor = cGreen; b3(4).FaceColor = cBlue;
set(ax, 'XTick', 1:2, 'XTickLabel', {'T2/4 Mixed','T2/1 Mixed'}); styleAx(ax); ylim(ax, [0 105]);
ylabel(ax, 'Sustained attainment (%)'); title(ax, '(d) Extended-interface causal OOSM sensitivity');
legend(ax, oosmL, 'Location', 'northeast', 'FontSize', 7.0, 'Box', 'off');
saveFig(f, outDir, pngDir, 'Fig6');

% =========================================================================
% Figure 7: 2026 External Validation, Interpretable Physical-Unit CIs
% =========================================================================
f = canvas(19.6, 15.8);
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); hold(ax, 'on');
dates26 = sort(unique(E26_date.date));
dIdx = 1:numel(dates26);
for m = [1 3 4 6]
    vv = zeros(1, numel(dates26));
    for di = 1:numel(dates26)
        r = E26_date(E26_date.date == dates26(di) & E26_date.network == "T0_geometry" & E26_date.scenario == "storm_100" & E26_date.method == pick6(m), :);
        vv(di) = r.tail_mean_ns;
    end
    plot(ax, dIdx, vv, '-o', 'Color', pick6Col{m}, 'LineWidth', 1.2, 'MarkerSize', 3.5, 'DisplayName', pick6Lab{m});
end
set(ax, 'YScale', 'log', 'XTick', [1 5 10 15 20], 'XTickLabel', cellstr(dates26([1 5 10 15 20]))); styleAx(ax); xtickangle(ax, 25); ylim(ax, [0.05 135]);
ylabel(ax, 'Late-window RMSE (ns)'); title(ax, '(a) 2026 Jan-Oct 20-date generalization (T0 mixed stress)', 'FontSize', 8.5);
legend(ax, 'Location', 'northeast', 'FontSize', 6.8, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
rSc = ["rand_jump","rand_freq","rand_compound"];
rLab = {'Rand Jump','Rand Freq','Rand Compound'};
Rmat = zeros(3, 5);
rMeth = ["ea_adts","dkcf","rdif","student_t_q0.001_a0.5","bdsr_async_plus"];
rCols = {cGray, cPurple, cCyan, cOrange, cGreen};
for s = 1:3
    for m = 1:5
        r = E26_rand(E26_rand.network == "T0_geometry" & E26_rand.scenario == rSc(s) & E26_rand.method == rMeth(m), :);
        Rmat(s, m) = r.tail_mean_ns;
    end
end
b4 = bar(ax, Rmat, 'grouped');
for m = 1:5, b4(m).FaceColor = rCols{m}; end
set(ax, 'YScale', 'log', 'XTick', 1:3, 'XTickLabel', rLab); styleAx(ax); ylim(ax, [0.01 220]);
ylabel(ax, 'Late-window RMSE (ns)'); title(ax, '(b) Randomized multi-fault scenarios (T0)');
legend(ax, {'Full OMCO','DKCF','RDIF','Student-t','BDSR-Async+'}, 'Location', 'northwest', 'FontSize', 6.5, 'Box', 'off');

% (c) Nested physical-unit forest panels: RMSE contrasts (ns) and Attainment contrasts (pp)
tclC = tiledlayout(tl, 2, 1, 'TileSpacing', 'compact', 'Padding', 'tight');
tclC.Layout.Tile = 3;

axC1 = nexttile(tclC); hold(axC1, 'on');
idxNs = [1 3 4 5 6];
lblNs = {'T0 Norm: BDSR-A+ vs OMCO','T0 Mixed: BDSR-A+ vs R+H','T0 Mixed: BDSR-A+ vs RDIF (post)','T0 RandComp: BDSR-A+ vs DKCF','T1/4 Mixed: BDSR-A+ vs Stud-t'};
for ii = 1:numel(idxNs)
    bi = idxNs(ii);
    plot(axC1, [E26_boot.ci95_low(bi) E26_boot.ci95_high(bi)], [ii ii], '-', 'Color', cBlue, 'LineWidth', 2.0);
    plot(axC1, E26_boot.mean_diff(bi), ii, 'o', 'Color', cRed, 'MarkerFaceColor', cRed, 'MarkerSize', 4.5);
    text(axC1, 2.1, ii, sprintf('%.3f ns (p_H=%.3g)', E26_boot.mean_diff(bi), E26_boot.p_holm(bi)), 'FontSize', 6.8, 'VerticalAlignment', 'middle');
end
xline(axC1, 0, ':', 'Color', cDark, 'LineWidth', 1.0);
xlim(axC1, [-7.2 8.9]); ylim(axC1, [0.4 5.6]);
set(axC1, 'YTick', 1:5, 'YTickLabel', lblNs, 'FontSize', 6.8); styleAx(ax);
xlabel(axC1, 'Phase RMSE paired diff (ns)'); title(axC1, '(c) 20-date bootstrap 95% CIs (ns & pp)');

axC2 = nexttile(tclC); hold(axC2, 'on');
idxPp = [7 8 9];
lblPp = {'T1/1 Mixed: BDSR-A+ vs BDSR-A','T2/4 Mixed: BDSR-A+ vs BDSR-A','T2/1 Step: BDSR-A+ vs BDSR-A'};
for ii = 1:numel(idxPp)
    bi = idxPp(ii);
    plot(axC2, 100*[E26_boot.ci95_low(bi) E26_boot.ci95_high(bi)], [ii ii], '-', 'Color', cGreen, 'LineWidth', 2.0);
    plot(axC2, 100*E26_boot.mean_diff(bi), ii, 'o', 'Color', cRed, 'MarkerFaceColor', cRed, 'MarkerSize', 4.5);
    text(axC2, 106, ii, sprintf('+%.1f pp (p_H=%.3g)', 100*E26_boot.mean_diff(bi), E26_boot.p_holm(bi)), 'FontSize', 6.8, 'VerticalAlignment', 'middle');
end
xline(axC2, 0, ':', 'Color', cDark, 'LineWidth', 1.0);
xlim(axC2, [-5 195]); ylim(axC2, [0.4 3.8]);
set(axC2, 'YTick', 1:3, 'YTickLabel', lblPp, 'FontSize', 6.8); styleAx(axC2);
xlabel(axC2, sprintf('Attainment diff (pp); T0 Step conf: %.0f s [%.0f, %.0f], p_H=%.3g', E26_boot.mean_diff(2), E26_boot.ci95_low(2), E26_boot.ci95_high(2), E26_boot.p_holm(2)));

% (d) 2025 vs 2026 cross-year consistency with ZERO marker/label overlap on BDSR / BDSR-A / A+
ax = nexttile(tl); hold(ax, 'on');
r25 = getMetricVec(S25_all, "T0_geometry", "storm_100", mOrder, 'tail_mean_ns');
r26 = getMetricVec(E26_core, "T0_geometry", "storm_100", mOrder, 'tail_mean_ns');
mCols11 = {cGray, [0.4 0.4 0.4], cCyan, cRed, [0.6 0.4 0.2], cOrange, cPurple, [0.0 0.55 0.55], cBlue, [0 0.35 0.6], cGreen};
for kk = 1:numel(mOrder)
    scatter(ax, r25(kk), r26(kk), 48, mCols11{kk}, 'filled');
end
limV = [0.05 16];
plot(ax, limV, limV, '--', 'Color', cGray, 'LineWidth', 1.0);
% Place clean callout coordinates with thin leader lines for tight cluster
ptsPick = [8 7 9 11 1 6 4]; % RDIF, DKCF, BDSR, BDSR-A/A+, Uniform, Student-t, Full OMCO
pTxt = {'RDIF', 'DKCF', 'BDSR', 'BDSR-A/A+', 'Uniform', 'Student-t', 'Full OMCO'};
txX = [0.088, 0.145, 0.060, 0.056, 0.250, 0.440, 2.35];
txY = [0.062, 0.095, 0.390, 0.220, 0.120, 0.340, 10.2];
for idx = 1:numel(ptsPick)
    k = ptsPick(idx);
    plot(ax, [r25(k) txX(idx)], [r26(k) txY(idx)], '-', 'Color', cGray, 'LineWidth', 0.6);
    text(ax, txX(idx), txY(idx), pTxt{idx}, 'FontSize', 7.0);
end
set(ax, 'XScale', 'log', 'YScale', 'log', 'XLim', limV, 'YLim', limV); styleAx(ax);
xlabel(ax, '2025 Reserved T0 mixed-stress RMSE (ns)'); ylabel(ax, '2026 External T0 mixed-stress RMSE (ns)');
title(ax, '(d) 2025 vs 2026 cross-year consistency');
saveFig(f, outDir, pngDir, 'Fig7');

% =========================================================================
% Figure 8: 24-Hour Stability, Overlapping TDEV(tau), & CODE vs GFZ
% =========================================================================
f = canvas(19.4, 12.6);
tl = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); hold(ax, 'on');
m24 = ["ea_adts","dkcf","rdif","student_t_q0.001_a0.5","bdsr_async_plus"];
m24L = {'Full OMCO','DKCF','RDIF','Student-t','BDSR-A+'};
V24 = zeros(2, 5);
for s = 1:2
    sc24 = ["normal","rand_compound"];
    for m = 1:5
        r = E26_24h(E26_24h.network == "T0_geometry" & E26_24h.scenario == sc24(s) & E26_24h.method == m24(m), :);
        V24(s, m) = r.tail_mean_ns;
    end
end
b5 = bar(ax, V24, 'grouped');
for m = 1:5, b5(m).FaceColor = rCols{m}; end
set(ax, 'YScale', 'log', 'XTick', 1:2, 'XTickLabel', {'24h Normal','24h RandComp'}); styleAx(ax); ylim(ax, [0.01 800]);
ylabel(ax, '24h late-window RMSE (ns)'); title(ax, '(a) 24h runs (6 dates, T0)');
legend(ax, m24L, 'Location', 'northwest', 'FontSize', 6.5, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
taus = [30 60 120 300 600 1200 3600 7200];
for m = 1:5
    r = E26_24h(E26_24h.network == "T0_geometry" & E26_24h.scenario == "normal" & E26_24h.method == m24(m), :);
    tvals = zeros(1, numel(taus));
    for ti = 1:numel(taus)
        col = sprintf('tdev_tau%ds_ns', taus(ti));
        tvals(ti) = r.(col);
    end
    plot(ax, taus, tvals, '-o', 'Color', rCols{m}, 'LineWidth', 1.3, 'MarkerSize', 4, 'DisplayName', m24L{m});
end
set(ax, 'XScale', 'log', 'YScale', 'log'); styleAx(ax); ylim(ax, [0.0025 0.045]); xlim(ax, [25 9000]);
xlabel(ax, 'Averaging time \tau (s)'); ylabel(ax, 'Overlapping TDEV(\tau) (ns)');
title(ax, '(b) 24h overlapping TDEV (\tau \leq 7200 s)');
legend(ax, 'Location', 'southwest', 'FontSize', 6.5, 'Box', 'off');

ax = nexttile(tl); hold(ax, 'on');
vCode = zeros(1, 5); vGfz = zeros(1, 5);
for m = 1:5
    rc = E26_gfz(E26_gfz.center == "CODE" & E26_gfz.network == "T0_geometry" & E26_gfz.scenario == "storm_100" & E26_gfz.method == m24(m), :);
    rg = E26_gfz(E26_gfz.center == "GFZ"  & E26_gfz.network == "T0_geometry" & E26_gfz.scenario == "storm_100" & E26_gfz.method == m24(m), :);
    vCode(m) = rc.tail_mean_ns; vGfz(m) = rg.tail_mean_ns;
end
plot(ax, 1:5, vCode, '-o', 'Color', cBlue, 'LineWidth', 1.4, 'MarkerSize', 5, 'DisplayName', 'CODE 2026');
plot(ax, 1:5, vGfz, '--s', 'Color', cOrange, 'LineWidth', 1.4, 'MarkerSize', 5, 'DisplayName', 'GFZ 2026');
set(ax, 'YScale', 'log', 'XTick', 1:5, 'XTickLabel', m24L); styleAx(ax); xtickangle(ax, 28); ylim(ax, [0.05 8]);
text(ax, 3.0, 2.5, 'Input ref diff: 0.15-0.67 ns', 'HorizontalAlignment', 'center', 'FontSize', 7.2, 'Color', cDark);
ylabel(ax, 'Late-window RMSE (ns)'); title(ax, '(c) 2026 CODE vs GFZ (T0 mixed stress)');
legend(ax, 'Location', 'northeast', 'FontSize', 7.2, 'Box', 'off');
saveFig(f, outDir, pngDir, 'Fig8');

% =========================================================================
% Figure 9: 2026 External Reliability & Separate 2025 Host-PC Benchmark
% =========================================================================
f = canvas(19.0, 14.8);
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
mAero = ["ea_adts","recovery_huber","dkcf","rdif","student_t_q0.001_a0.5","bdsr","bdsr_async","bdsr_async_plus"];
mAeroL = {'Full OMCO','Rec.+Huber','DKCF','RDIF','Student-t','BDSR','BDSR-A','BDSR-A+'};
aCols = {cGray, cCyan, cPurple, cRed, cOrange, cBlue, [0 0.3 0.5], cGreen};

ax = nexttile(tl); hold(ax, 'on');
wn = zeros(1, numel(mAero)); tlE = zeros(1, numel(mAero));
aDx = [0.34 0.50 1.12 1.12 1.15 0.90 1.12 0.48];
aDy = [0.98 1.25 0.95 1.05 0.88 0.78 1.00 1.02];
for m = 1:numel(mAero)
    r = E26_core(E26_core.network == "T0_geometry" & E26_core.scenario == "storm_100" & E26_core.method == mAero(m), :);
    wn(m) = r.worst_node_post_p95_ns; tlE(m) = r.tail_mean_ns;
    scatter(ax, tlE(m), wn(m), 52, aCols{m}, 'filled');
    if m == 7, continue; end
    lbl9 = mAeroL{m}; if m == 8, lbl9 = 'BDSR-A / A+'; end
    text(ax, tlE(m)*aDx(m), wn(m)*aDy(m), lbl9, 'FontSize', 7.2);
end
set(ax, 'XScale', 'log', 'YScale', 'log'); styleAx(ax); xlim(ax, [0.05 16]); ylim(ax, [4.5 55]);
xlabel(ax, 'Mean late-window RMSE (ns)'); ylabel(ax, 'Worst-node post-fault p95 (ns)');
title(ax, '(a) 2026 worst-node safety vs tail precision (T0)');

ax = nexttile(tl); hold(ax, 'on');
rl = zeros(1, numel(mAero)); outD = zeros(1, numel(mAero));
for m = 1:numel(mAero)
    r = E26_core(E26_core.network == "T1_cap4" & E26_core.scenario == "storm_100" & E26_core.method == mAero(m), :);
    rl(m) = r.re_loss_pct; outD(m) = r.total_outage_s;
end
yyaxis(ax, 'left'); bar(ax, 1:numel(mAero), outD, 0.55, 'FaceColor', cBlue, 'EdgeColor', 'none');
ylabel(ax, 'Post-fault outage time (s)'); set(ax, 'YColor', cBlue);
yyaxis(ax, 'right'); plot(ax, 1:numel(mAero), rl, '-o', 'Color', cOrange, 'LineWidth', 1.4, 'MarkerSize', 5);
ylabel(ax, 'Unconditional re-loss (% of runs)'); set(ax, 'YColor', cOrange);
set(ax, 'XTick', 1:numel(mAero), 'XTickLabel', mAeroL); styleAx(ax); xtickangle(ax, 38);
title(ax, '(b) 2026 outage & uncond. re-loss (T1/4)');

ax = nexttile(tl); hold(ax, 'on');
dr = zeros(1, numel(mAero));
for m = 1:numel(mAero)
    r = E26_core(E26_core.network == "T0_geometry" & E26_core.scenario == "storm_100" & E26_core.method == mAero(m), :);
    dr(m) = r.drift_tail_ns_s * 1000.0;
end
bar(ax, 1:numel(mAero), dr, 0.6, 'FaceColor', cGreen, 'EdgeColor', 'none');
set(ax, 'YScale', 'log', 'XTick', 1:numel(mAero), 'XTickLabel', mAeroL); styleAx(ax); xtickangle(ax, 38); ylim(ax, [0.45 4.8]);
ylabel(ax, 'Late-window drift RMSE (ps/s)'); title(ax, '(c) 2026 drift RMSE (T0 mixed stress)');

ax = nexttile(tl); hold(ax, 'on');
msE = zeros(1, numel(mAero)); kbE = zeros(1, numel(mAero));
dXoff = [-0.075 0.025 -0.055 0.015 0.018 -0.015 0.015 -0.075];
dYoff = [-170    20    95     80    -15    90     90     -120];
for m = 1:numel(mAero)
    r = V_cost(V_cost.method == mAero(m), :);
    msE(m) = r.ms_per_epoch; kbE(m) = r.peak_memory_kb;
    scatter(ax, msE(m), kbE(m), 52, aCols{m}, 'filled');
    text(ax, msE(m) + dXoff(m), kbE(m) + dYoff(m), mAeroL{m}, 'FontSize', 7.2);
end
styleAx(ax); xlim(ax, [0.06 0.86]); ylim(ax, [80 1860]);
xlabel(ax, 'Host-PC CPython time per 30 s step (ms)'); ylabel(ax, 'Peak traced memory (KB)');
title(ax, '(d) 2025 host-PC CPython cost (not flight HW)');
saveFig(f, outDir, pngDir, 'Fig9');

fprintf('RENDER_V2_FIGURES_COMPLETE\n');
end

function M = merge25Tables(sfin, sext, snew)
cols = ["network","scenario","method","records","attained_pct","tail_mean_ns","post_mean_ns","restricted_confirmation_s"];
t1 = table(sfin.network, sfin.scenario, sfin.method, sfin.records, 100*(1 - sfin.nonattainment_fraction), sfin.tail_mean_ns, sfin.post_mean_ns, sfin.restricted_confirmation_s, 'VariableNames', cols);
t2 = table(sext.network, sext.scenario, sext.method, sext.records, 100*(1 - sext.nonattainment_fraction), sext.tail_mean_ns, sext.post_mean_ns, sext.restricted_confirmation_s, 'VariableNames', cols);
t3 = table(snew.network, snew.scenario, snew.method, snew.records, snew.attained_pct, snew.tail_mean_ns, snew.post_mean_ns, snew.restricted_confirmation_s, 'VariableNames', cols);
M = [t1; t2; t3];
end

function v = getMetricVec(T, net, sc, methods, field)
v = nan(1, numel(methods));
for ii = 1:numel(methods)
    r = T(T.network == net & T.scenario == sc & T.method == methods(ii), :);
    if ~isempty(r)
        v(ii) = r.(field)(1);
    end
end
end

function f = canvas(w, h)
f = figure('Visible', 'off', 'Color', 'white', 'Units', 'centimeters', 'Position', [1 1 w h]);
set(f, 'DefaultAxesFontName', 'Arial', 'DefaultAxesFontSize', 8, 'DefaultTextFontName', 'Arial', 'DefaultTextFontSize', 8, 'DefaultAxesTitleFontSizeMultiplier', 1.03);
end

function styleAx(ax)
set(ax, 'FontName', 'Arial', 'FontSize', 8, 'Box', 'off', 'TickDir', 'out', 'YGrid', 'on', 'GridAlpha', 0.14, 'XGrid', 'off');
end

function tbox(f, pos, txt, bg)
annotation(f, 'textbox', pos, 'String', txt, 'FontName', 'Arial', 'FontSize', 8.6, ...
    'Interpreter', 'none', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
    'EdgeColor', [0.40 0.40 0.40], 'BackgroundColor', bg, 'Margin', 4);
end

function tarrow(f, x, y)
annotation(f, 'arrow', x, y, 'LineWidth', 1.0, 'HeadLength', 5, 'HeadWidth', 5);
end

function saveFig(f, outDir, pngDir, name)
drawnow;
exportgraphics(f, fullfile(outDir, [name '.pdf']), 'ContentType', 'vector');
if ~isempty(pngDir)
    exportgraphics(f, fullfile(pngDir, [name '.png']), 'Resolution', 400);
    savefig(f, fullfile(pngDir, [name '.fig']));
end
close(f);
end
