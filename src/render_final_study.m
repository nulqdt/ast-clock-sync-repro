function render_final_study()
% Fixed, fully replayed study tables. Run with installed MATLAB R2024b.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'figures');
S=readtable(fullfile(root,'results','final_study','summary.csv'),'TextType','string');
D=readtable(fullfile(root,'results','final_study','by_date_system.csv'),'TextType','string');
M=readtable(fullfile(root,'results','final_study','metrics.csv'),'TextType','string');
V=jsondecode(fileread(fullfile(root,'results','final_study','verification.json')));
assert(strcmp(V.status,'PASS') && V.outputs==66000 && height(M)==66000);
methods=["fixed","robust","recovery_huber","ea_adts","no_history","chr","chr_one_round","kalman_q0.001_a0.5","student_t_q0.001_a0.5"];
labels={'Uniform','Huber','R+H','Full','No H','CHR','CHR1','Gaussian','Student t'};
C=[.45 .45 .45;0 .45 .70;0 .62 .45;.84 .25 .16;.65 .4 .7;.9 .6 0;.3 .7 .85;.1 .1 .1;.8 .5 .65];
markers={'d','o','s','^','v','p','h','x','+'};
% Figure 1: product split and causal estimation workflow.
f=canvas(18.4,15.5);
box(f,[.04 .84 .27 .12],{'CODE MGEX products','GPS / Galileo / BDS-3','12 dates; 30 s clock samples'},[.92 .95 .98]);
box(f,[.365 .84 .27 .12],{'Develop / validate / test','4 + 4 + 4 separate dates','Freeze before test outcomes'},[.92 .95 .98]);
box(f,[.69 .84 .27 .12],{'Paired reserved study','8 scenarios; 5 networks','1,200 inputs; 66,000 outputs'},[.92 .95 .98]);
arrow(f,[.315 .36],[.9 .9]);arrow(f,[.64 .685],[.9 .9]);
box(f,[.1 .66 .8 .10],{'Visibility -> capacity -> acquisition -> timestamped delivery','Use current information; reject late observations'},[.96 .96 .96]);
arrow(f,[.5 .5],[.83 .765]);
box(f,[.1 .49 .8 .10],{'Freeze the phase-drift prediction','Temporal vote -> spatial confirmation -> quarantine snapshot'},[.96 .96 .96]);
arrow(f,[.5 .5],[.655 .595]);
box(f,[.04 .29 .43 .12],{'Observation management','Admission / probation / history / Huber','Quality scaling and bounded coupling'},[.94 .96 .93]);
box(f,[.53 .29 .43 .12],{'Supported recovery','Three legal peers over three rounds','Simultaneous phase reset; preserve drift'},[.98 .94 .9]);
arrow(f,[.3 .255],[.485 .415]);arrow(f,[.7 .745],[.485 .415]);
box(f,[.1 .09 .8 .11],{'Commit estimates; update causal memory','Evaluate phase error, threshold attainment and correction mechanisms','Reference trajectories and injected labels enter evaluation only'},[.92 .95 .98]);
arrow(f,[.255 .3],[.285 .205]);arrow(f,[.745 .7],[.285 .205]);
saveout(f,out,'Fig1_Study');
% Figure 2: separate scenarios in separate panels; all values plotted unchanged.
f=canvas(18.4,17);tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
J=S(S.network=="T0_geometry" & S.scenario=="clock_jump",:);
T=S(S.network=="T0_geometry" & S.scenario=="storm_100",:);
ax=nexttile(tl);hold(ax,'on');
for j=1:numel(methods)
 r=J(J.method==methods(j),:);plot(ax,j,r.restricted_confirmation_s,markers{j},'Color',C(j,:),'MarkerFaceColor','w','MarkerSize',6,'LineWidth',1.1);
end
ticks(ax,labels);ylabel(ax,'Capped confirmation duration (s)');title(ax,'(a) Phase step: 120 records');
ax=nexttile(tl);hold(ax,'on');
for j=1:numel(methods)
 r=T(T.method==methods(j),:);plot(ax,j,r.tail_mean_ns,markers{j},'Color',C(j,:),'MarkerFaceColor','w','MarkerSize',6,'LineWidth',1.1);
end
ticks(ax,labels);set(ax,'YScale','log');ylim(ax,[.1 20]);ylabel(ax,'Mean late-window RMSE (ns)');title(ax,'(b) Mixed stress: 360 records');
ax=nexttile(tl);hold(ax,'on');
pick=[1 2 3 4 6 8 9];
for j=pick
 r=M(M.network=="T0_geometry" & M.scenario=="storm_100" & M.method==methods(j),:);
 v=sort(r.tail_mean_rmse_ns);stairs(ax,v,(1:numel(v))/numel(v),'Color',C(j,:),'LineWidth',1.15);
end
set(ax,'XScale','log');style(ax);xlabel(ax,'Record late-window RMSE (ns)');ylabel(ax,'Empirical cumulative fraction');
title(ax,'(c) Mixed stress: full distributions');legend(ax,labels(pick),'Location','southeast','FontSize',6.5,'Box','off');
ax=nexttile(tl);hold(ax,'on');
for j=1:numel(methods)
 a=J(J.method==methods(j),:);b=T(T.method==methods(j),:);
 plot(ax,j-.12,100*a.nonattainment_fraction,'o','Color',[.2 .2 .2],'MarkerSize',4);
 plot(ax,j+.12,100*b.nonattainment_fraction,'s','Color',[.84 .25 .16],'MarkerSize',4,'MarkerFaceColor',[.84 .25 .16]);
end
ticks(ax,labels);ylabel(ax,'Threshold nonattainment (%)');title(ax,'(d) Attainment assessed separately');
h1=plot(ax,nan,nan,'o','Color',[.2 .2 .2]);h2=plot(ax,nan,nan,'s','Color',[.84 .25 .16]);
legend(ax,[h1 h2],{'Phase step','Mixed stress'},'Location','northwest','FontSize',7,'Box','off');
saveout(f,out,'Fig2_Tradeoffs');
% Figure 3: every reserved day and constellation, fixed color range.
f=canvas(18.4,16.3);tl=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
pick=[1 2 3 4 6 8];dates=[20251110 20251124 20251210 20251224];systems=["gps","galileo","bds3"];
dayLabels=strings(12,1);values=zeros(12,numel(pick),2);
for si=1:2
 sc=["normal","storm_100"];k=0;
 for di=1:4
  for sy=1:3
   k=k+1;dayLabels(k)=string(dates(di))+" "+systems(sy);
   for j=1:numel(pick)
    r=D(D.day==dates(di)&D.system==systems(sy)&D.scenario==sc(si)&D.network=="T0_geometry"&D.method==methods(pick(j)),:);
    assert(height(r)==1);values(k,j,si)=r.tail_mean_ns;
   end
  end
 end
 ax=nexttile(tl);imagesc(ax,log10(values(:,:,si)));clim(ax,[-2 2]);colormap(ax,flipud(gray(256)));
 set(ax,'YTick',1:12,'YTickLabel',dayLabels,'XTick',1:numel(pick),'XTickLabel',labels(pick),'FontName','Arial','FontSize',7,'TickLength',[0 0]);
 if si==2,set(ax,'YTickLabel',{});end
 pn=["No added fault","Mixed stress"];
 xtickangle(ax,45);title(ax,"("+string(char('a'+si-1))+") "+pn(si),'FontSize',9);
 for i=1:12
  for j=1:numel(pick)
   v=values(i,j,si);color='k';if log10(v)>0,color='w';end
   text(ax,j,i,sprintf('%.2f',v),'HorizontalAlignment','center','FontSize',6.5,'Color',color);
  end
 end
end
cb=colorbar(ax,'southoutside');cb.Ticks=-2:2;cb.TickLabels={'0.01','0.1','1','10','100'};cb.Label.String='Mean late-window RMSE (ns)';
saveout(f,out,'Fig3_ReservedDays');
% Figure 4: network resources, same mixed-stress inputs.
f=canvas(18.4,17);tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
nets=["T0_geometry","T1_cap4","T1_cap1","T2_cap4","T2_cap1"];
netLabels={'T0','T1 / 4','T1 / 1','T2 / 4','T2 / 1'};
ax=nexttile(tl);hold(ax,'on');A=zeros(5,2);
for n=1:5
 r=S(S.scenario=="storm_100"&S.network==nets(n)&S.method=="ea_adts",:);
 A(n,:)=[r.fresh_support_fraction r.legal_support_fraction]*100;
end
bar(ax,A);set(ax,'XTick',1:5,'XTickLabel',netLabels);style(ax);xtickangle(ax,30);ylim(ax,[0 100]);
ylabel(ax,'Node epochs with at least 3 peers (%)');title(ax,'(a) Support for recovery');legend(ax,{'Fresh peers','Legal peers'},'Location','northeast','FontSize',7,'Box','off');
ax=nexttile(tl);hold(ax,'on');pick=[1 2 3 4 6 8 9];B=zeros(5,numel(pick));
for jj=1:numel(pick)
 j=pick(jj);v=zeros(1,5);
 for n=1:5
  r=S(S.scenario=="storm_100"&S.network==nets(n)&S.method==methods(j),:);v(n)=r.tail_mean_ns;B(n,jj)=100*r.nonattainment_fraction;
 end
 plot(ax,1:5,v,'Color',C(j,:),'Marker',markers{j},'LineWidth',1.1,'MarkerSize',4);
end
set(ax,'YScale','log','XTick',1:5,'XTickLabel',netLabels);style(ax);xtickangle(ax,30);ylabel(ax,'Mean late-window RMSE (ns)');title(ax,'(b) Tracking under transport constraints');
legend(ax,labels(pick),'Location','southoutside','NumColumns',3,'FontSize',6.5,'Box','off');
ax=nexttile(tl);imagesc(ax,B);clim(ax,[0 100]);colormap(ax,flipud(gray(256)));
set(ax,'YTick',1:5,'YTickLabel',netLabels,'XTick',1:numel(pick),'XTickLabel',labels(pick),'FontName','Arial','FontSize',7,'TickLength',[0 0]);xtickangle(ax,40);
for n=1:5
 for j=1:numel(pick)
  c='k';if B(n,j)>55,c='w';end
  text(ax,j,n,sprintf('%.1f',B(n,j)),'Color',c,'HorizontalAlignment','center','FontSize',7);
 end
end
title(ax,'(c) Threshold nonattainment (%)');
ax=nexttile(tl);hold(ax,'on');
for n=1:5
 r=M(M.network==nets(n)&M.scenario=="storm_100"&M.method=="ea_adts",:);
 vals=[sum(r.fresh_packets) sum(r.late_rejected_packets) sum(r.expired_packets) sum(r.pending_packets)];
 assert(sum(vals)==sum(r.captured_packets));
 bar(ax,n,100*vals(1)/sum(vals),.65,'FaceColor',[0 .45 .7],'EdgeColor','none');
end
set(ax,'XTick',1:5,'XTickLabel',netLabels);style(ax);xtickangle(ax,30);ylim(ax,[0 105]);
ylabel(ax,'Fresh accepted / captured packets (%)');title(ax,'(d) Timestamp acceptance');
saveout(f,out,'Fig4_Networks');
% Figure 4 (saved as Fig6_ScenarioGrid): full fixed scenario grid under T0.
allmethods=["consensus",methods(1:4),"quality_huber",methods(5:end)];
alllabels={'Consensus','Uniform','Huber','R+H','Full','Quality Huber','No H','CHR','CHR1','Gaussian','Student t'};
scenarios=["normal","heterogeneous_5","clock_jump","frequency_010","bias_5sigma","node_burst_only","block_70","storm_100"];
snames={'No fault','Unequal quality','Phase step','Frequency step','Persistent bias','Node bursts','Link outage','Mixed stress'};
f=canvas(18.4,12.5);ax=axes(f,'Position',[.18 .23 .79 .7]);Z=zeros(11,8);
for i=1:11
 for j=1:8
  r=S(S.network=="T0_geometry"&S.method==allmethods(i)&S.scenario==scenarios(j),:);Z(i,j)=r.tail_mean_ns;
 end
end
imagesc(ax,log10(Z));clim(ax,[-2 2]);colormap(ax,flipud(gray(256)));
set(ax,'XTick',1:8,'XTickLabel',snames,'YTick',1:11,'YTickLabel',alllabels,'TickLength',[0 0],'FontName','Arial','FontSize',8);xtickangle(ax,30);
for i=1:11
 for j=1:8
  c='k';if log10(Z(i,j))>0,c='w';end
  text(ax,j,i,sprintf('%.3f',Z(i,j)),'Color',c,'HorizontalAlignment','center','FontSize',7);
 end
end
title(ax,'T0 geometry: mean late-window RMSE across all reserved cases','FontSize',10);
saveout(f,out,'Fig6_ScenarioGrid');
% Figure 7: matched CODE/GFZ clock-product sensitivity.
T=readtable(fullfile(root,'results','matched_centers','summary.csv'),'TextType','string');
P=readtable(fullfile(root,'results','matched_centers','paired_center_differences.csv'),'TextType','string');
f=canvas(18.4,9.5);tl=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
pick=[2 3 4 5 6 8 9];ax=nexttile(tl);hold(ax,'on');
for center=["CODE","GFZ"]
 v=zeros(1,7);
 for j=1:7
  r=T(T.center==center&T.scenario=="storm_100"&T.method==methods(pick(j)),:);assert(height(r)==1);v(j)=r.tail_mean_ns;
 end
 if center=="CODE",plot(ax,1:7,v,'-o','Color',[0 .45 .7],'LineWidth',1.2,'MarkerSize',5);else,plot(ax,1:7,v,'--s','Color',[.84 .25 .16],'LineWidth',1.2,'MarkerSize',5);end
end
ticks(ax,labels(pick));ylabel(ax,'Mean late-window RMSE (ns)');title(ax,'(a) Matched mixed-stress comparison');legend(ax,{'CODE clocks','GFZ clocks'},'Location','northwest','FontSize',7,'Box','off');
ax=nexttile(tl);hold(ax,'on');
for j=1:7
 r=P(P.scenario=="storm_100"&P.method==methods(pick(j)),:);v=r.tail_mean_rmse_ns_CODE_minus_GFZ;
 plot(ax,j+linspace(-.15,.15,numel(v)),v,'.','Color',[.65 .65 .65],'MarkerSize',5);
 plot(ax,j,mean(v),'d','Color',[0 .45 .7],'MarkerFaceColor',[0 .45 .7],'MarkerSize',5);
end
yline(ax,0,':','Color',[.3 .3 .3]);ticks(ax,labels(pick));ylabel(ax,'Paired CODE minus GFZ RMSE (ns)');title(ax,'(b) 40 paired records per method');
saveout(f,out,'Fig7_CenterSensitivity');
fprintf('FINAL_STUDY_FIGURES_COMPLETE %s\n',version);
end
function f=canvas(w,h)
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 w h]);
set(f,'DefaultAxesFontName','Arial','DefaultAxesFontSize',8,'DefaultTextFontName','Arial','DefaultTextFontSize',8,'DefaultAxesTitleFontSizeMultiplier',1.1);
end
function style(ax)
set(ax,'FontName','Arial','FontSize',8,'Box','off','TickDir','out','YGrid','on','GridAlpha',.12,'XGrid','off');
end
function ticks(ax,labels)
style(ax);set(ax,'XTick',1:numel(labels),'XTickLabel',labels,'XLim',[.5 numel(labels)+.5]);xtickangle(ax,45);
end
function box(f,p,t,c)
annotation(f,'textbox',p,'String',t,'FontName','Arial','FontSize',8,'Interpreter','none','HorizontalAlignment','center','VerticalAlignment','middle','EdgeColor',[.4 .4 .4],'BackgroundColor',c,'Margin',4);
end
function arrow(f,x,y)
annotation(f,'arrow',x,y,'LineWidth',1,'HeadLength',5,'HeadWidth',5);
end
function saveout(f,out,name)
drawnow;
exportgraphics(f,fullfile(out,[name '.pdf']),'ContentType','vector');
exportgraphics(f,fullfile(out,[name '.png']),'Resolution',500);
exportgraphics(f,fullfile(out,[name '.tif']),'Resolution',500);
savefig(f,fullfile(out,[name '.fig']));close(f);
end
