function render_dynamic_attribution()
% Existing paired removals and exact replay traces; MATLAB R2024b.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'results','dynamic_development');
A=readtable(fullfile(folder,'galileo_component_attribution.csv'),'TextType','string');
T=readtable(fullfile(folder,'galileo_diagnostic_plot.csv'),'TextType','string');
days=unique(A.day,'stable');
methods=["ea_adts","no_history","no_robust","no_coupling","no_recovery", ...
    "no_quality_floor","no_error","robust","recovery_huber","fixed"];
names={'OMCO','No history','No current Huber','No base normalization', ...
    'No recovery','No quality floor','No quality factor', ...
    'Huber-only','Recovery + Huber','Uniform fusion'};
M=zeros(10,4);
for h=1:10
    for d=1:4
        row=A(A.method==methods(h) & A.day==days(d),:);
        assert(height(row)==1);M(h,d)=row.tail_mean_rmse_ns;
    end
end
f=figure('Color','white','Visible','off','Units','centimeters','Position',[2 2 24 15.2]);
tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl,1,[2 1]);
imagesc(ax,log10(M));clim(ax,[-2 2.2]);colormap(ax,flipud(gray(256)));
set(ax,'XTick',1:4,'XTickLabel',{'10 Jul','24 Jul','10 Aug','24 Aug'}, ...
    'YTick',1:10,'YTickLabel',names,'TickLength',[0 0],'FontSize',8.5,'FontName','Arial');
title(ax,'(a) Late-window phase RMSE (ns)','FontSize',10);
for h=1:10
    for d=1:4
        value=M(h,d);
        if value<.1,label=sprintf('%.4f',value);else,label=sprintf('%.2f',value);end
        if log10(value)>0,color=[1 1 1];else,color=[.1 .1 .1];end
        text(ax,d,h,label,'HorizontalAlignment','center','Color',color,'FontSize',8,'FontName','Arial');
    end
end
cb=colorbar(ax,'southoutside');cb.Ticks=[-2 -1 0 1 2];cb.TickLabels={'0.01','0.1','1','10','100'};
cb.Label.String='Mean late-window RMSE (ns)';

colors=[.13 .36 .62;.84 .39 .16];
first=min(T.day);D=T(T.day==first,:);
ax=nexttile(tl,2);hold(ax,'on');
for h=1:2
    name=["ea_adts","robust"];R=sortrows(D(D.method==name(h),:),'time_s');
    plot(ax,R.time_s/3600,R.phase_error_ns,'Color',colors(h,:),'LineWidth',1.3);
end
ylabel(ax,'Centered phase error (ns)');xlabel(ax,'Elapsed time (h)');
title(ax,'(b) Selected E16 trace, 10 July','FontSize',10);
legend(ax,{'OMCO','Huber-only'},'Location','southwest','Box','off','FontSize',8);
style(ax);

ax=nexttile(tl,4);hold(ax,'on');
yyaxis(ax,'left');
for h=1:2
    name=["ea_adts","robust"];R=sortrows(D(D.method==name(h),:),'time_s');
    plot(ax,R.time_s/3600,R.incoming_weight,'Color',colors(h,:),'LineStyle','-','LineWidth',.7);
end
ylabel(ax,'E16 total incoming weight');ylim(ax,[0 1]);
yyaxis(ax,'right');set(ax,'YScale','log');
for h=1:2
    name=["ea_adts","robust"];R=sortrows(D(D.method==name(h) & Tmask(D),:),'time_s');
    plot(ax,R.time_s/3600,R.sampled_lambda2,'--','Color',colors(h,:),'LineWidth',1.4);
end
ylabel(ax,'Weighted algebraic connectivity');ylim(ax,[1e-4 1]);
xlabel(ax,'Elapsed time (h)');
title(ax,'(c) Node weight and network connectivity','FontSize',10);
style(ax);ax.YAxis(1).Color=[.2 .2 .2];ax.YAxis(2).Color=[.2 .2 .2];
exportgraphics(f,fullfile(root,'figures','Dynamic_Attribution.png'),'Resolution',600);
exportgraphics(f,fullfile(root,'figures','Dynamic_Attribution.pdf'),'ContentType','vector');
savefig(f,fullfile(root,'figures','Dynamic_Attribution.fig'));
close(f);
fprintf('DYNAMIC_ATTRIBUTION_RENDER_COMPLETE %s\n',version);
end

function mask=Tmask(T)
mask=isfinite(T.sampled_lambda2) & T.sampled_lambda2>0;
end
function style(ax)
set(ax,'FontName','Arial','FontSize',9,'Box','off','TickDir','out','XLim',[0 4], ...
    'XGrid','off','YGrid','on','YMinorGrid','off','GridAlpha',.12);
end
