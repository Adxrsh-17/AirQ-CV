"""Render a publication figure directly from the recorded V6.6 diagnostics."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .v6_uk_benchmark import records
from .v66_common import OUT


def run(destination):
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','svg.hashsalt':'airq-astra-v66'})
    fig,axes=plt.subplots(2,2,figsize=(11.3,7.6),layout='constrained')
    colors=['#23677e','#bf682f','#616182','#3b7852']
    point=records(OUT/'UK_HISTORY.csv')
    for (key,label),color in zip((('v65_ar','V6.5 AR'),('damped','Damped persistence'),
              ('multiscale','Multiscale Ridge'),('hgb','History boosting')),colors,strict=True):
        values=sorted((int(r['lead']),float(r['RMSE'])) for r in point if r['fold']=='all' and r['method']==key and r['lead']!='all')
        axes[0,0].plot(*zip(*values,strict=True),color=color,marker='o',label=label)
    axes[0,0].set(title='a  Concentration forecasts',xlabel='Forecast horizon (h)',ylabel='RMSE (µg m⁻³)',xticks=[24,48,72])
    axes[0,0].legend(frameon=False,fontsize=8)
    sample=records(OUT/'UK_LATENCY_STRESS.csv')
    for h,color in zip(('24','48','72'),colors,strict=False):
        points=sorted((int(r['scenario']),float(r['RMSE'])) for r in sample if r['fold']=='all' and
            r['method']=='v65_ar' and r['lead']==h and r['scenario'].isdigit())
        axes[0,1].plot(*zip(*points,strict=True),color=color,marker='o',label=f'{h} h')
        off=next(r for r in sample if r['fold']=='all' and r['method']=='v65_ar' and r['lead']==h and r['scenario']=='outage12')
        axes[0,1].scatter(15,float(off['RMSE']),marker='x',color=color,s=34)
    axes[0,1].set(title='b  As-of history and outage (×)',xlabel='Assumed history age (h)',ylabel='Matched RMSE (µg m⁻³)',xticks=[1,3,6,12,15,24])
    axes[0,1].legend(frameon=False,title='Horizon',fontsize=8)
    curves=records(OUT/'UK_EVENTS_PR_CURVES.csv'); bins=records(OUT/'UK_EVENTS_RELIABILITY.csv')
    axes[1,1].plot([0,1],[0,1],ls=':',color='#6a6a6a',lw=1)
    for (model,label),color in zip((('calendar','Calendar'),('history','History'),
            ('hgb_event','Event boosting'),('calibrated_blend','Calibrated blend')),colors,strict=True):
        valid=[r for r in curves if r['event']=='p90' and r['lead']=='all' and r['model']==model]
        axes[1,0].step([float(r['recall']) for r in valid],[float(r['precision']) for r in valid],color=color,alpha=.85,lw=1,label=label)
        matched=[r for r in bins if r['event']=='p90' and r['lead']=='all' and r['model']==model and int(r['n'])>=10]
        axes[1,1].plot([float(r['probability']) for r in matched],[float(r['observed']) for r in matched],marker='o',color=color,lw=1,label=label)
    axes[1,0].set(title='c  Event ranking (training P90 threshold)',xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1))
    axes[1,1].set(title='d  P90 reliability (≥10 rows per bin)',xlabel='Mean predicted probability',ylabel='Observed event fraction',xlim=(0,1),ylim=(0,1))
    axes[1,0].legend(frameon=False,fontsize=8)
    for ax in axes.ravel(): ax.grid(alpha=.14)
    fig.suptitle('UK surface PM₂.₅ · 2023 rolling development windows',fontweight='bold',fontsize=14)
    with destination.open('xb') as output:
        fig.savefig(output, format='svg', metadata={'Date':None})
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
