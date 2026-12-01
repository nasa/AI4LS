#!/usr/bin/env python3
"""Render same-operation E1/E2 comparisons and all local pair conditions from saved folds."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/manuscript'
TASKS={'SL':'Synthetic lethal','TF':'TF-target','NG':'Negative genetic'}
REPS={'E0_static':'E0','E1_null_L12':'E1','E2_GTEx200_L12':'E2'}
# Selected by observed E1 AUROC; fixed across E1/E2 within each task, not independent selection.
OPERATIONS={'SL':'product','TF':'concat','NG':'concat'}
for f in font_manager.findSystemFonts():
    if Path(f).stem.lower().startswith('arial'):font_manager.fontManager.addfont(f)
font_manager.findfont('Arial',fallback_to_default=False)
plt.rcParams.update({'font.family':'Arial','font.size':7.5,'axes.titlesize':8,
    'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7.5,
    'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white'})


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/pair_outer_fold_results.csv';folds=pd.read_csv(source)
    keys=['interaction_type','representation','joining_operation']
    assert len(folds)==81 and not folds.duplicated(keys+['outer_fold']).any()
    agg=folds.groupby(keys,as_index=False).agg(
        outer_folds=('outer_fold','nunique'),AUROC_mean=('AUROC','mean'),AUROC_sd=('AUROC','std'),
        AUPRC_mean=('AUPRC','mean'),AUPRC_sd=('AUPRC','std'),
        **{'Precision@10_mean':('Precision@10','mean'),'Precision@10_sd':('Precision@10','std')})
    assert len(agg)==27 and agg.outer_folds.eq(3).all()
    expected=pd.read_csv(ROOT/'data/pair_expected_summary.csv')
    check=agg.merge(expected,on=keys,suffixes=('_raw','_expected'),validate='one_to_one')
    for c in ['AUROC_mean','AUROC_sd','AUPRC_mean','AUPRC_sd','Precision@10_mean','Precision@10_sd']:
        assert np.allclose(check[c+'_raw'],check[c+'_expected'],atol=1e-12,rtol=0),c
    fig,axes=plt.subplots(1,3,figsize=(183/25.4,2.55),sharex=True,sharey=True)
    selected=[]
    for ax,(task,label),letter in zip(axes,TASKS.items(),'abc'):
        op=OPERATIONS[task]
        e1=agg[agg.interaction_type.eq(task)&agg.representation.eq('E1_null_L12')]
        assert e1.loc[e1.AUROC_mean.idxmax(),'joining_operation']==op
        for rep,y,color in [('E1_null_L12',1,'#0072B2'),('E2_GTEx200_L12',0,'#D55E00')]:
            r=agg[agg.interaction_type.eq(task)&agg.representation.eq(rep)&agg.joining_operation.eq(op)].iloc[0]
            ax.errorbar(r.AUROC_mean,y,xerr=r.AUROC_sd,fmt='o',color=color,
                        elinewidth=1.2,capsize=3,markersize=5)
            ax.annotate(f'{r.AUROC_mean:.3f}',(r.AUROC_mean,y),xytext=(0,7),
                        textcoords='offset points',ha='center',va='bottom',fontsize=7.5)
            selected.append(r.to_dict())
        ax.axvline(.5,ls=(0,(3,3)),color='#888888',lw=.7,zorder=0)
        ax.set(xlim=(0,1),ylim=(-.55,1.65),yticks=[1,0],yticklabels=['E1: zero input','E2: GTEx mean'],
               xticks=[0,.5,1],xlabel='Mean outer-fold AUROC')
        ax.set_title(f'{label}\n{op}',loc='left',pad=12)
        ax.text(-.20,1.18,letter,transform=ax.transAxes,fontweight='bold',fontsize=10)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
    fig.subplots_adjust(left=.16,right=.98,bottom=.24,top=.76,wspace=.27)
    stem=OUT/'gene_pair_e1_e2_same_operation'
    for ext in ['png','pdf','svg']:fig.savefig(str(stem)+'.'+ext,dpi=600)
    plt.close(fig)
    pd.DataFrame(selected).to_csv(str(stem)+'_values.csv',index=False)
    agg['Task']=agg.interaction_type.map(TASKS);agg['Representation']=agg.representation.map(REPS)
    agg['task_order']=agg.interaction_type.map({t:i for i,t in enumerate(TASKS)})
    agg=agg.sort_values(['task_order','Representation','joining_operation']).drop(columns='task_order').reset_index(drop=True)
    agg.to_csv(OUT/'gene_pair_all_local_conditions.csv',index=False)
    shown=pd.DataFrame({'Task':agg.Task,'Representation':agg.Representation,'Operation':agg.joining_operation})
    for metric,label in [('AUROC','AUROC'),('AUPRC','Average precision'),('Precision@10','Precision@10')]:
        shown[label]=[f'{m:.3f} ± {s:.3f}' for m,s in zip(agg[metric+'_mean'],agg[metric+'_sd'])]
    note='All 27 local conditions; mean ± sample SD across three gene-disjoint outer folds. AP denotes average precision. No significance tests are implied.'
    lines=['# Complete local gene-pair results','',note,'','| '+' | '.join(shown.columns)+' |','|'+'|'.join(['---']*len(shown.columns))+'|']
    lines+=['| '+' | '.join(map(str,row))+' |' for row in shown.itertuples(index=False,name=None)]
    (OUT/'gene_pair_all_local_conditions.md').write_text('\n'.join(lines)+'\n')
    fig,ax=plt.subplots(figsize=(183/25.4,8.1));ax.axis('off')
    ax.set_title('Gene-pair prediction: all local conditions',loc='left',fontsize=10,pad=12)
    table=ax.table(cellText=shown.values,colLabels=shown.columns,
        colWidths=[.18,.13,.12,.19,.19,.19],cellLoc='center',loc='upper center',bbox=[0,.07,1,.89])
    table.auto_set_font_size(False);table.set_fontsize(7)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#DDDDDD');cell.set_linewidth(.35)
        if row==0:cell.set_facecolor('#EEEEEE');cell.set_text_props(weight='bold')
        elif (row-1)//9%2:cell.set_facecolor('#F7F7F7')
    ax.text(0,.035,'Mean ± SD over three outer folds; all operations retained.',transform=ax.transAxes,fontsize=7)
    fig.subplots_adjust(left=.03,right=.97,top=.94,bottom=.04)
    fig.savefig(OUT/'gene_pair_all_local_conditions.pdf');plt.close(fig)
    provenance={'source':str(source.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'local_conditions':27,'source_fold_rows':81,'operations_by_task':OPERATIONS,
        'operation_selection':'Highest observed E1 mean AUROC, same operation used for E2; descriptive selection, not independently validated.',
        'error_bars':'Sample SD across three outer folds, not confidence intervals.',
        'validation':'All aggregate metrics match frozen expected summaries to absolute tolerance 1e-12.'}
    (OUT/'gene_pair_manuscript_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('Generated same-operation E1/E2 figure and complete 27-condition table.')

if __name__=='__main__':main()
