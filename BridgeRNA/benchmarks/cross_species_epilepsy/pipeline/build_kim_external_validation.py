#!/usr/bin/env python3
"""Join a frozen Kim et al. reference/mapping to existing Bridge results only."""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PHASES=['Acute','Intermediate','Chronic']

# Frozen from the paper, methods, supplement and Supplementary Data 1 before
# querying Bridge significance. Missing statistics remain missing.
REF=[
('neuroinflammation','inflammatory response / positive regulation','gene set / pathway','MTLE overall','mouse','intracranial kainate','acute–chronic','conserved/increased',None,None,'Fig. 2b–e; Fig. 4a,c,e','Results: human integrative analysis; representative models','Human MTLE showed increased inflammatory programs; intrahippocampal kainate was relatively enriched and inflammatory genes were generally elevated.'),
('gliogenesis','positive regulation of gliogenesis','gene set / pathway','MTLE overall/HS','mouse','intrahippocampal and intra-amygdala kainate','post-hyperacute/intermediate–chronic','conserved/increased',None,None,'Fig. 2b,c,f; Fig. 3b; Fig. 4a,c','Results and Discussion','Human MTLE showed excessive gliogenesis; kainate models showed positive gliogenesis trends after hyperacute phase.'),
('synaptic plasticity','neuronal synaptic plasticity','gene set / pathway','MTLE overall','mouse','intrahippocampal kainate','all phases','conserved/decreased',None,None,'Fig. 2b,c,f; Fig. 4c','Results: human analysis and representative models','Synaptic plasticity was down in human MTLE and generally negative in intrahippocampal kainate; PPS short-term plasticity differed.'),
('neurotransmission','GABAergic/glutamatergic synaptic transmission','gene set / pathway','MTLE overall','mouse','intrahippocampal kainate','all phases','conserved/decreased',None,None,'Fig. 2b–d; Fig. 4b–d','Results','Most neurotransmission terms were negative in human MTLE and intrahippocampal kainate.'),
('ion channels','voltage-gated ion-channel activity','gene set / pathway','MTLE overall','mouse','intracranial kainate','acute–chronic','mostly conserved/decreased',None,None,'Fig. 2b,d; Fig. 3b; Fig. 4b–d','Results','Most ion-channel terms were negative; intracranial kainate had relatively strong category correlations, with gene-level exceptions.'),
('neurogenesis','negative regulation of neurogenesis','gene set / pathway','MTLE overall','mouse','intrahippocampal kainate','post-hyperacute','conserved/increased inhibition',None,None,'Fig. 2b,c,f; Fig. 4c,f','Results','Human MTLE showed suppressed neurogenesis; kainate neuroblast/neurogenesis trends were broadly similar but term-specific.'),
('axonogenesis','positive regulation of axonogenesis','gene set / pathway','MTLE overall','mouse','intrahippocampal kainate','post-hyperacute','conserved/decreased',None,None,'Fig. 2b,f; Fig. 4c','Results','Positive axonogenesis was down in human MTLE and kainate, with an exception for negative regulation of axonogenesis.'),
('neuronal death','neuron apoptotic process/regulation','gene set / pathway','MTLE overall','mouse','intrahippocampal kainate','subacute/intermediate','broadly enriched; regulatory direction mixed',None,None,'Fig. 2b,c; Fig. 4a','Results and Discussion','Cell-death programs were enriched, but Kim noted negative-regulation terms exceeded positive-regulation terms in human MTLE.'),
('TNF signaling','TNF-mediated signaling and its regulation','gene set / pathway','MTLE overall','mouse','not isolated as one model result','subacute','negative regulation stronger in human',None,None,'Fig. 2b,c','Discussion','TNF was an a priori category; negative regulation had higher enrichment than positive regulation in human MTLE.'),
('kainate intermediate fidelity','whole-transcriptome and epileptogenesis signatures','model-level correlation','MTLE overall','mouse','M-KAI-IH-IPSI-A-IM; M-KAI-IA-IPSI-A-IM','intermediate','highest/high fidelity','Pearson log2FC correlation + shared DEGs',None,'Fig. 3a,b; Supplementary Figs. 11–12','Results','Intrahippocampal and intra-amygdala kainate intermediate models were among the highest-fidelity models; IH shared most DEGs.'),
('astrocytic fidelity','astrocyte deconvolution signature','cell-type signature','MTLE overall','mouse','IH/IA kainate','intermediate/chronic','highest cell-type correlations',None,None,'Supplementary Fig. 11b,c','Results','Astrocytes in intermediate/chronic intracranial kainate had the strongest cell-type correlations.'),
('HS-specific fidelity','whole-transcriptome DE signature','model-level correlation','MTLE-HS vs MTLE-non-HS','mouse','M-KAI-IH-IPSI-A-IM','intermediate','HS high; non-HS markedly low',None,None,'Fig. 5b; Supplementary Fig. 16','Results','Intrahippocampal kainate intermediate most closely resembled MTLE-HS, not MTLE-non-HS.'),
('PPS synaptic remodeling','ion-channel/synaptic-remodeling signature','model-level correlation','MTLE-non-HS and MTLE-HS','rat','R-PPS-A-DOFS','day of first seizure','model-specific enrichment',None,None,'Fig. 3; Fig. 4; Fig. 5','Results','Perforant-path stimulation showed synaptic remodeling and comparable HS/non-HS correlation.'),
('cross-species marker genes','IL1B, OSM, SERPINE1, KCNQ1, KCNH8, PTGS2, EGR2, SHANK3','individual gene','MTLE overall','mouse/rat','IH kainate and PPS','selected/all phases','mixed gene-specific concordance','log2FC',None,'Fig. 4d–f; Supplementary Fig. 15','Results','Inflammatory markers were often elevated; KCNQ1/KCNH8 tracked kainate; EGR2 and SHANK3 showed explicit model discordances.')]

# Exact Kim GO IDs are preferred. Broader mappings are explicitly labelled.
MAP=[
('neuroinflammation','inflammatory response','GO','GO:0006954','Inflammatory Response (GO:0006954)','exact','Kim Supplementary Data 1 exact GO term'),
('neuroinflammation','positive regulation inflammatory response','GO','GO:0050729','Positive Regulation of Inflammatory Response (GO:0050729)','exact','Kim Supplementary Data 1 exact GO term'),
('neuroinflammation','negative regulation inflammatory response','GO','GO:0050728','Negative Regulation of Inflammatory Response (GO:0050728)','exact','Kim Supplementary Data 1 exact GO term'),
('gliogenesis','positive regulation gliogenesis','GO','GO:0014015','Positive Regulation of Gliogenesis (GO:0014015)','exact','Kim exact GO term and stated result'),
('gliogenesis','gliogenesis','GO','GO:0042063','Gliogenesis (GO:0042063)','exact','Kim Supplementary Data 1 exact GO term'),
('synaptic plasticity','neuronal synaptic plasticity','GO','GO:0048168','Regulation of Neuronal Synaptic Plasticity (GO:0048168)','exact','Kim Supplementary Data 1 exact GO term'),
('synaptic plasticity','long-term synaptic plasticity','GO','GO:0048169','Regulation of Long-Term Neuronal Synaptic Plasticity (GO:0048169)','exact','Kim Supplementary Data 1 exact GO term'),
('synaptic plasticity','short-term synaptic plasticity','GO','GO:0048172','Regulation of Short-Term Neuronal Synaptic Plasticity (GO:0048172)','exact','Kim Supplementary Data 1 exact GO term'),
('neurotransmission','GABAergic transmission','GO','GO:0051932','Synaptic Transmission, GABAergic (GO:0051932)','exact','Kim Supplementary Data 1 exact GO term'),
('neurotransmission','glutamatergic transmission','GO','GO:0035249','Synaptic Transmission, Glutamatergic (GO:0035249)','exact','Kim Supplementary Data 1 exact GO term'),
('ion channels','voltage-gated channel activity','GO','GO:0005244','Voltage-Gated Ion Channel Activity (GO:0005244)','parent/child ontology relationship','Kim used three child voltage-gated channel terms absent from tested Bridge sets'),
('neurogenesis','negative regulation neurogenesis','GO','GO:0050768','Negative Regulation of Neurogenesis (GO:0050768)','exact','Kim exact GO term and stated result'),
('axonogenesis','positive regulation axonogenesis','GO','GO:0050772','Positive Regulation of Axonogenesis (GO:0050772)','exact','Kim exact GO term and stated result'),
('neuronal death','neuron apoptosis','GO','GO:0051402','Neuron Apoptotic Process (GO:0051402)','exact','Kim Supplementary Data 1 exact GO term'),
('neuronal death','positive regulation neuron apoptosis','GO','GO:0043525','Positive Regulation of Neuron Apoptotic Process (GO:0043525)','exact','Kim Supplementary Data 1 exact GO term'),
('neuronal death','negative regulation neuron apoptosis','GO','GO:0043524','Negative Regulation of Neuron Apoptotic Process (GO:0043524)','exact','Kim Supplementary Data 1 exact GO term'),
('TNF signaling','TNF-mediated signaling','GO','GO:0033209','Tumor Necrosis Factor-Mediated Signaling Pathway (GO:0033209)','exact','Kim Supplementary Data 1 exact GO term'),
('TNF signaling','positive regulation TNF signaling','GO','GO:1903265','Positive Regulation of Tumor Necrosis Factor-Mediated Signaling Pathway (GO:1903265)','exact','Kim Supplementary Data 1 exact GO term'),
('TNF signaling','negative regulation TNF signaling','GO','GO:0010804','Negative Regulation of Tumor Necrosis Factor-Mediated Signaling Pathway (GO:0010804)','exact','Kim Supplementary Data 1 exact GO term'),
('TNF signaling','TNF/NF-kB hallmark','Hallmark','HALLMARK_TNFA_SIGNALING_VIA_NFKB','TNF-alpha Signaling via NF-kB','conceptual related term','Related inflammatory TNF/NF-kB program; not Kim exact GO definition'),
('kainate intermediate fidelity','model correlation',None,None,None,'no valid mapping','Sample/model-level claim, not a pathway'),
('astrocytic fidelity','cell-type correlation',None,None,None,'no valid mapping','Cell-type claim unavailable in Bridge pathway tables'),
('HS-specific fidelity','subtype correlation',None,None,None,'no valid mapping','Strict Bridge contrast does not separate HS'),
('PPS synaptic remodeling','rat PPS model',None,None,None,'no valid mapping','Primary Bridge benchmark excludes rat/PPS'),
('cross-species marker genes','individual genes',None,None,None,'no valid mapping','Evaluated in gene-level table, not pathway mapping')]

def assess_context(q):
 if q.empty:return 'not testable'
 if (q.conserved_rank_q<.05).any():return 'match'
 if (q.divergent_rank_q<.05).any():return 'opposite'
 return 'no evidence'
def assess_ig(q):
 if q.empty:return 'not testable'
 if (q.positive_q<.05).any():return 'match'
 if (q.negative_q<.05).any():return 'opposite'
 return 'no evidence'

def main():
 a=argparse.ArgumentParser();a.add_argument('--benchmark-root',type=Path,required=True);x=a.parse_args();b=x.benchmark_root;o=b/'results/kim_external_validation';f=b/'figures/kim_external_validation';o.mkdir(parents=True,exist_ok=True);f.mkdir(parents=True,exist_ok=True)
 refcols=['kim_theme','kim_specific_term','evidence_level','human_condition','rodent_species','rodent_model','rodent_phase','kim_direction','kim_statistic','kim_p_or_q','kim_figure_table','kim_source_location','kim_summary']
 ref=pd.DataFrame(REF,columns=refcols);ref.to_csv(o/'kim_reference_findings.csv',index=False)
 mp=pd.DataFrame(MAP,columns=['kim_theme','kim_term','bridge_database','bridge_term_id','bridge_term_name','mapping_type','mapping_rationale']);mp.to_csv(o/'kim_to_bridge_term_mapping.csv',index=False)
 ctx=pd.read_csv(b/'results/pathway_conservation_results.csv').query("layer=='L12'");ig=pd.read_csv(b/'results/exposure_extension/ig_pathway_conservation.csv').query("analysis=='conserved_ig'")
 cr=[];ir=[]
 for r in mp.itertuples():
  for ph in PHASES:
   cq=ctx[(ctx.mouse_phase==ph)&(ctx.term==r.bridge_term_name)] if pd.notna(r.bridge_term_name) else ctx.iloc[0:0]
   iq=ig[(ig.mouse_phase==ph)&(ig.term==r.bridge_term_name)] if pd.notna(r.bridge_term_name) else ig.iloc[0:0]
   if cq.empty:cr.append(dict(kim_theme=r.kim_theme,kim_term=r.kim_term,bridge_term_name=r.bridge_term_name,mouse_phase=ph,layer='L12',mapping_type=r.mapping_type,assessment='not testable'))
   else:
    z=cq.iloc[0];cr.append(dict(kim_theme=r.kim_theme,kim_term=r.kim_term,bridge_term_name=r.bridge_term_name,mouse_phase=ph,layer='L12',mapping_type=r.mapping_type,mean_contextual_cosine=z.mean_contextual_cosine,rank_z=z.rank_z,nominal_conserved_p=z.conserved_rank_p,nominal_divergent_p=z.divergent_rank_p,conserved_q=z.conserved_rank_q,divergent_q=z.divergent_rank_q,assessment=assess_context(cq)))
   if iq.empty:ir.append(dict(kim_theme=r.kim_theme,kim_term=r.kim_term,bridge_term_name=r.bridge_term_name,mouse_phase=ph,analysis='conserved_ig',mapping_type=r.mapping_type,assessment='not testable'))
   else:
    z=iq.iloc[0];ir.append(dict(kim_theme=r.kim_theme,kim_term=r.kim_term,bridge_term_name=r.bridge_term_name,mouse_phase=ph,analysis='conserved_ig',mapping_type=r.mapping_type,mean_score=z.mean_score,rank_z=z.rank_z,positive_p=z.positive_p,negative_p=z.negative_p,positive_q=z.positive_q,negative_q=z.negative_q,assessment=assess_ig(iq)))
 cr=pd.DataFrame(cr);ir=pd.DataFrame(ir);cr.to_csv(o/'contextual_kim_validation.csv',index=False);ir.to_csv(o/'ig_kim_validation.csv',index=False)
 de=pd.read_csv(b/'results/exposure_extension/de_signature_cross_species.csv');dr=[]
 for t in ref.kim_theme:
  for z in de.itertuples():dr.append(dict(kim_theme=t,mouse_phase=z.mouse_phase,genes=z.genes,whole_gene_pearson=z.pearson,gene_identity_permutation_p=z.gene_identity_permutation_p,bootstrap_ci_low=z.bootstrap_ci_low,bootstrap_ci_high=z.bootstrap_ci_high,assessment='global discordance' if z.pearson<0 and z.gene_identity_permutation_p<.05 else 'no global correspondence',note='Whole-gene statistic; not pathway-specific evidence'))
 pd.DataFrame(dr).to_csv(o/'de_kim_validation.csv',index=False)
 # Theme is the unit: support if any pre-mapped exact/near/ontology term passes original FDR.
 reps=[];phase=[]
 for t in ref.kim_theme:
  tm=mp[mp.kim_theme.eq(t)]
  # Conceptual mappings are displayed but cannot establish replication.
  tc=cr[(cr.kim_theme==t)&(cr.mapping_type!='conceptual related term')];ti=ir[(ir.kim_theme==t)&(ir.mapping_type!='conceptual related term')]
  testable=tc.assessment.ne('not testable').any() or ti.assessment.ne('not testable').any()
  cs=(tc.assessment=='match').any();io=(ti.assessment=='opposite').any();isup=(ti.assessment=='match').any();co=(tc.assessment=='opposite').any()
  status='not testable' if not testable else ('replicated' if cs and isup and not(co or io) else 'partial replication' if cs or isup else 'opposite result' if co or io else 'no evidence')
  reps.append(dict(kim_theme=t,kim_reported=True,testable=testable,contextual_supports=cs,ig_supports=isup,both_support=cs and isup,direction_consistent=not(co or io),overall_correspondence=status,mapped_terms=int(tm.bridge_term_name.notna().sum()),contextual_significant_terms=int(tc.assessment.eq('match').sum()),ig_significant_terms=int(ti.assessment.eq('match').sum()),opposed=co or io))
  for ph in PHASES:
   cp=tc[tc.mouse_phase.eq(ph)];ip=ti[ti.mouse_phase.eq(ph)];phase.append(dict(kim_theme=t,mouse_phase=ph,kim_reported_phase=ref.loc[ref.kim_theme.eq(t),'rodent_phase'].iloc[0],contextual_assessment='not testable' if cp.empty else ('match' if cp.assessment.eq('match').any() else 'opposite' if cp.assessment.eq('opposite').any() else 'no evidence'),ig_assessment='not testable' if ip.empty else ('match' if ip.assessment.eq('match').any() else 'opposite' if ip.assessment.eq('opposite').any() else 'no evidence')))
 rep=pd.DataFrame(reps);rep.to_csv(o/'independent_bridge_replication.csv',index=False);pd.DataFrame(phase).to_csv(o/'phase_correspondence.csv',index=False)
 # Individual genes explicitly discussed by Kim.
 genes=['IL1B','OSM','SERPINE1','KCNQ1','KCNH8','PTGS2','EGR2','SHANK3'];gm=pd.read_csv(b/'results/contextual_gene_shift_metrics.csv').query("layer=='L12'");ga=pd.read_csv(b/'results/exposure_extension/ig_gene_attributions.csv');gd=pd.read_csv(b/'results/exposure_extension/de_signature_gene_effects.csv');gr=[]
 for gene in genes:
  for ph in PHASES:
   c=gm[(gm.gene==gene)&(gm.mouse_phase==ph)];i=ga[(ga.gene==gene)&(ga.mouse_phase==ph)];hh=gd[(gd.gene.str.upper()==gene)&(gd.species=='human')];mm=gd[(gd.gene.str.upper()==gene)&(gd.species=='mouse')&(gd.phase==ph)]
   gr.append(dict(gene=gene,mouse_phase=ph,kim_gene_claim='reported selected cross-species trajectory',contextual_cosine=np.nan if c.empty else c.iloc[0].contextual_shift_cosine,contextual_q=np.nan if c.empty else c.iloc[0].correspondence_q,contextual_category='not in Bridge vocabulary' if c.empty else c.iloc[0].category,human_ig=np.nan if i.empty else i.iloc[0].human_ig,mouse_ig=np.nan if i.empty else i.iloc[0].mouse_ig,ig_signed_agreement=np.nan if i.empty else i.iloc[0].signed_agreement,human_de_log2fc=np.nan if hh.empty else hh.iloc[0].log2FoldChange,mouse_de_log2fc=np.nan if mm.empty else mm.iloc[0].log2FoldChange,human_de_q=np.nan if hh.empty else hh.iloc[0].padj,mouse_de_q=np.nan if mm.empty else mm.iloc[0].padj,assessment='unresolved' if c.empty or c.iloc[0].correspondence_q>=.05 else ('directionally consistent' if c.iloc[0].contextual_shift_cosine>0 else 'inconsistent')))
 pd.DataFrame(gr).to_csv(o/'gene_level_kim_validation.csv',index=False)
 # Publication-ready one-row-per-theme synthesis; exact/ontology mappings only
 # establish replication, while conceptual mappings remain visible in detail files.
 central=[]
 for rr in rep.itertuples():
  kc=cr[(cr.kim_theme==rr.kim_theme)&(cr.mapping_type!='conceptual related term')];ki=ir[(ir.kim_theme==rr.kim_theme)&(ir.mapping_type!='conceptual related term')]
  bc=None
  if kc.conserved_q.notna().any():
   cix=kc.conserved_q.idxmin();dix=kc.divergent_q.idxmin();bc=kc.loc[cix] if kc.loc[cix,'conserved_q']<=kc.loc[dix,'divergent_q'] else kc.loc[dix]
  bi=None
  if ki.positive_q.notna().any():
   pix=ki.positive_q.idxmin();nix=ki.negative_q.idxmin();bi=ki.loc[pix] if ki.loc[pix,'positive_q']<=ki.loc[nix,'negative_q'] else ki.loc[nix]
  kr=ref[ref.kim_theme.eq(rr.kim_theme)].iloc[0]
  central.append(dict(kim_theme=rr.kim_theme,kim_evidence_level=kr.evidence_level,kim_phase_model=f'{kr.rodent_model}; {kr.rodent_phase}',kim_direction=kr.kim_direction,
   contextual_result='not testable' if bc is None else f"{'match' if rr.contextual_supports else ('opposite' if rr.opposed else 'no evidence')}; best directional q={min(bc.conserved_q,bc.divergent_q):.3g} ({bc.mouse_phase})",
   contextual_best_q=np.nan if bc is None else min(bc.conserved_q,bc.divergent_q),contextual_best_phase='' if bc is None else bc.mouse_phase,
   ig_result='not testable' if bi is None else f"{'match' if rr.ig_supports else 'no evidence'}; best directional q={min(bi.positive_q,bi.negative_q):.3g} ({bi.mouse_phase})",ig_best_q=np.nan if bi is None else min(bi.positive_q,bi.negative_q),ig_best_phase='' if bi is None else bi.mouse_phase,
   de_result='acute/intermediate significantly negative whole-gene Pearson; chronic null',overall_correspondence=rr.overall_correspondence))
 pd.DataFrame(central).to_csv(o/'kim_validation_summary.csv',index=False)
 rep.overall_correspondence.value_counts().rename_axis('category').reset_index(name='themes').to_csv(o/'kim_validation_counts.csv',index=False)
 # Categorical heatmap at theme x method/phase; Kim column denotes a published reference, not direction.
 mat=[]
 for t in ref.kim_theme:
  row={'theme':t,'Kim published':3}
  for ph in PHASES:
   for label,tab in [('Contextual',cr),('IG',ir)]:
    q=tab[(tab.kim_theme==t)&(tab.mouse_phase==ph)&(tab.mapping_type!='conceptual related term')];a='not testable' if q.empty else ('match' if q.assessment.eq('match').any() else 'opposite' if q.assessment.eq('opposite').any() else 'no evidence' if q.assessment.ne('not testable').any() else 'not testable');row[f'{label} {ph}']={'opposite':-1,'no evidence':0,'match':1,'not testable':np.nan}[a]
   q=pd.DataFrame(dr);z=q[(q.kim_theme==t)&(q.mouse_phase==ph)].iloc[0];row[f'DE {ph}']=-1 if z.assessment=='global discordance' else 0
  mat.append(row)
 hm=pd.DataFrame(mat).set_index('theme');sns.set_theme(style='white',context='talk');plt.figure(figsize=(18,9));sns.heatmap(hm,cmap=sns.color_palette(['#b2182b','#eeeeee','#2166ac','#542788'],as_cmap=True),vmin=-1,vmax=3,linewidths=.5,cbar_kws={'label':'-1 opposite, 0 no evidence, 1 match, 3 Kim reported'},mask=hm.isna());plt.tight_layout();plt.savefig(f/'kim_bridge_validation_heatmap.png',dpi=240);plt.savefig(f/'kim_bridge_validation_heatmap.pdf');plt.close()
 cats=[]
 for r in rep.itertuples():cats.append('both' if r.both_support else 'contextual only' if r.contextual_supports else 'IG only' if r.ig_supports else 'opposed' if r.opposed else 'unresolved')
 q=pd.Series(cats).value_counts().reindex(['contextual only','IG only','both','opposed','unresolved'],fill_value=0);plt.figure(figsize=(9,5));sns.barplot(x=q.index,y=q.values,hue=q.index,legend=False,palette=['#4c78a8','#f58518','#54a24b','#e45756','#bab0ac']);plt.ylabel('Pre-specified Kim themes');plt.xticks(rotation=25,ha='right');plt.tight_layout();plt.savefig(f/'kim_bridge_validation_summary.png',dpi=240);plt.savefig(f/'kim_bridge_validation_summary.pdf');plt.close()
 (o/'validation_provenance.json').write_text(json.dumps({'reference_freeze':'Kim paper, Methods, Supplementary Information and Supplementary Data 1 read before Bridge lookup','bridge_outputs':'existing frozen tables only','significance':'original table-wise BH q<0.05','theme_unit':'one pre-specified Kim biological theme; multiple GO descendants do not count as multiple replications','definitions':{'exact replication':'same entity/program, direction, compatible phase/model','biological replication':'same program/direction without exact genes','partial replication':'one Bridge view or incomplete phase/model agreement','opposite result':'significant Bridge divergence where Kim reported correspondence','no evidence':'mapped and nonsignificant','not testable':'no defensible mapping/current contrast'}},indent=2)+'\n')
 print(rep.to_string(index=False))
if __name__=='__main__':main()
