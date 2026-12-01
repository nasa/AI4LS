
# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import sys,time,json,hashlib,os
os.environ['MPLCONFIGDIR']='/tmp/bridge-organ-matched-context-preview/mplconfig'
os.environ['NUMBA_CACHE_DIR']='/tmp/bridge-organ-matched-context-preview/numba'
import numpy as np,pandas as pd,torch,umap
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
ROOT = _RELEASE_ROOT;OUT=Path(__file__).resolve().parents[1]/'results/organ_matched_context_visualization'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'src'))
from bridgerna_benchmark_compat.model import load_expression_performer
start=time.monotonic()
def log(s):print(f'[{time.monotonic()-start:.1f}s] {s}',flush=True)
manifest=pd.read_csv(OUT/'sample_manifest.csv')
assert len(manifest)==400 and manifest.groupby(['dataset','context']).size().eq(20).all()
assert not manifest.duplicated(['dataset','sample_id']).any()
selected=pd.read_csv(ROOT/'benchmarks/representation_analysis/results/context_colored_gene_projections/visualized_genes.csv')
vocab=pd.read_csv(_external_asset('data/ensembl/canonical_genes.csv')).sort_values('token_id')
assert np.array_equal(vocab.iloc[selected.token_id].gene_symbol.astype(str).str.upper().to_numpy(),selected.gene.to_numpy())
assert len(selected)==500
layers={'L0_static':0,'L1_early':1,'L6_middle':6,'L12_final':12}
checkpoint=_external_asset('model/r7hnr92k/best_model.pt')
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=='f3491beaa697a0408dc1daeb6f8d648566bd46bafc6e44938d723e7ffc325541'
arrays={'GTEx':np.load(ROOT/'research/landmark_gene_sufficiency/work/gtex_model_log1p_tpm.npy',mmap_mode='r'),'TCGA':np.load(ROOT/'benchmarks/cancer_survival/work/ours_log1p_tpm.npy',mmap_mode='r')}
assert all(x.shape[1]==15165 for x in arrays.values())
contexts={d:manifest.loc[manifest.dataset.eq(d),'context'].unique().tolist() for d in arrays}
cache=OUT/'context_means.npz'
if cache.exists():
 log('Reusing temporary context means from this preview run')
 means=dict(np.load(cache))
else:
 torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(4)
 device=torch.device('cuda:0');model=load_expression_performer(checkpoint,_external_asset('model/r7hnr92k/config.json'),num_genes=15165,device=str(device))[0].eval()
 for p in model.parameters():p.requires_grad_(False)
 ids=torch.arange(15165,device=device);indices=torch.as_tensor(selected.token_id.to_numpy(),device=device)
 accum={(d,c,l):np.zeros((500,512),dtype=np.float64) for d in arrays for c in contexts[d] for l in layers}
 counts={(d,c):0 for d in arrays for c in contexts[d]}
 log('Estimate: 2–5 minutes frozen inference plus 1–3 minutes for projections; no training.')
 with torch.inference_mode():
  for number,row in enumerate(manifest.itertuples(index=False),1):
   expression=torch.as_tensor(np.array(arrays[row.dataset][int(row.matrix_row)],copy=True)[None],device=device)
   assert expression.shape==(1,15165) and torch.isfinite(expression).all()
   states={'L0_static':model.gene_embedding(ids)}
   with torch.autocast(device_type='cuda',dtype=torch.float16):
    hidden=model.gene_embedding(ids).unsqueeze(0)+model.ree(expression)
    for depth,module in enumerate(model.layers,1):
     hidden=module(hidden)
     for name,target in layers.items():
      if depth==target:states[name]=hidden[0]
   for layer,state in states.items():accum[(row.dataset,row.context,layer)]+=state[indices].float().cpu().numpy()
   counts[row.dataset,row.context]+=1
   if number==1 or number%20==0:
    elapsed=time.monotonic()-start;log(f'Inference {number}/400; rate {number/elapsed:.2f}/s; ETA {(400-number)*elapsed/number:.0f}s')
 assert all(n==20 for n in counts.values())
 means={f'{d}|{c}|{l}':(value/20).astype(np.float32) for (d,c,l),value in accum.items()}
 np.savez(cache,**means)
 del model;torch.cuda.empty_cache()
manifest.to_csv(OUT/'sample_manifest.csv',index=False);selected.to_csv(OUT/'visualized_genes.csv',index=False)
rows=[]
for layer in layers:
 coord_file=OUT/f'{layer}_coordinates.csv'
 if coord_file.exists():rows.append(pd.read_csv(coord_file));continue
 blocks=[];metadata=[]
 for dataset in arrays:
  block=np.stack([means[f'{dataset}|{c}|{layer}'] for c in contexts[dataset]])
  residual=block-block.mean(0,keepdims=True)
  blocks.append(residual.reshape(-1,512))
  metadata.extend((dataset,c,g,layer) for c in contexts[dataset] for g in selected.gene)
 residual=np.vstack(blocks)
 if layer=='L0_static':
  assert np.allclose(residual,0,atol=1e-5);xy=np.zeros((len(residual),2))
 else:
  log(f'Joint PCA-50/UMAP: {layer}')
  pca=PCA(50,random_state=42).fit_transform(residual)
  xy=umap.UMAP(n_neighbors=30,min_dist=.1,metric='cosine',random_state=42).fit_transform(pca)
 frame=pd.DataFrame(metadata,columns=['dataset','context','gene','layer']);frame[['umap_1','umap_2']]=xy
 frame.to_csv(coord_file,index=False);rows.append(frame);log(f'Completed {layer}')
projection=pd.concat(rows,ignore_index=True);assert len(projection)==40000
projection.to_csv(OUT/'coordinates.csv',index=False)
for path in font_manager.findSystemFonts():
 if Path(path).name.lower().startswith('arial'):font_manager.fontManager.addfont(path)
plt.rcParams.update({'font.family':'Arial','font.size':7,'axes.labelsize':7,'axes.labelpad':2,'axes.linewidth':.5,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
fig=plt.figure(figsize=(183/25.4,82/25.4),layout='constrained');fig.get_layout_engine().set(w_pad=.025,h_pad=.025,wspace=.015,hspace=.04)
grid=fig.add_gridspec(2,5,width_ratios=[1,1,1,1,1.35])
# Reuse prior colors for retained tissues; give all ten organ pairs identical colors.
pairs=[('mammary gland','BRCA'),('sigmoid colon','COAD'),('cortex','GBM'),('liver','LIHC'),('lung','LUAD'),('stomach','STAD'),('pancreas','PAAD'),('ovary','OV'),('adrenal','ACC'),('testis','TGCT')]
indices={'mammary gland':0,'sigmoid colon':2,'cortex':1,'liver':3,'lung':4,'stomach':8,'pancreas':5,'ovary':6,'adrenal':7,'testis':9}
gtex={t:plt.get_cmap('tab10')(indices[t]) for t,c in pairs}
tcga={c:gtex[t] for t,c in pairs}
legend_order={'GTEx':[t for t,c in pairs],'TCGA':[c for t,c in pairs]}
for row,dataset in enumerate(arrays):
 for col,layer in enumerate(layers):
  ax=fig.add_subplot(grid[row,col]);q=projection[projection.dataset.eq(dataset)&projection.layer.eq(layer)]
  if layer=='L0_static':ax.scatter([0],[0],s=12,color='#777')
  else:
   for context in sorted(contexts[dataset]):
    part=q[q.context.eq(context)];ax.scatter(part.umap_1,part.umap_2,color=(gtex if dataset=='GTEx' else tcga)[context],s=.65,alpha=.4,linewidths=0)
  ax.set(xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[]);ax.set_box_aspect(1)
  if row==0:ax.set_title(['L0','L1','L6','L12'][col],fontsize=8,pad=4)
  if col==0:ax.annotate(dataset,xy=(0,.5),xycoords='axes fraction',xytext=(-26,0),textcoords='offset points',ha='center',va='center',rotation=90,fontsize=8,fontweight='bold')
 leg=fig.add_subplot(grid[row,4]);leg.set_axis_off();palette=gtex if dataset=='GTEx' else tcga
 handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=palette[c],markersize=3.5,markeredgewidth=.35,label=c.capitalize() if dataset=='GTEx' else c) for c in legend_order[dataset]]
 leg.legend(handles=handles,loc='center left',frameon=False,fontsize=7,borderaxespad=0,labelspacing=.4,handlelength=1,handletextpad=.4)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'organ_matched_context_shifts_umap.{ext}',dpi=300,bbox_inches=None)
plt.close(fig)
(OUT/'provenance.json').write_text(json.dumps({'samples_per_context':20,'total_samples':400,'genes':500,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'layers':layers,'source_manifest':str(OUT/'sample_manifest.csv'),'cohort_selection':str(OUT/'cohort_selection.json'),'organ_pairs':pairs,'method':'Mean raw token vectors across all 20 samples per context; subtract gene mean across contexts within cohort/layer; joint GTEx+TCGA PCA50/UMAP per layer','pca_seed':42,'umap':{'n_neighbors':30,'min_dist':.1,'metric':'cosine','seed':42},'status':'complete research visualization; report replacement is separate','limitations':'Organ correspondence is not cell-type matching or patient pairing; new visualization cohort differs from the original quantitative benchmark. Independent layouts by layer; visual separation is not an effect size; averaged contexts hide within-context heterogeneity'},indent=2)+'\n')
log('Saved preview PNG/SVG/PDF and provenance entirely in '+str(OUT))
