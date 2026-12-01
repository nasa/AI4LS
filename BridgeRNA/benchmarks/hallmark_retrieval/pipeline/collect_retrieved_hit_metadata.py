#!/usr/bin/env python3
"""Collect available source metadata for fixed retrieved hits, without classifying them."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
import argparse,hashlib,json,re,sqlite3,time
import h5py,numpy as np,pandas as pd,requests

B=Path(__file__).resolve().parents[1];REPO=B.parents[1]

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def safe(x):
 if isinstance(x,bytes):return x.decode('utf-8',errors='replace')
 if isinstance(x,np.ndarray):return [safe(v) for v in x]
 if isinstance(x,np.generic):return safe(x.item())
 if isinstance(x,float) and not np.isfinite(x):return None
 return x

def dumps(x):return json.dumps(x,ensure_ascii=False,allow_nan=False)

def parse(text,kind):
 fields=defaultdict(list)
 for line in text.splitlines():
  match=re.match(r'!'+kind+r'_([^=]+)\s*=\s*(.*)',line)
  if match:fields[match[1].strip()].append(match[2].strip())
 return dict(fields)

def geo_record(accession,cache):
 kind='Sample' if accession.startswith('GSM') else 'Series'
 tag='SAMPLE' if kind=='Sample' else 'SERIES'
 url=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}&targ=self&form=text&view=quick'
 path=cache/f'{accession}.txt';origin='existing GEO quick-record cache';error=''
 if not path.exists():
  for attempt in range(3):
   try:
    time.sleep(.36)
    r=requests.get(url,timeout=30,headers={'User-Agent':'BridgeRNA-fixed-retrieval-metadata-collection/1.0'})
    r.raise_for_status();text=r.content.decode('utf-8',errors='replace')
    if f'^{tag} = {accession}' not in text:raise ValueError('Wrong or incomplete GEO record')
    path.write_text(text);origin='GEO downloaded during metadata collection';error='';break
   except Exception as e:error=str(e);time.sleep(attempt+1)
 if path.exists():
  text=path.read_text(errors='replace')
  if f'^{tag} = {accession}' not in text:error='Cached record accession mismatch'
  fields=parse(text,kind)
 else:fields={}
 return {'accession':accession,'url':url,'cache_origin':origin,'record_sha256':sha(path) if path.exists() else None,'fetch_error':error or None,'fields':fields}

def jsonl(path,rows):
 with path.open('w') as f:
  for row in rows:f.write(dumps(row)+'\n')

def main(args):
 source=args.hits.resolve();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True);args.cache_dir.mkdir(parents=True,exist_ok=True)
 started=time.monotonic();logpath=out/'run.log'
 def log(s):
  print(s,flush=True)
  with logpath.open('a') as f:f.write(s+'\n')
 log('Collect source metadata only; fixed retrieval ranks and scores. Estimate 3–10 minutes depending on GEO cache/network.')
 original_sha=sha(source);hits=pd.read_csv(source).fillna('')
 keys=['query_cancer','rank','gsm','similarity','study_group_id'];frozen=hits[keys].copy()
 assert len(hits)==100*hits.query_cancer.nunique() and not hits.duplicated(['query_cancer','gsm']).any()
 for cancer,z in hits.groupby('query_cancer'):assert len(z)==z.gsm.nunique()==z.study_group_id.nunique()==100
 hits[['query_cancer','rank','gsm','series_id','study_group_id']].to_csv(out/'frozen_metadata_collection_manifest.csv',index=False)
 gsms=sorted(set(hits.gsm));wanted=set(gsms)
 h5path=REPO/f'data/archs4/{args.species}_gene_v2.5.h5'
 with h5py.File(h5path,'r') as h:
  g=h['meta/samples'];ids=g['geo_accession'].asstr()[:]
  indices=np.array([i for i,s in enumerate(ids) if s in wanted]);assert len(indices)==len(gsms)
  selected_ids=[ids[i] for i in indices];raw={s:{} for s in gsms}
  field_rows=[]
  for field in g.keys():
   dataset=g[field];assert dataset.shape[0]==len(ids),(field,dataset.shape)
   values=dataset[indices]
   for gsm,value in zip(selected_ids,values):raw[gsm][field]=safe(value)
   field_rows.append({'source':'ARCHS4 H5 meta/samples','field':field,'dtype':str(dataset.dtype),'samples_with_value':sum(raw[gsm][field] not in [None,''] for gsm in gsms)})
 expected_organism={'human':'Homo sapiens','mouse':'Mus musculus'}[args.species]
 assert all(raw[gsm]['organism_ch1']==expected_organism for gsm in gsms), 'Selected sample species differs from requested source'
 h5_digest=hashlib.sha256(dumps(raw).encode()).hexdigest()
 pd.DataFrame([{'gsm':gsm,**fields} for gsm,fields in raw.items()]).to_csv(out/'archs4_all_sample_fields.csv',index=False)
 log(f'Extracted all {len(field_rows)} ARCHS4 sample fields for {len(gsms)} unique GSMs; no expression data read.')
 # Snapshot all existing per-sample SQLite tables, retaining source/annotation
 # provenance and one-to-many rows rather than choosing a preferred annotation.
 sqlpath=REPO/'data/archs4/bridge_metadata.sqlite'
 connection=sqlite3.connect(f'file:{sqlpath}?mode=ro',uri=True);connection.execute('BEGIN')
 tables=[r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
 sql={};sqlschemas={};coverage=[]
 placeholders=','.join('?' for _ in gsms)
 for table in tables:
  schema=connection.execute(f'PRAGMA table_info("{table}")').fetchall();columns=[r[1] for r in schema]
  if 'gsm' not in columns:continue
  frame=pd.read_sql_query(f'SELECT * FROM "{table}" WHERE gsm IN ({placeholders})',connection,params=gsms)
  frame=frame.astype(object).where(frame.notna(),None);sql[table]=frame;sqlschemas[table]=schema
  frame.to_csv(out/f'local_sqlite_{table}.csv',index=False)
  coverage.append({'source':'local SQLite','record_type':table,'requested':len(gsms),'available':frame.gsm.nunique() if len(frame) else 0,'rows':len(frame)})
 per_gsm={s:{} for s in gsms}
 for table,frame in sql.items():
  for gsm,z in frame.groupby('gsm',sort=False):per_gsm[gsm][table]=z.to_dict('records')
 # GEO samples: parse every !Sample_ field, including numbered supplementary
 # links, protocols, descriptions, repeated characteristics and relations.
 samples={}
 for i,gsm in enumerate(gsms,1):
  samples[gsm]=geo_record(gsm,args.cache_dir)
  if i%20==0 or i==len(gsms):
   elapsed=time.monotonic()-started;rate=i/max(elapsed,.001)
   log(f'GEO samples {i}/{len(gsms)}; elapsed {elapsed:.0f}s; rate {rate:.2f}/s; ETA {(len(gsms)-i)/rate:.0f}s plus study records')
 gses=set()
 for value in hits.series_id:gses.update(re.findall(r'\bGSE\d+\b',str(value)))
 for record in samples.values():
  for value in record['fields'].get('series_id',[]):gses.update(re.findall(r'\bGSE\d+\b',value))
 # Include every linked component GSE already retained by the corrected panel.
 for value in hits.component_gse_accessions:gses.update(re.findall(r'\bGSE\d+\b',str(value)))
 studies={}
 for i,gse in enumerate(sorted(gses),1):
  studies[gse]=geo_record(gse,args.cache_dir)
  if i%50==0 or i==len(gses):log(f'GEO studies {i}/{len(gses)}; elapsed {time.monotonic()-started:.0f}s')
 study_sql=[]
 if 'studies' in tables:
  names=sorted(gses)
  frame=pd.read_sql_query('SELECT * FROM studies WHERE gse IN ('+','.join('?' for _ in names)+')',connection,params=names)
  frame=frame.astype(object).where(frame.notna(),None);frame.to_csv(out/'local_sqlite_studies.csv',index=False)
  study_sql=frame.to_dict('records')
 connection.rollback();connection.close()
 jsonl(out/'geo_samples_all_fields.jsonl',samples.values());jsonl(out/'geo_studies_all_fields.jsonl',studies.values())
 jsonl(out/'samples_all_sources.jsonl',({'gsm':gsm,'archs4':raw[gsm],'geo_sample':samples[gsm],'local_sqlite':per_gsm[gsm]} for gsm in gsms))
 # Flatten all fetched GEO fields for inspection while preserving exact arrays
 # in JSONL. Never flatten source namespaces together or replace raw values.
 geo_fields=sorted({key for rec in samples.values() for key in rec['fields']})
 wide=[]
 for gsm in gsms:
  r={'gsm':gsm,**{'archs4_'+k:v for k,v in raw[gsm].items()},'geo_sample_url':samples[gsm]['url'],'geo_sample_record_sha256':samples[gsm]['record_sha256'],'geo_sample_fetch_error':samples[gsm]['fetch_error']}
  for field in geo_fields:r['geo_sample_'+field]=' | '.join(samples[gsm]['fields'].get(field,[]))
  for table in sql:r['local_sqlite_'+table+'_json']=dumps(per_gsm[gsm].get(table,[]))
  r['geo_sample_all_fields_json']=dumps(samples[gsm]['fields'])
  memberships=set(re.findall(r'\bGSE\d+\b',raw[gsm].get('series_id','')))
  for v in samples[gsm]['fields'].get('series_id',[]):memberships.update(re.findall(r'\bGSE\d+\b',v))
  r['geo_study_accessions']=';'.join(sorted(memberships))
  r['geo_study_titles']=' | '.join(f'{g}: '+ ' | '.join(studies[g]['fields'].get('title',[])) for g in sorted(memberships) if g in studies)
  r['geo_study_summaries']=' | '.join(f'{g}: '+ ' | '.join(studies[g]['fields'].get('summary',[])) for g in sorted(memberships) if g in studies)
  r['geo_study_overall_designs']=' | '.join(f'{g}: '+ ' | '.join(studies[g]['fields'].get('overall_design',[])) for g in sorted(memberships) if g in studies)
  # All study fields are available through the accession-keyed companion JSONL.
  r['geo_study_full_records_file']='geo_studies_all_fields.jsonl'
  wide.append(r)
 enriched=hits.merge(pd.DataFrame(wide),on='gsm',validate='many_to_one',sort=False)
 pd.testing.assert_frame_equal(frozen,enriched[keys],check_exact=True)
 rename={c:'prior_screen_'+c for c in enriched.columns if c in ['metadata_group','metadata_group_rule'] or c.startswith('metadata_tag_')}
 enriched=enriched.rename(columns=rename)
 enriched['classification_status']='Not curated; prior_screen fields are provisional keyword labels with known errors'
 enriched.to_csv(out/'all_hits_metadata.csv',index=False)
 for cancer,z in enriched.groupby('query_cancer'):z.to_csv(out/f'{cancer}_hits_metadata.csv',index=False)
 for field in geo_fields:field_rows.append({'source':'GEO sample quick record','field':field,'dtype':'list of strings; exact lists in JSONL','samples_with_value':sum(bool(rec['fields'].get(field)) for rec in samples.values())})
 pd.DataFrame(field_rows).to_csv(out/'sample_field_inventory.csv',index=False)
 errors=[{'accession':r['accession'],'error':r['fetch_error']} for r in list(samples.values())+list(studies.values()) if r['fetch_error']]
 pd.DataFrame(errors,columns=['accession','error']).to_csv(out/'fetch_errors.csv',index=False)
 coverage+=[{'source':'GEO','record_type':'sample','requested':len(gsms),'available':sum(bool(r['fields']) and not r['fetch_error'] for r in samples.values()),'rows':len(samples)}, {'source':'GEO','record_type':'study','requested':len(gses),'available':sum(bool(r['fields']) and not r['fetch_error'] for r in studies.values()),'rows':len(studies)}]
 pd.DataFrame(coverage).to_csv(out/'source_coverage.csv',index=False)
 # Store a digest of exact selected SQLite exports, not the live WAL database
 # file, so collection remains auditable if other processes update it later.
 provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'species':args.species,'source_hits':str(source),'source_hits_sha256':original_sha,'script_sha256':sha(__file__),'archs4_h5_path':str(h5path),'archs4_metadata_fields':list(next(iter(raw.values()))),'selected_archs4_metadata_sha256':h5_digest,'sqlite_source':str(sqlpath),'sqlite_schemas':sqlschemas,'sqlite_export_sha256':{f.name:sha(f) for f in out.glob('local_sqlite_*.csv')},'unique_samples':len(gsms),'hit_rows':len(hits),'study_records':len(studies),'fetch_failures':len(errors),'limitations':['All available fields from the listed sources, not an exhaustive search of publications or every linked repository','SQLite annotations retain their source and methods; they are not automatically verified clinical facts','Missing source records and fields remain missing, not normal/healthy','Cached GEO text is preserved, including any pre-existing encoding artifacts','No new scientific classifications or retrieval reranking performed']}
 (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 assert sha(source)==original_sha,'Input hit list modified'
 qa={'status':'passed' if not errors else 'partial: GEO fetch errors recorded','frozen_ranks_scores_groups_unchanged':True,'all_archs4_sample_fields_exported':True,'hit_rows':len(enriched),'unique_gsm':len(gsms),'geo_sample_fields':len(geo_fields),'geo_fetch_failures':len(errors),'classification_performed':False}
 (out/'qa.json').write_text(json.dumps(qa,indent=2)+'\n')
 (out/'README.md').write_text('''# Complete available metadata for the corrected retrieval panels

Start with **all_hits_metadata.csv** (one row per query/hit), or the cancer-specific CSVs.
Rankings, similarity scores and study groups are unchanged. No disease/sample-type
classification was performed. Existing keyword annotations are explicitly prefixed
`prior_screen_`; they contain known errors and must not be treated as final labels.

- `archs4_*`: every original H5 `meta/samples` field for the selected GSMs.
- `geo_sample_*`: every parsed GEO sample metadata field, including protocols,
  descriptions, repeated characteristics, reanalysis/BioSample/SRA relations,
  and numbered supplementary-file links.
- `geo_study_*`: titles, summaries and designs plus accession links to complete
  study records in `geo_studies_all_fields.jsonl`.
- `local_sqlite_*_json`: all available rows from each local per-sample metadata
  table, including external annotations, source/evidence, conflicts and methods.
  These are retained as evidence, not reconciled into a single diagnosis.

`samples_all_sources.jsonl` preserves nested source records per unique GSM.
`geo_samples_all_fields.jsonl` and `geo_studies_all_fields.jsonl` retain every
parsed field as a list without losing repeated entries. `local_sqlite_*.csv`
provide the corresponding source-table snapshots, including study descriptions.
`sample_field_inventory.csv`, `source_coverage.csv`, `fetch_errors.csv`,
`provenance.json` and `qa.json` document coverage and limitations.

Study descriptions apply to the full source study; they do not establish the
condition or specimen type of a particular hit. Control can mean a culture or
experimental comparator, not necessarily a healthy donor. Missing metadata is
not evidence of normal tissue. Contact details are submitter metadata, not
patient contact information. Raw expression matrices and model inference are
not used. Full papers, SRA run tables and every supplementary file were not
exhaustively downloaded. GEO records may have changed since the ARCHS4 snapshot;
source namespaces and timestamps preserve those differences.
''')
 log(f'Done: {len(enriched)} hit rows, {len(gsms)} unique samples, {len(studies)} study records; {len(errors)} fetch errors. No classifications or rankings changed.')

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--hits',type=Path,default=B/'results/study_capped_retrieval_specimen_links/all_hits.csv')
 parser.add_argument('--output-dir',type=Path,default=B/'results/study_capped_retrieval_specimen_links/metadata')
 parser.add_argument('--cache-dir',type=Path,default=Path('/tmp/bridge-three-cancer-geo-cache'))
 parser.add_argument('--species',choices=['human','mouse'],default='human')
 main(parser.parse_args())
