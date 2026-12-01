#!/usr/bin/env python3
"""Audit frozen BRCA/LUAD/HNSC Hallmark-centroid hits; never rerun retrieval.

Checks exact TCGA patient/specimen/aliquot/UUID aliases, quantized embedding
identity, metadata provenance, repeated-specimen candidates, and true GSE membership.
GEO evidence is descriptive: missing TCGA identifiers never establish independence.
"""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import argparse, hashlib, json, re, time
import h5py
import numpy as np
import pandas as pd
import requests

BENCH=Path(__file__).resolve().parents[1]
REPO=BENCH.parents[1]
ARCH=BENCH/'research_archive/tcga_archs4_state_retrieval/results'
OUT=BENCH/'results/three_cancer_hit_audit'
CANCERS=('BRCA','LUAD','HNSC')
GSE_RE=re.compile(r'\bGSE\d+\b',re.I)
TCGA_RE=re.compile(r'\bTCGA[-_][A-Z0-9]{2}[-_][A-Z0-9]{4}(?:[-_][A-Z0-9]+)*\b',re.I)
UUID_RE=re.compile(r'\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b',re.I)
MENTION=re.compile(r'\bTCGA\b|the cancer genome atlas',re.I)
REUSE=re.compile(r'(?:downloaded|retrieved|obtained|derived|imported|acquired).{0,100}(?:TCGA|the cancer genome atlas)|(?:TCGA|the cancer genome atlas).{0,100}(?:downloaded|retrieved|obtained|derived|imported|acquired)|TCGA (?:samples?|cohort|RNA.?seq)',re.I)
ORIGINAL=re.compile(r'(?:patients?|subjects?|donors?).{0,120}(?:recruited|enrolled|consented|underwent|collected|resected)|(?:collected|obtained|resected).{0,100}(?:patients?|subjects?|donors?)|informed consent|institutional review board|tumou?r specimens? (?:were )?acquired|(?:novel|independent|our).{0,30}cohort|(?:cell lines?|organoids?).{0,100}(?:treated|cultured|transfected|generated)|fresh.frozen.{0,60}patients?',re.I)
FIELDS=['sampleid','gdc_cases.submitter_id','gdc_cases.samples.submitter_id',
 'gdc_cases.samples.sample_id','gdc_cases.samples.portions.submitter_id',
 'gdc_cases.samples.portions.analytes.submitter_id',
 'gdc_cases.samples.portions.analytes.aliquots.submitter_id',
 'gdc_cases.samples.portions.analytes.aliquots.aliquot_id','gdc_cases.case_id','gdc_file_id']


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()


def norm(s):return str(s).strip().upper().replace('_','-')


def tokens(text):
 return set(norm(x) for pat in [TCGA_RE,UUID_RE] for x in pat.findall(str(text)))


def snippet(text,match):
 return text[max(0,match.start()-120):min(len(text),match.end()+200)] if match else ''


def series_fields(text):
 fields=defaultdict(list)
 for line in text.splitlines():
  m=re.match(r'!Series_([^=]+)\s*=\s*(.*)',line)
  if m:fields[m[1].strip()].append(m[2].strip())
 return {k:' | '.join(v) for k,v in fields.items()}


def cached_series_paths():
 p=REPO/'benchmarks/hallmark_retrieval/references/hallmark_state_retrieval_agent/results/luad_focused_audit/luad_geo_series_provenance_audit.csv'
 if not p.exists():return {}
 d=pd.read_csv(p)
 return {str(r.gse):Path(str(r.cached_quick_text)) for r in d.itertuples() if Path(str(r.cached_quick_text)).exists()}


def fetch(gse,cache,existing):
 path=cache/f'{gse}.txt';origin='audit cache'
 if not path.exists() and gse in existing:path=existing[gse];origin='previous LUAD provenance cache (read-only reuse)'
 url=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=quick'
 if not path.exists():
  last=None
  for attempt in range(3):
   try:
    time.sleep(.36)
    r=requests.get(url,timeout=30,headers={'User-Agent':'BridgeRNA-saved-retrieval-provenance-audit/1.0'})
    r.raise_for_status()
    if f'^SERIES = {gse}' not in r.text:raise ValueError('Not a GEO quick-series record')
    path.write_text(r.text);origin='GEO fetched during audit';break
   except Exception as e:last=e;time.sleep(attempt+1)
  if not path.exists():return '',url,'fetch failed',str(last),''
 text=path.read_text(errors='replace')
 assert f'^SERIES = {gse}' in text
 return text,url,origin,'',sha(path)


def query_aliases(q):
 rows=[]
 with h5py.File(REPO/'data/tcga/tcga_matrix.h5','r') as h:
  indices=q.h5_row.to_numpy(int)
  for field in FIELDS:
   if 'meta/'+field not in h:continue
   all_values=h['meta/'+field][:]
   if field=='sampleid':
    assert [norm(all_values[i].decode()) for i in indices]==q.sample_id.map(norm).tolist()
   for record,i in zip(q.itertuples(index=False),indices):
    raw=all_values[i];raw=raw.decode() if isinstance(raw,bytes) else str(raw)
    for token in tokens(raw):
     rows.append({'cohort':record.cohort,'matrix_row':record.matrix_row,'patient_id':record.patient_id,
                  'sample_id':record.sample_id,'alias_field':field,'alias_raw':raw,'alias_normalized':token})
 a=pd.DataFrame(rows).drop_duplicates()
 exact=defaultdict(set)
 for r in a.itertuples():exact[r.alias_normalized].add(r.patient_id)
 return a,exact


def identifier_matches(text,lookup):
 found=[]
 for token in tokens(text):
  patients=set(lookup.get(token,set()))
  if token.startswith('TCGA-'):patients.update(lookup.get(token[:12],set()))
  for patient in patients:found.append((token,patient))
 return sorted(set(found))


def embed_audit(hits,q,db):
 spec=_load_benchmark_json(REPO/'embeddings/archs4/embedding_manifest.json')
 path=REPO/f"embeddings/archs4/sample_embeddings.{spec['embedding_dtype']}.mmap"
 tcga_path=BENCH/'research_archive/bridge_hallmark_representation/work/tcga_embeddings.npy'
 z=np.load(tcga_path,mmap_mode='r');assert z.shape==(len(q),512) and np.isfinite(z).all()
 assert db.matrix_row.tolist()==list(range(len(db)))
 locations=pd.read_parquet(REPO/'embeddings/archs4/sample_locations.parquet')
 identity=hits[['gsm','archs4_row']].drop_duplicates('gsm').copy()
 identity['global_index']=db.iloc[identity.archs4_row.to_numpy(int)].global_index.to_numpy()
 identity=identity.merge(locations[['global_index','geo_accession']],on='global_index',validate='one_to_one')
 assert identity.gsm.eq(identity.geo_accession).all(), 'Current embedding store sample identity differs from frozen manifest'
 store=np.memmap(path,mode='r',dtype=spec['embedding_dtype'],shape=(spec['total_samples'],512))
 lookup=defaultdict(list)
 for row in range(len(q)):
  lookup[hashlib.sha256(np.asarray(z[row],dtype='<f2').tobytes()).hexdigest()].append(row)
 rows=[]
 vectors=[]
 for r in hits.drop_duplicates('gsm').itertuples():
  dbrow=db.iloc[int(r.archs4_row)];assert dbrow.gsm==r.gsm
  vec=np.asarray(store[int(dbrow.global_index)],dtype=np.float32);assert np.isfinite(vec).all()
  exact=lookup.get(hashlib.sha256(vec.astype('<f2').tobytes()).hexdigest(),[])
  vectors.append(vec)
  rows.append({'gsm':r.gsm,'archs4_matrix_row':int(r.archs4_row),'embedding_f16_sha256':hashlib.sha256(vec.astype('<f2').tobytes()).hexdigest(),
    'exact_quantized_tcga_embedding_matches':len(exact),
    'matching_tcga_patient_ids':';'.join(q.iloc[exact].patient_id.astype(str))})
 # Broad screen against every query patient, including patients outside the selected cancers.
 x=np.asarray(vectors,dtype=np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
 y=np.asarray(z,dtype=np.float32);y=y/np.linalg.norm(y,axis=1,keepdims=True)
 similarities=x@y.T
 for row,scores in zip(rows,similarities):
  index=int(scores.argmax());row.update(nearest_tcga_patient_id=q.iloc[index].patient_id,
   nearest_tcga_cohort=q.iloc[index].cohort,max_sample_embedding_cosine=float(scores[index]),
   near_identical_embedding_flag=bool(scores[index]>=.99999))
 return pd.DataFrame(rows),{'tcga_embedding_path':str(tcga_path.relative_to(REPO)),
  'tcga_embedding_sha256':sha(tcga_path),'archs4_embedding_file':str(path.relative_to(REPO)),
  'archs4_embedding_file_bytes':path.stat().st_size,
  'archs4_embedding_manifest_sha256':sha(REPO/'embeddings/archs4/embedding_manifest.json'),
  'identity_precision':'Both compared after float16 casting, little-endian contiguous row bytes',
  'near_identity_cosine_threshold':.99999}


def duplicate_candidates(hits):
 rows=[]
 for h in hits.itertuples():
  text=' '.join(str(getattr(h,c,'')) for c in ['title','source_name_ch1','characteristics_ch1'])
  gses=GSE_RE.findall(str(h.series_id))
  for field,value in re.findall(r'(?:^|[,;])\s*(patient|individual|subject id|tissue id|sample)\s*:\s*([^,;]+)',str(h.characteristics_ch1),re.I):
   for gse in gses:
    rows.append({'query_cancer':h.query_cancer,'rank':h.rank,'gsm':h.gsm,'series_id':h.series_id,
      'candidate_type':'Repeated within-series person/specimen label','candidate_key':gse+'|'+norm(field)+'|'+norm(value)})
  for label in set(re.findall(r'\bBC[.\-_]\d+\b',text,re.I)):
   rows.append({'query_cancer':h.query_cancer,'rank':h.rank,'gsm':h.gsm,'series_id':h.series_id,
    'candidate_type':'Repeated explicit BC specimen label across records','candidate_key':norm(label)})
  text_norm=re.sub(r'\s+',' ',text).strip().lower()
  rows.append({'query_cancer':h.query_cancer,'rank':h.rank,'gsm':h.gsm,'series_id':h.series_id,
    'candidate_type':'Identical title/source/characteristics','candidate_key':hashlib.sha256(text_norm.encode()).hexdigest()})
 d=pd.DataFrame(rows).drop_duplicates()
 counts=d.groupby(['candidate_type','candidate_key']).gsm.nunique()
 keys=set(counts[counts>1].index)
 return d[d.apply(lambda r:(r.candidate_type,r.candidate_key) in keys,axis=1)].sort_values(['candidate_type','candidate_key','gsm'])


def audit_full_geo_samples(gsms,cache,lookup,progress):
 rows=[]
 started=time.monotonic()
 for i,gsm in enumerate(sorted(set(gsms)),1):
  url=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm}&targ=self&form=text&view=quick'
  path=cache/f'{gsm}.txt';error=''
  if not path.exists():
   for attempt in range(3):
    try:
     time.sleep(.36)
     r=requests.get(url,timeout=30,headers={'User-Agent':'BridgeRNA-saved-retrieval-provenance-audit/1.0'})
     r.raise_for_status()
     if f'^SAMPLE = {gsm}' not in r.text:raise ValueError('Not a GEO quick-sample record')
     path.write_text(r.text);break
    except Exception as exc:error=str(exc);time.sleep(attempt+1)
  text=path.read_text(errors='replace') if path.exists() else ''
  if text:error=''
  fields=defaultdict(list)
  for line in text.splitlines():
   m=re.match(r'!Sample_([^=]+)\s*=\s*(.*)',line)
   if m:fields[m[1].strip()].append(m[2].strip())
  flat=lambda k:' | '.join(fields.get(k,[]))
  narrative=' '.join(value for values in fields.values() for value in values)
  narrative=re.sub(r'\s+',' ',narrative)
  matches=identifier_matches(narrative,lookup)
  mention_fields=[k for k,values in fields.items() if any(MENTION.search(value) for value in values)]
  methods_phrase=re.search(r'processed following the TCGA mRNA Analysis Pipeline|guidelines proposed for TCGA|following the standard pipeline established by The Cancer Genome Atlas',narrative,re.I)
  methods_only=bool(mention_fields) and set(mention_fields)<=set(['data_processing','extract_protocol_ch1']) and bool(methods_phrase) and not matches and not TCGA_RE.search(narrative) and not REUSE.search(narrative)
  row={'gsm':gsm,'geo_sample_url':url,'geo_sample_title':flat('title'),
   'geo_sample_source':flat('source_name_ch1'),'geo_sample_characteristics':flat('characteristics_ch1'),
   'geo_sample_tcga_mention_fields':';'.join(mention_fields),'tcga_methods_reference_only':methods_only,
   'tcga_mention_adjudication':('Processing-protocol reference, not evidence of TCGA sample reuse; independence remains unproven' if methods_only else 'Review required' if MENTION.search(narrative) else 'No TCGA mention detected'),
   'geo_sample_extract_protocol':flat('extract_protocol_ch1'),
   'geo_sample_description':flat('description'),'geo_sample_relations':flat('relation'),
   'geo_sample_supplementary_files':flat('supplementary_file'),'geo_sample_data_processing':flat('data_processing'),
   'geo_sample_series_id':flat('series_id'),'geo_sample_submission_date':flat('submission_date'),
   'geo_sample_update_date':flat('last_update_date'),'geo_sample_record_sha256':sha(path) if text else '',
   'geo_sample_all_fields_json':json.dumps(dict(fields),ensure_ascii=False),
   'geo_sample_query_aliases':';'.join(t for t,p in matches),
   'geo_sample_query_patients':';'.join(sorted(set(p for t,p in matches))),
   'geo_sample_tcga_mention':bool(MENTION.search(narrative)),
   'geo_sample_tcga_reuse_language':bool(REUSE.search(narrative)),
   'geo_sample_tcga_barcodes':';'.join(sorted(set(TCGA_RE.findall(narrative)))),
   'geo_sample_tcga_evidence':snippet(narrative,REUSE.search(narrative) or MENTION.search(narrative)),
   'geo_sample_fetch_error':error}
  rows.append(row)
  if i%25==0 or i==len(set(gsms)):
   elapsed=time.monotonic()-started;progress(f'Full GEO sample records {i}/{len(set(gsms))}; elapsed={elapsed:.1f}s; rate={i/max(elapsed,.001):.2f}/s; ETA={(len(set(gsms))-i)*elapsed/i:.1f}s')
 return pd.DataFrame(rows)


def main(cache):
 OUT.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
 start=time.monotonic();print(f'Audit {100*len(CANCERS)} frozen hits; metadata/identifier checks only, no model inference. GEO retrieval may take a few minutes.',flush=True)
 log=OUT/'run.log'
 def progress(msg):
  print(msg,flush=True)
  with log.open('a') as f:f.write(msg+'\n')
 source=ARCH/'top100_centroid_hallmark50_cosine.parquet'
 all_hits=pd.read_parquet(source);hits=all_hits[all_hits.query_cancer.isin(CANCERS)].sort_values(['query_cancer','rank']).copy()
 assert len(hits)==100*len(CANCERS) and hits.groupby('query_cancer').size().eq(100).all()
 assert not hits.duplicated(['query_cancer','gsm']).any()
 for _,part in hits.groupby('query_cancer'):assert part['rank'].tolist()==list(range(1,101))
 q=pd.read_parquet(ARCH/'tcga_query_manifest.parquet').sort_values('matrix_row').reset_index(drop=True)
 db=pd.read_parquet(ARCH/'archs4_query_database_manifest.parquet').sort_values('matrix_row').reset_index(drop=True)
 assert len(q)==9816 and q.patient_id.is_unique and q.matrix_row.tolist()==list(range(9816))
 for c in CANCERS:
  q[q.cohort.eq(c)].to_csv(OUT/f'{c}_query_samples.csv',index=False)
 aliases,lookup=query_aliases(q)
 aliases[aliases.cohort.isin(CANCERS)].to_csv(OUT/'query_identifier_aliases.csv',index=False)
 metadata_path=REPO/'data/manifests/archs4_sample_metadata_v2.5.parquet'
 metadata=pd.read_parquet(metadata_path);metadata=metadata[metadata.gsm.isin(hits.gsm)]
 assert metadata.gsm.is_unique and set(metadata.gsm)==set(hits.gsm)
 # Preserve the exact frozen retrieval metadata; enrich with additional canonical metadata fields.
 for col in ['title','source_name_ch1','characteristics_ch1']:
  check=hits[['gsm',col]].merge(metadata[['gsm',col]],on='gsm',suffixes=('_saved','_master'),validate='many_to_one')
  assert check[col+'_saved'].fillna('').eq(check[col+'_master'].fillna('')).all(),f'Metadata drift: {col}'
 extra=[c for c in metadata if c not in hits or c=='gsm']
 hits=hits.merge(metadata[extra],on='gsm',how='left',validate='many_to_one')
 hits['gsm_url']=hits.gsm.map(lambda x:f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={x}')
 memberships=[]
 for h in hits.itertuples():
  for gse in sorted(set(GSE_RE.findall(str(h.series_id)))):
   memberships.append({'query_cancer':h.query_cancer,'rank':h.rank,'gsm':h.gsm,'gse':gse,
       'gse_url':f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}'})
 member=pd.DataFrame(memberships);assert member.groupby(['query_cancer','gsm']).ngroups==100*len(CANCERS)
 gs=sorted(member.gse.unique());existing=cached_series_paths();series=[]
 for i,gse in enumerate(gs,1):
  text,url,origin,error,digest=fetch(gse,cache,existing);fields=series_fields(text)
  narrative=' '.join(fields.get(k,'') for k in ['title','summary','overall_design'])
  narrative=re.sub(r'\s+',' ',narrative)
  matches=identifier_matches(narrative,lookup)
  reuse=REUSE.search(narrative);original=ORIGINAL.search(narrative);mention=MENTION.search(narrative)
  if error:status='unavailable; provenance unresolved'
  elif reuse or TCGA_RE.search(narrative):status='TCGA reuse/barcode language; manual review required'
  elif original:status='original-cohort evidence; sample independence not proven'
  else:status='insufficient provenance; independence unresolved'
  row={'gse':gse,'geo_url':url,'title':fields.get('title',''),'summary':fields.get('summary',''),
       'overall_design':fields.get('overall_design',''),'pubmed_ids':fields.get('pubmed_id',''),
       'submission_date':fields.get('submission_date',''),'last_update_date':fields.get('last_update_date',''),
       'relations':fields.get('relation',''),'type':fields.get('type',''),
       'sample_accessions_in_record':fields.get('sample_id',''),'series_status':status,
       'tcga_mention':bool(mention),'tcga_reuse_language':bool(reuse),'tcga_barcode_in_narrative':bool(TCGA_RE.search(narrative)),
       'query_identifier_matches_in_narrative':';'.join(f'{t}:{p}' for t,p in matches),
       'original_cohort_evidence':snippet(narrative,original),'tcga_evidence':snippet(narrative,reuse or mention),
       'record_origin':origin,'record_sha256':digest,'fetch_error':error}
  series.append(row)
  if i%10==0 or i==len(gs):
   elapsed=time.monotonic()-start;progress(f'GEO studies {i}/{len(gs)}; elapsed={elapsed:.1f}s; rate={i/elapsed:.2f}/s; ETA={(len(gs)-i)*elapsed/i:.1f}s')
 s=pd.DataFrame(series);s.to_csv(OUT/'geo_studies.csv',index=False)
 member=member.merge(s[['gse','title','series_status']],on='gse',validate='many_to_one')
 member.to_csv(OUT/'hit_study_memberships.csv',index=False)
 samples_geo=audit_full_geo_samples(hits.gsm,cache,lookup,progress)
 samples_geo.to_csv(OUT/'geo_samples.csv',index=False)
 hits=hits.merge(samples_geo,on='gsm',validate='many_to_one')
 embedding,emb_prov=embed_audit(hits,q,db)
 embedding.to_csv(OUT/'embedding_identity_checks.csv',index=False)
 hits=hits.merge(embedding,on='gsm',validate='many_to_one')
 for i,h in hits.iterrows():
  text=' '.join(str(h.get(c,'')) for c in ['gsm','geo_accession','title','source_name_ch1','characteristics_ch1'])
  found=identifier_matches(text+' '+str(h.get('geo_sample_query_aliases','')),lookup)
  relevant=s[s.gse.isin(GSE_RE.findall(str(h.series_id)))]
  statuses=sorted(set(relevant.series_status))
  hits.loc[i,'matched_query_aliases']=';'.join(t for t,p in found)
  hits.loc[i,'matched_query_patients']=';'.join(sorted(set(p for t,p in found)))
  hits.loc[i,'query_identifier_match']=bool(found)
  hits.loc[i,'tcga_barcode_in_sample_metadata']=bool(TCGA_RE.search(text) or h.geo_sample_tcga_barcodes)
  hits.loc[i,'tcga_mention_in_sample_metadata']=bool(MENTION.search(text))
  hits.loc[i,'tcga_reuse_language_in_sample_metadata']=bool(REUSE.search(text) or h.geo_sample_tcga_reuse_language)
  hits.loc[i,'study_provenance_statuses']='; '.join(statuses)
  hits.loc[i,'study_tcga_review_required']=bool(relevant.tcga_reuse_language.any() or relevant.tcga_barcode_in_narrative.any() or relevant.query_identifier_matches_in_narrative.ne('').any())
  hits.loc[i,'study_original_cohort_evidence']=bool(relevant.original_cohort_evidence.ne('').any())
  hits.loc[i,'study_geo_urls']='; '.join(relevant.geo_url)
  if found or h.exact_quantized_tcga_embedding_matches:
   status='possible query self-match: identifier or exact quantized embedding; review required'
  elif bool(h.near_identical_embedding_flag) or bool(hits.loc[i,'study_tcga_review_required']) or bool(REUSE.search(text)) or bool(TCGA_RE.search(text)) or (bool(h.geo_sample_tcga_mention) and not bool(h.tcga_methods_reference_only)):
   status='potential provenance/near-identity concern; manual review required'
  elif bool(h.tcga_methods_reference_only):
   status='no self-match detected; TCGA processing-method reference only; independence not proven'
  elif relevant.original_cohort_evidence.ne('').any():
   status='no self-match detected; original-cohort evidence; specimen independence not proven'
  else:status='no self-match detected; provenance unresolved'
  hits.loc[i,'audit_status']=status
 duplicate=duplicate_candidates(hits);duplicate.to_csv(OUT/'possible_repeated_specimens.csv',index=False)
 counts=hits.groupby('gsm').query_cancer.agg(lambda x:';'.join(sorted(set(x))))
 shared=counts[counts.str.contains(';')]
 hits['also_retrieved_for']=hits.gsm.map(shared).fillna('')
 summary=[]
 for c in CANCERS:
  part=hits[hits.query_cancer.eq(c)].sort_values('rank');mem=member[member.query_cancer.eq(c)]
  part.to_csv(OUT/f'{c}_hits.csv',index=False)
  studies=mem.groupby('gse',as_index=False).agg(hit_count=('gsm','nunique'),best_rank=('rank','min'),gsm_accessions=('gsm',lambda x:';'.join(x)))
  studies=studies.merge(s,on='gse',validate='one_to_one').sort_values(['hit_count','best_rank'],ascending=[False,True]);studies.to_csv(OUT/f'{c}_studies.csv',index=False)
  summary.append({'cancer':c,'query_patients':int(q.cohort.eq(c).sum()),'hit_rows':len(part),'unique_gsm':part.gsm.nunique(),
   'recorded_series_groups':part.series_id.nunique(),'distinct_gse_accessions':studies.gse.nunique(),
   'query_identifier_matches':int(part.query_identifier_match.sum()),'exact_quantized_embedding_matches':int(part.exact_quantized_tcga_embedding_matches.gt(0).sum()),
   'near_identical_embedding_flags':int(part.near_identical_embedding_flag.sum()),
   'sample_tcga_barcode_flags':int(part.tcga_barcode_in_sample_metadata.sum()),
   'study_review_required_hits':int(part.study_tcga_review_required.sum()),
   'full_geo_sample_tcga_mentions':int(part.geo_sample_tcga_mention.sum()),
   'tcga_methods_reference_only_hits':int(part.tcga_methods_reference_only.sum()),
   'full_geo_sample_fetch_failures':int(part.geo_sample_fetch_error.ne('').sum()),
   'hits_with_original_cohort_evidence':int(part.study_original_cohort_evidence.sum()),
   'hits_without_original_cohort_evidence':int((~part.study_original_cohort_evidence.astype(bool)).sum()),
   'largest_recorded_series_group_hits':int(part.series_id.value_counts().max()),
   'max_nearest_query_embedding_cosine':float(part.max_sample_embedding_cosine.max())})
 summary=pd.DataFrame(summary);summary.to_csv(OUT/'audit_summary.csv',index=False)
 hits.groupby(['query_cancer','split','study_exposure'],dropna=False).size().rename('hit_count').reset_index().to_csv(OUT/'reference_exposure_summary.csv',index=False)
 hits.to_csv(OUT/'all_hits.csv',index=False)
 hits[hits.geo_sample_tcga_mention].to_csv(OUT/'tcga_mention_review.csv',index=False)
 hits[hits.audit_status.str.contains('review required')].to_csv(OUT/'manual_review_hits.csv',index=False)
 hits[hits.gsm.isin(shared.index)].to_csv(OUT/'shared_hits_across_queries.csv',index=False)
 provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'source_hit_table':str(source.relative_to(REPO)),
  'source_hit_table_sha256':sha(source),'tcga_manifest_sha256':sha(ARCH/'tcga_query_manifest.parquet'),
  'archs4_manifest_sha256':sha(ARCH/'archs4_query_database_manifest.parquet'),
  'metadata_sha256':sha(metadata_path),'script_sha256':sha(Path(__file__)),
  'cancers':list(CANCERS),'query_mode':'cancer centroid; not an individual query specimen',
  'method':'hallmark50_cosine','frozen_ranks_preserved':True,'retrieval_rerun':False,'model_inference_rerun':False,
  'total_hit_rows':len(hits),'unique_hit_gsm':int(hits.gsm.nunique()),'geo_series_records':len(s),'geo_sample_records':len(samples_geo),
  'query_alias_comparison_scope':'All 9816 TCGA query patients, not only the selected cohorts',
  'id_normalization':'Uppercase UUID/TCGA aliases; underscores converted to hyphens; full specimen/aliquot tokens retained; TCGA patient prefix additionally matched. GSM is never equated directly with TCGA UUID.',
  'alias_fields':FIELDS,'tcga_h5_identity_assertion':'h5_row sampleid equals manifest sample UUID for every query',
  'embedding_audit':emb_prov,
  'study_membership':'Comma-separated multi-GSE labels expanded; memberships not independent cohorts; shared/superseries may overlap.',
  'limitations':['No confirmed raw-expression or sequence-level duplicate assay was performed.',
   'No identifier/embedding match does not prove specimen independence under unrelated accessions or different processing.',
   'Original-cohort language is study-level evidence, not proof every GSM is independent of TCGA.',
   'TCGA reuse language is a review flag, not proof of reuse; publications may use TCGA only as an external comparator.',
   'Exact float16 representation equality flags candidates, not biological identity; preprocessing differences can conceal duplicates.',
   'Repeated metadata/specimen labels flag possible repeated material, not definitive duplicates.',
   'Study/reference pretraining exposure is distinct from querying the same specimen; exposure fields retained unchanged.',
   'All fetched GSM quick-record fields were screened; study full text and raw sequence/expression identity were not exhaustively tested.']}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 progress(summary.to_string(index=False));write_report(summary,hits,s,duplicate,provenance)


def write_report(summary,hits,series,duplicates,prov):
 lines=['# '+', '.join(CANCERS)+' retrieved-hit identity and metadata audit','',
  'Scope: frozen Hallmark-cosine top-100 ARCHS4 hits for each cancer centroid. No rankings changed and no retrieval/model inference rerun.','',
  '## Identity checks','',
  'The queries are centroids of multiple TCGA patients. We check each hit against **all 9,816 query patients**, including specimen/aliquot aliases recovered from the TCGA H5. Comparing TCGA UUIDs with GSM accessions alone is not meaningful evidence of independence.','',
  '| Cancer | Query patients | Hits | GSE accessions | Query-ID matches | Exact float16 embedding matches | Near-identity flags | Study-review hits |',
  '|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in summary.itertuples():lines.append(f'| {r.cancer} | {r.query_patients} | {r.hit_rows} | {r.distinct_gse_accessions} | {r.query_identifier_matches} | {r.exact_quantized_embedding_matches} | {r.near_identical_embedding_flags} | {r.study_review_required_hits} |')
 lines+=['','**Interpretation:** absence of detected matches supports “no self-match detected by the checks performed,” not “all hits are proven independent specimens.” Study-level original-cohort evidence, TCGA mentions, and unresolved records remain explicit in the CSVs.','',
  '## TCGA references and repeated specimens','',
  'Full GEO sample records are screened in addition to the frozen compact metadata. `tcga_mention_review.csv` preserves every TCGA mention and its protocol excerpt/adjudication. References to a TCGA processing pipeline are not treated as sample reuse. Repeated patient/specimen labels in `possible_repeated_specimens.csv` are kept separate from query overlap.',
  '', '## Files','',
  f'- `all_hits.csv`: all {100*len(CANCERS)} ranked hit rows, frozen similarity, GSM/GSE metadata, source URLs, exposure, and audit flags.',
  '- `<CANCER>_hits.csv`: complete 100-hit list for that profile.',
  '- `<CANCER>_studies.csv`: expanded GSE list, hit counts, ranked memberships, GEO title, summary, design, PubMed IDs, and provenance excerpts.',
  '- `<CANCER>_query_samples.csv`: TCGA patients/specimens forming that cancer centroid.',
  '- `query_identifier_aliases.csv`: raw and normalized patient/specimen/aliquot/UUID aliases for the selected cohorts.',
  '- `geo_samples.csv`: full fetched GEO sample metadata, description, processing, BioSample/SRA relations, and identifier checks.',
  '- `geo_studies.csv`, `hit_study_memberships.csv`: all study records and explicit many-to-many GSM–GSE links.',
  '- `manual_review_hits.csv`: identifier, near-identity, or study-provenance concerns requiring review.',
  '- `possible_repeated_specimens.csv`: repeated person/specimen labels or identical descriptive metadata; candidates, not proof.',
  '- `shared_hits_across_queries.csv`: one database GSM retrieved by more than one cancer query; this is not query self-retrieval.',
  '- `embedding_identity_checks.csv`: exact/common-precision and nearest-TCGA embedding screens.',
  '- `provenance.json`: input/code hashes, normalization, scope and limitations.','']
 for c in CANCERS:
  part=hits[hits.query_cancer.eq(c)].sort_values('rank')
  lines += [f'## {c}: first ten hits','', '| Rank | GSM | GSE membership | Source description | Audit status |','|---:|---|---|---|---|']
  for h in part.head(10).itertuples():
   clean=lambda v:str(v).replace('|','/').replace('\n',' ')
   lines.append(f'| {h.rank} | [{h.gsm}]({h.gsm_url}) | {clean(h.series_id)} | {clean(h.source_name_ch1)} | {clean(h.audit_status)} |')
  lines+=['']
 lines += ['## Reference exposure is separate from self-retrieval','',
  'The reference contains training, validation and unseen split labels. These are retained from the frozen reference manifest; no strict unseen-only search was performed. A database sample assigned to the training split is not, by itself, a TCGA query self-match.','',
  '| Cancer | Train-split hits | Validation-split hits | Unseen-split hits |',
  '|---|---:|---:|---:|']
 for c in CANCERS:
  part=hits[hits.query_cancer.eq(c)]
  lines.append(f"| {c} | {int(part.split.eq('train').sum())} | {int(part.split.eq('val').sum())} | {int(part.split.eq('unseen').sum())} |")
 lines += ['', '## Limitations','']+['- '+x for x in prov['limitations']]
 (OUT/'AUDIT_REPORT.md').write_text('\n'.join(lines)+'\n')


def export_workbook():
 """Optional spreadsheet export; full untruncated records also remain in CSV."""
 import xlsxwriter
 frames={'Summary':'audit_summary.csv','All_hits':'all_hits.csv','Reference_exposure':'reference_exposure_summary.csv','GEO_studies':'geo_studies.csv','TCGA_mention_review':'tcga_mention_review.csv',
         'GSM_GSE_memberships':'hit_study_memberships.csv','Review_flags':'manual_review_hits.csv',
         'Repeated_specimen_flags':'possible_repeated_specimens.csv'}
 for c in CANCERS:
  frames[c+'_hits']=c+'_hits.csv';frames[c+'_studies']=c+'_studies.csv';frames[c+'_TCGA_queries']=c+'_query_samples.csv'
 with pd.ExcelWriter(OUT/(OUT.name+'.xlsx'),engine='xlsxwriter',
      engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
  wrap=writer.book.add_format({'text_wrap':True,'valign':'top'})
  for sheet,file in frames.items():
   d=pd.read_csv(OUT/file).fillna('');d.to_excel(writer,sheet_name=sheet,index=False)
   ws=writer.sheets[sheet];ws.freeze_panes(1,2);ws.autofilter(0,0,len(d),len(d.columns)-1)
   ws.set_column(0,len(d.columns)-1,22)
   for j,col in enumerate(d):
    if any(token in col for token in ['characteristics','description','summary','overall_design','evidence','audit_status']):ws.set_column(j,j,65,wrap)
   ws.set_row(0,30)
   for i in range(1,len(d)+1):ws.set_row(i,45)
 print(OUT/(OUT.name+'.xlsx'),flush=True)


def add_notebook_section():
 import nbformat
 p=BENCH/'hallmark_retrieval.ipynb';nb=nbformat.read(p,as_version=4)
 marker='retrieved-hit-identity-audit'
 nb.cells=[c for c in nb.cells if not set(c.metadata.get('tags',[]))&set([marker,'three-cancer-hit-audit'])]
 folder=OUT.relative_to(BENCH).as_posix()
 text=f"""## {len(CANCERS)}-cancer hit identity and provenance audit

The selected cases are **{', '.join(CANCERS)}**. Each query is a cancer centroid, not an individual specimen. The audit checks frozen top-100 ARCHS4 hits against all 9,816 TCGA query patients using patient/specimen/aliquot aliases, UUIDs, full GEO sample metadata, study provenance, and cached embedding identity. No retrieval or model inference was rerun.

A negative screen means **no self-match detected by these checks**, not proof that every accession is an independent specimen. Original-cohort statements are study-level evidence; unrelated identifiers, changed preprocessing, repeated material, and incomplete metadata can conceal overlap. Exact float16 equality and near-identical embeddings are candidate flags, not definitive identity tests. Study/superseries memberships are not independent cohorts.

Full results: [audit report]({folder}/AUDIT_REPORT.md), [spreadsheet]({folder}/{OUT.name}.xlsx), [all hits]({folder}/all_hits.csv).
"""
 for cancer in CANCERS:text+=f"\n- {cancer}: [100 hits]({folder}/{cancer}_hits.csv), [GSE studies]({folder}/{cancer}_studies.csv)."
 md=nbformat.v4.new_markdown_cell(text)
 code=nbformat.v4.new_code_cell(f"""AUDIT = PACKAGE / {folder!r}
audit_summary = pd.read_csv(AUDIT / 'audit_summary.csv')
audit_hits = pd.read_csv(AUDIT / 'all_hits.csv')
assert len(audit_hits) == {100*len(CANCERS)}
assert audit_hits.groupby('query_cancer').size().eq(100).all()
assert not audit_hits.duplicated(['query_cancer', 'gsm']).any()
display(audit_summary)
for cancer in {list(CANCERS)!r}:
    print(cancer, '— first 10 frozen hits; complete metadata linked above')
    display(audit_hits[audit_hits.query_cancer.eq(cancer)].sort_values('rank').head(10)[
        ['rank', 'gsm', 'series_id', 'source_name_ch1', 'audit_status']])
review = pd.read_csv(AUDIT / 'manual_review_hits.csv')
print('Rows requiring manual review:', len(review))
if len(review):
    display(review[['query_cancer', 'rank', 'gsm', 'audit_status']])
""")
 for cell in [md,code]:cell.metadata['tags']=[marker]
 at=next((i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## Programs contributing')),None)
 if at is None:at=next((i for i,c in enumerate(nb.cells) if c.cell_type=='markdown' and c.source.startswith('## Expression baseline')),len(nb.cells)-1)
 nb.cells[at:at]=[md,code];nbformat.write(nb,p)


if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--cache-dir',type=Path,default=Path('/tmp/bridge-three-cancer-geo-cache'))
 parser.add_argument('--cancers',nargs='+',default=['BRCA','LUAD','HNSC'])
 parser.add_argument('--output-dir',type=Path,default=None,help='Relative to the benchmark or absolute; required for a different case set.')
 parser.add_argument('--export-workbook',action='store_true');parser.add_argument('--update-notebook',action='store_true')
 args=parser.parse_args()
 if args.cancers!=['BRCA','LUAD','HNSC'] and args.output_dir is None:parser.error('Use a separate --output-dir for a different cancer panel.')
 CANCERS=tuple(args.cancers)
 if args.output_dir is not None:OUT=args.output_dir if args.output_dir.is_absolute() else BENCH/args.output_dir
 main(args.cache_dir)
 if args.export_workbook:export_workbook()
 if args.update_notebook:add_notebook_section()
