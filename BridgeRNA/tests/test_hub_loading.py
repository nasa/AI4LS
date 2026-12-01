import json
import pandas as pd,pytest
from bridgerna.inference import loading
from bridgerna import vocabulary

def test_remote_download_contract_without_network(tmp_path,monkeypatch):
 pd.DataFrame({'gene_symbol':vocabulary()}).to_csv(tmp_path/'canonical_genes.csv',index=False)
 (tmp_path/'preprocessing.json').write_text(json.dumps({'model_input':'natural log1p(TPM)','mask_token':-10}))
 calls={}
 def download(**kwargs):calls.update(kwargs);return str(tmp_path)
 import huggingface_hub
 monkeypatch.setattr(huggingface_hub,'snapshot_download',download)
 token=object();monkeypatch.setattr(loading,'load_model',lambda *a,**kw:token)
 assert loading.from_pretrained(revision='pinned-test-revision',local_files_only=True) is token
 assert calls['repo_id']=='nasa-compbio/NASA-BridgeRNA-Foundation-Model'
 assert calls['revision']=='pinned-test-revision' and calls['local_files_only']
 assert set(calls['allow_patterns'])=={'model.pt','config.json','canonical_genes.csv','preprocessing.json'}

def test_local_bundle_rejects_wrong_gene_order(tmp_path):
 pd.DataFrame({'gene_symbol':list(reversed(vocabulary()))}).to_csv(tmp_path/'canonical_genes.csv',index=False)
 with pytest.raises(ValueError,match='gene order'):loading.from_pretrained(str(tmp_path))
