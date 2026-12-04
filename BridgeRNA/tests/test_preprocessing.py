import numpy as np,pandas as pd,pytest
from bridgerna import prepare_expression,vocabulary
from bridgerna.data.preprocessing import resource

def test_order_and_no_double_log():
 g=vocabulary();f=pd.DataFrame([[2.,5.]],columns=[g[1],g[0]])
 x,a=prepare_expression(f,input_type='tpm');assert np.allclose(x[0,:2],np.log1p([5,2]));assert a['matched_canonical_genes']==2
 y,_=prepare_expression(np.log1p(f),input_type='log1p_tpm');assert np.array_equal(x,y)

def test_counts_length_arithmetic_and_audit():
 g=vocabulary()[:2];f=pd.DataFrame([[100,100]],columns=g)
 x,a=prepare_expression(f,input_type='counts',lengths=pd.Series([1000,2000],index=g))
 assert np.allclose(np.expm1(x[0,:2]),[2e6/3,1e6/3],rtol=2e-6)
 assert a['genes_without_valid_lengths']==[]

def test_duplicate_negative_and_nonfinite_rejected():
 for f in [pd.DataFrame([[1,2]],columns=['ENSG1.1','ENSG1.2']),pd.DataFrame([[-1]],columns=['A1CF']),pd.DataFrame([[float('nan')]],columns=['A1CF'])]:
  with pytest.raises(ValueError):prepare_expression(f,gene_id_type='ensembl' if 'ENSG' in f.columns[0] else 'symbol')

def test_mouse_mapping_uses_mouse_lengths():
 t=pd.read_csv(resource('orthologs_one2one.tsv'),sep='\t');t=t[t['Human homology type'].eq('ortholog_one2one')]
 g=vocabulary();t=t[t['Human gene name'].isin(g)].dropna(subset=['Gene name']);r=t.iloc[0]
 x,a=prepare_expression(pd.DataFrame([[10]],columns=[r['Gene name']]),species='mouse',input_type='counts',lengths={r['Gene name']:1000})
 assert np.isclose(x[0,g.index(r['Human gene name'])],np.log1p(1e6));assert a['matched_canonical_genes']==1

def test_counts_aggregate_mapped_mouse_symbols_before_tpm_and_audit():
 ids=['ENSMUSG00000062991','ENSMUSG00000118541','ENSMUSG00000000001']
 f=pd.DataFrame([[10,20,30]],columns=ids)
 x,a=prepare_expression(f,species='mouse',input_type='counts',gene_id_type='ensembl',lengths={'Nrg1':1000,'Gnai3':2000})
 assert a['aggregated_duplicate_genes']=={'Nrg1':ids[:2]}
 assert a['normalization_denominator']=='supplied genes with valid species-correct lengths before ortholog restriction'
 assert np.isclose(np.expm1(x[0,vocabulary().index('GNAI3')]),1e6/3)
 with pytest.raises(ValueError,match='same gene symbol'):
  prepare_expression(f,species='mouse',input_type='tpm',gene_id_type='ensembl')

def test_packaged_gene_order():
 t=pd.read_csv(resource('canonical_genes.csv'));assert len(t)==15165;assert t.token_id.tolist()==list(range(1,15166))
