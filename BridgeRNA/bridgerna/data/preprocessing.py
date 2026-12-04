"""Auditable gene mapping, TPM conversion and canonical alignment."""
from importlib.resources import files
import numpy as np
import pandas as pd
from .tpm import counts_to_tpm

def resource(name): return files("bridgerna.data").joinpath("resources", name)
def vocabulary():
    df=pd.read_csv(resource("canonical_genes.csv"))
    genes=df.gene_symbol.astype(str).tolist()
    if len(genes)!=15165 or len(set(genes))!=15165: raise ValueError("Invalid canonical vocabulary")
    return genes

def prepare_expression(frame, *, input_type="tpm", species="human", gene_id_type="symbol", lengths=None):
    """Return (float32 samples×canonical-genes, audit dict).

    Input DataFrame: samples × genes. Explicitly choose counts, tpm or log1p_tpm.
    Counts require species-correct lengths in bp, provided as an indexed Series
    or taken from the bundled GENCODE-derived resources. For counts, TPM is
    computed over supplied genes with valid lengths BEFORE ortholog restriction.
    This denominator is a declared protocol choice, not a recreation of every
    historical cohort pipeline. Retain a consistent denominator for comparisons.
    Missing canonical genes are zero-filled and reported, not silently imputed.
    For raw counts, many-to-one mappings are summed by gene symbol before TPM
    normalization and reported in the audit. Duplicates in normalized inputs
    are rejected.
    """
    if species not in ("human","mouse") or gene_id_type not in ("symbol","ensembl"):
        raise ValueError("Specify human/mouse and symbol/ensembl")
    if input_type not in ("counts","tpm","log1p_tpm"): raise ValueError("Unknown input_type")
    if not isinstance(frame,pd.DataFrame) or frame.shape[1]==0: raise ValueError("Nonempty gene columns required")
    values=frame.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (values<0).any(): raise ValueError("Expression must be finite and nonnegative")
    ids=[str(g).strip().split('.')[0] if gene_id_type=='ensembl' else str(g).strip() for g in frame.columns]
    if len(set(ids))!=len(ids) and input_type!='counts':
        raise ValueError("Duplicate identifiers after normalization; resolve upstream")
    ortho=pd.read_csv(resource("orthologs_one2one.tsv"),sep="\t")
    ortho=ortho[ortho['Human homology type'].eq('ortholog_one2one')]
    source='Human gene stable ID' if species=='human' else 'Gene stable ID'
    symbol='Human gene name' if species=='human' else 'Gene name'
    if gene_id_type=='ensembl':
        pairs=ortho[[source,symbol]].dropna().drop_duplicates()
        bad=pairs.groupby(source)[symbol].nunique();bad=set(bad[bad>1].index)
        if bad.intersection(ids):raise ValueError("Ambiguous Ensembl-to-symbol mapping")
        mapper=pairs.drop_duplicates(source).set_index(source)[symbol].to_dict()
        syms=[mapper.get(g,g) for g in ids]
    else:syms=ids
    symbol_ids=pd.Series(ids,index=syms,dtype=object).groupby(level=0,sort=False).agg(list)
    aggregated_duplicate_genes=symbol_ids[symbol_ids.map(len).gt(1)].to_dict()
    f=pd.DataFrame(values,index=frame.index,columns=syms)
    if aggregated_duplicate_genes:
        if input_type!='counts':
            raise ValueError("Multiple input IDs map to the same gene symbol")
        f=f.T.groupby(level=0,sort=False).sum().T
    dropped_lengths=[]
    if input_type=='counts':
        if lengths is None:
            t=pd.read_csv(resource(species+'_gene_exon_lengths.csv')).drop_duplicates('gene_symbol')
            lengths=t.set_index('gene_symbol').exon_length
        provided_lengths=pd.Series(lengths,dtype=float)
        if not provided_lengths.index.is_unique:raise ValueError("Gene length identifiers must be unique")
        # User lengths may be keyed by original IDs or resolved symbols.
        mapped_lengths=pd.Series([provided_lengths.get(g,provided_lengths.get(s,np.nan)) for g,s in zip(ids,syms)],index=syms)
        if np.isinf(mapped_lengths).any():raise ValueError("Gene lengths must be finite")
        conflicting_lengths=mapped_lengths.groupby(level=0,sort=False).nunique(dropna=True)
        if conflicting_lengths.gt(1).any():
            raise ValueError("Input IDs mapped to the same gene must use the same exon length")
        lengths=mapped_lengths.groupby(level=0,sort=False).first()
        dropped_lengths=lengths.index[lengths.isna()|lengths.le(0)].tolist()
        f=counts_to_tpm(f.T,lengths.to_dict()).T
    if species=='mouse':
        pairs=ortho[['Gene name','Human gene name']].dropna().drop_duplicates()
        bad=pairs.groupby('Gene name')['Human gene name'].nunique()
        if set(bad[bad>1].index).intersection(f.columns):raise ValueError("Ambiguous ortholog mapping")
        mp=pairs.drop_duplicates('Gene name').set_index('Gene name')['Human gene name'].to_dict()
        f=f.loc[:,[c for c in f.columns if c in mp]].rename(columns=mp)
    else:f=f.rename(columns={g:g.upper() for g in f.columns})
    if not f.columns.is_unique:raise ValueError("Ambiguous many-to-one canonical mapping")
    genes=vocabulary();matched=[g for g in genes if g in f.columns];missing=[g for g in genes if g not in f.columns]
    aligned=f.reindex(columns=genes,fill_value=0).to_numpy(dtype=np.float32)
    if input_type!='log1p_tpm':aligned=np.log1p(aligned)
    audit={'species':species,'input_type':input_type,'gene_id_type':gene_id_type,'input_genes':len(ids),'matched_canonical_genes':len(matched),'evaluated_gene_count':len(genes),'missing_canonical_genes':missing,'dropped_input_genes':len(ids)-len(matched),'genes_without_valid_lengths':dropped_lengths,'ambiguous_mappings':0,'aggregated_duplicate_genes':aggregated_duplicate_genes,'duplicate_policy':'sum counts by mapped symbol before TPM; reject normalized duplicates','normalization_denominator':'supplied genes with valid species-correct lengths before ortholog restriction' if input_type=='counts' else 'upstream TPM denominator preserved'}
    if not matched:raise ValueError("No input genes match canonical vocabulary")
    return aligned,audit
