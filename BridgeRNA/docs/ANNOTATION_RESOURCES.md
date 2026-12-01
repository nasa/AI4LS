# Annotation resources

BridgeRNA includes compact gene-reference tables for reproducible preprocessing.
These resources retain their source terms; the BridgeRNA Apache-2.0 license does
not relicense them.

| Bundled file | Resource / derivation |
| --- | --- |
| `canonical_genes.csv` | Ordered 15,165-gene vocabulary; derived from the development canonical gene table. |
| `orthologs_one2one.tsv` | Ensembl mouse-to-human ortholog table; preprocessing selects one-to-one mappings. |
| `human_gene_exon_lengths.csv` | Human exon-length table derived from GENCODE annotation; source filename `gencode_v49_gene_exon_lengths.csv`. |
| `mouse_gene_exon_lengths.csv` | Mouse exon-length table derived from GENCODE annotation; source filename `gencode_v49_mouse_gene_exon_lengths.csv`. |

Original and packaged file hashes are recorded in the source distribution's
`docs/source_manifest.csv` and the model bundle's `manifest.json`. The tables do
not all contain an annotation-release identifier; retain the available provenance
and do not infer an Ensembl or mouse GENCODE release from a filename alone.

Ensembl states that project-generated data are available without restriction,
while noting that third-party material may have its own constraints:
https://www.ensembl.org/info/about/legal/disclaimer.html

GENCODE describes its data as open access:
https://www.gencodegenes.org/pages/data_access.html

EMBL-EBI expects attribution and retains applicable data-owner terms:
https://www.ebi.ac.uk/about/terms-of-use/

Credit Ensembl and GENCODE when using these resources and report the annotation
release and length-calculation method used for any newly generated inputs.
