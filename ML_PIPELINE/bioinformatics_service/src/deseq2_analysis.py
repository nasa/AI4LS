# src/deseq2_analysis.py

import logging
import pandas as pd
from pathlib import Path
from typing import Dict
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DESeq2Analysis:
    """DESeq2 differential expression analysis using R"""
    
    def __init__(self, output_base_path: str = "/app/results", data_client=None):
        self.output_base_path = Path(output_base_path)
        self.output_base_path.mkdir(parents=True, exist_ok=True)
        self.data_client = data_client
        
        # Source R script once during initialization
        r_script_path = Path("/app/r_scripts/deseq2_wrapper.R")
        if not r_script_path.exists():
            raise FileNotFoundError(f"R script not found: {r_script_path}")
        
        ro.r(f'source("{r_script_path}")')
        logger.info(f"Sourced R script: {r_script_path}")
        # DESeq2 with covariates in the design (~ study + condition); used when covariate_columns are given
        from src.deseq2_design import DESIGN_R
        ro.r(DESIGN_R)
    
    def run_analysis(
        self,
        dataset_id: str,
        condition_column: str,
        control_group: str,
        treatment_group: str,
        padj_threshold: float = 0.05,
        log2fc_threshold: float = 1.0,
        covariate_columns=None,
    ) -> Dict:
        """Run DESeq2 differential expression analysis"""
        try:
            logger.info(f"Running DESeq2 analysis")
            logger.info(f"  Dataset: {dataset_id}")
            logger.info(f"  Comparison: {treatment_group} vs {control_group}")
            logger.info(f"  using padj: {padj_threshold} and l2fc: {log2fc_threshold}")
            
            # Create output directory
            analysis_id = f"deseq2_{dataset_id}"
            output_dir = self.output_base_path / analysis_id
            output_dir.mkdir(parents=True, exist_ok=True)
            
            '''# Load dataset (assumes it's stored in /app/datasets)
            dataset_path = Path(f"/app/datasets/{dataset_id}.parquet")
            if not dataset_path.exists():
                raise FileNotFoundError(f"Dataset not found: {dataset_path}")
            
            df = pd.read_parquet(dataset_path)
            logger.info(f"Loaded dataset: {df.shape}")'''

            # Load dataset via gRPC (not from disk)
            logger.info(f"Fetching dataset {dataset_id} from data service...")
            df = self.data_client.get_dataset(dataset_id)
            logger.info(f"Loaded dataset: {df.shape}")

            
            # Step 1: Extract condition column (the one the request names, if it's there)
            condition_cols = [col for col in df.columns if 'Factor' in col or 'Condition' in col]
            if condition_column and condition_column in df.columns and condition_column not in condition_cols:
                condition_cols.append(condition_column)
            if not condition_cols:
                raise ValueError("No condition column found in dataset")
            
            condition_col_name = (condition_column if condition_column in condition_cols else condition_cols[0])
            conditions = df[condition_col_name].copy()

            # Covariates for the design (e.g. the OSD study): taken out of the count matrix
            covariates = [c for c in (covariate_columns or []) if c]
            missing = [c for c in covariates if c not in df.columns]
            if missing:
                raise ValueError(f"Covariate column(s) {missing} not in dataset {dataset_id}")
            covariate_values = df[covariates].astype(str).copy() if covariates else None
            if covariates:
                df = df.drop(columns=covariates)
                logger.info(f"Design covariates: {covariates} "
                            f"({', '.join(f'{c}: {covariate_values[c].nunique()} levels' for c in covariates)})")
            logger.info(f"Found condition column: {condition_col_name}")
            logger.info(f"Condition values: {conditions.value_counts().to_dict()}")
            
            # Step 2: Drop condition column
            df = df.drop(columns=condition_cols)
            logger.info(f"After dropping condition: {df.shape}")
            
            # Step 3: Transpose to genes × samples (DESeq2 expects genes as rows)
            df = df.T
            logger.info(f"After transpose: {df.shape} (genes × samples)")
            
            # Step 4: Save count matrix (genes × samples, NO condition column)
            count_matrix_path = output_dir / "count_matrix.csv"
            df.to_csv(count_matrix_path)
            logger.info(f"Saved count matrix to {count_matrix_path}")
            
            # Step 5: Save condition metadata with sample names
            condition_df = pd.DataFrame({
                'sample': conditions.index,
                'condition': conditions.astype(str).values if covariates else conditions.values
            })
            if covariates:
                for c in covariates:
                    condition_df[c] = covariate_values[c].values
            condition_path = output_dir / "condition_metadata.csv"
            condition_df.to_csv(condition_path, index=False)
            logger.info(f"Saved condition metadata to {condition_path}")
            logger.info(f"  Samples: {list(condition_df['sample'])}")
            logger.info(f"  Conditions: {list(condition_df['condition'])}")
            
            design, design_note, num_samples = "~ condition", "", len(condition_df)
            if covariates:
                # Step 6: DESeq2 with the covariates in the design (deseq2_design.py)
                res = ro.globalenv["run_deseq2_design"](
                    str(count_matrix_path), str(condition_path), str(control_group), str(treatment_group),
                    str(output_dir), float(padj_threshold), float(log2fc_threshold), ro.StrVector(covariates))
                num_genes = int(res.rx2("num_genes")[0])
                num_significant = int(res.rx2("num_significant")[0])
                num_upregulated = int(res.rx2("num_upregulated")[0])
                num_downregulated = int(res.rx2("num_downregulated")[0])
                num_samples = int(res.rx2("num_samples")[0])
                design = str(res.rx2("design")[0])
                design_note = str(res.rx2("note")[0])
                logger.info(f"Design: {design}" + (f" ({design_note})" if design_note else ""))
            else:
                # Step 6: Call R function with condition file path
                r_code = f'''
result <- run_deseq2(
    "{str(count_matrix_path)}",
    "{str(condition_path)}",
    "{control_group}",
    "{treatment_group}",
    "{str(output_dir)}",
    {float(padj_threshold)},
    {float(log2fc_threshold)}
)
# Return just numeric values as a vector
c(result$num_genes, result$num_significant, result$num_upregulated, result$num_downregulated)
                '''

                # Execute R code and get numeric vector
                result_vec = ro.r(r_code)

                # Extract values from the vector
                num_genes = int(result_vec[0])
                num_significant = int(result_vec[1])
                num_upregulated = int(result_vec[2])
                num_downregulated = int(result_vec[3])
            
            logger.info(f"DESeq2 results: {num_genes} genes, {num_significant} significant")
            
            # Load differential genes from the CSV file R created
            results_file = output_dir / "deseq2_all_results.csv"
            if not results_file.exists():
                logger.error(f"Results file not found: {results_file}")
                differential_genes = []
            else:
                results_df = pd.read_csv(results_file, index_col=0)
                
                # Filter significant genes
                # Return ALL tested genes, most significant first (NaN padj last).
                # Significance counts above still use padj_threshold / log2fc_threshold.
                sig_genes = results_df.sort_values('padj', na_position='last')

                '''sig_genes = results_df[
                    (results_df['padj'] < padj_threshold) & 
                    (abs(results_df['log2FoldChange']) > log2fc_threshold)
                ].sort_values('padj')'''
                
                differential_genes = []
                for idx, (gene_id, row) in enumerate(sig_genes.iterrows(), 1):
                    differential_genes.append({
                        "gene_id": str(gene_id),
                        "log2_fold_change": float(row['log2FoldChange']) if not pd.isna(row['log2FoldChange']) else 0.0,
                        "pvalue": float(row['pvalue']) if not pd.isna(row['pvalue']) else 1.0,
                        "padj": float(row['padj']) if not pd.isna(row['padj']) else 1.0,
                        "base_mean": float(row['baseMean']),
                        "rank": idx
                    })
            
            results = {
                "analysis_id": analysis_id,
                "num_genes": num_genes,
                "num_significant": num_significant,
                "num_upregulated": num_upregulated,
                "num_downregulated": num_downregulated,
                "differential_genes": differential_genes,  
                "volcano_plot_path": str(output_dir / "volcano_plot.png"),
                "ma_plot_path": str(output_dir / "ma_plot.png"),
                "design": design,
                "design_note": design_note,
                "num_samples": num_samples,
            }
            
            logger.info(f"✓ DESeq2 complete: {num_significant} significant genes")
            
            return results
            
        except Exception as e:
            logger.error(f"DESeq2 analysis failed: {e}", exc_info=True)
            raise
