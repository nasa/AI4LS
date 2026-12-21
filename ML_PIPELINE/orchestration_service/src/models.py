# src/models.py
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Literal
from enum import Enum
from src.enrichment_models import EnrichmentConfig
from src.causal_models import CausalConfig
from src.tabpfn_models import TabPFNConfig


# If you don't have an UploadRequest model, add it:
class UploadRequest(BaseModel):
    """Request to upload a dataset"""
    file_content: bytes
    format: str
    dataset_id: str
    exclude_columns: List[str] = []

class TransformationType(str, Enum):
    """Available transformation types"""
    TPM = "tpm"
    LOG = "log"
    STANDARDIZE = "standardize"
    NORMALIZE = "normalize"
    ONE_HOT_ENCODE = "one_hot_encode"

class ColumnInfo(BaseModel):
    """Information about a dataset column"""
    name: str
    dtype: str
    null_count: int
    sample_values: List[str] = []

class DatasetInfo(BaseModel):
    """Dataset metadata"""
    dataset_id: str
    num_rows: int
    num_columns: int
    columns: List[ColumnInfo]
    size_bytes: int

class ValidationResponse(BaseModel):
    """Response from dataset validation"""
    is_valid: bool
    errors: List[str] = []
    warnings: List[str] = []
    dataset_info: Optional[DatasetInfo] = None

class TransformationConfig(BaseModel):
    """Configuration for a single transformation"""
    type: TransformationType
    columns: List[str]
    params: Dict[str, Any] = {}

class TransformationRequest(BaseModel):
    """Request to transform a dataset"""
    #dataset_id: str
    transformations: List[TransformationConfig]

class TransformationResponse(BaseModel):
    """Response from transformation"""
    success: bool
    transformed_dataset_id: Optional[str] = None
    error_message: Optional[str] = None
    transformed_info: Optional[DatasetInfo] = None

class MLAlgorithm(str, Enum):
    """Available ML algorithms"""
    RANDOM_FOREST = "random_forest"
    SVM = "svm"
    LOGISTIC_REGRESSION = "logistic_regression"
    LINEAR_REGRESSION = "linear_regression"
    GRADIENT_BOOSTING = "gradient_boosting"
    NEURAL_NETWORK = "neural_network"
    RIDGE = "Ridge"
    LASSO = "Lasso"
    XGBOOST = "xgboost"


class MetricType(str, Enum):
    """Available evaluation metrics"""
    ACCURACY = "accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    F1_SCORE = "f1_score"
    ROC_AUC = "roc_auc"
    RMSE = "rmse"
    MAE = "mae"
    R2_SCORE = "r2_score"

class PipelineConfig(BaseModel):
    """Complete pipeline configuration"""
    target_column: str = "Factor Value[Spaceflight]"
    task_type: str = "classification"
    feature_columns: List[str] = []  # empty means use all except target
    transformations: List[TransformationConfig] = []
    ensemble_algorithms: List[str] = ["random_forest", "logistic_regression", "xgboost", "svm", "neural_network"]
    hyperparameters: Dict[str, Any] = {}
    #metrics: List[MetricType] = ["accuracy", "precision", "recall", "f1_score"]
    metrics: List[MetricType] = Field(default=["accuracy", "precision", "recall", "f1_score"], validate_default=True)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: Optional[int] = 42
    factor_name: Optional[str] = "Factor Value[Spaceflight]" 
    factor_values: Optional[List[str]] = ["Ground Control", "Space Flight"] 
    # Genes the approaches are given. num_features: the panel size (default 1000); num_features_ml /
    # num_features_crisp / num_features_tabpfn: each approach's own count (default num_features). The gene filter
    # runs once with the largest of them, and each approach takes the top N of that one ranking, so a smaller
    # set is always inside a larger one. 0 = no gene filter (every gene). DESeq2 isn't affected (deseq2_scope).
    num_features: Optional[int] = Field(default=None, ge=0)
    num_features_ml: Optional[int] = Field(default=None, ge=1)
    num_features_crisp: Optional[int] = Field(default=None, ge=1)
    num_features_tabpfn: Optional[int] = Field(default=None, ge=1)
    min_features: Optional[int] = None   # old name of num_features, still accepted
    exclude_columns: Optional[List[str]] = None
    fi_methods: Optional[List[str]] = ["permutation", "recursive"] 
    # Significance of ML genes: label-permutation test on the held-out test samples
    # ("permutation" method). 0 = no test (ML genes are then the top-N vote only).
    fi_n_permutations: int = Field(default=100, ge=0, le=10000)
    fi_n_repeats: int = Field(default=5, ge=1, le=100)        # shuffles of each gene per importance estimate
    fi_alpha: float = Field(default=0.05, gt=0, le=1)        # BH-adjusted p-value cutoff
    fi_scoring: Literal["brier", "accuracy"] = "brier"     # brier = uses predicted probabilities (more power)
    # Null of the significance test. fi_null_shuffle "within_study": labels shuffled only within each OSD study,
    # so genes that merely separate studies aren't called significant. fi_null_pooling "matched": each gene is
    # compared only with null importances of genes of similar mean and variance (fi_null_bins x fi_null_bins bins).
    fi_null_shuffle: Literal["all", "within_study"] = "all"
    fi_null_pooling: Literal["all", "matched"] = "all"
    fi_null_bins: int = Field(default=5, ge=1, le=20)
    trans_list: Optional[str] = "s,l"
    # Cross-validation on the training split only (the test split is scored once at the end).
    tune_hyperparameters: bool = False          # True -> GridSearchCV per model; False -> plain k-fold CV estimate
    cv_folds: int = Field(default=5, ge=2, le=20)   # lowered automatically if a class has fewer training samples
    cv_repeats: int = Field(default=1, ge=1, le=20)
    cv_scoring: Literal["f1_weighted", "accuracy", "roc_auc", "balanced_accuracy"] = "f1_weighted"
    param_grids: Optional[Dict[str, Any]] = None  # e.g. {"svm": {"C": [0.1, 1]}}; overrides the default grid per algorithm
    # Study effects. Many genes differ mostly between OSD studies (strain, age, mission, lab), and the CV
    # filter on pooled data picks those. center_by_study=True: genes are picked by their variability within
    # studies, and the ML models (and their feature importance) get log2 CPM centered within each study, so
    # they can only use within-study differences. DESeq2 and CRISP get the raw counts of the same genes.
    # How the models' gene panel (num_features genes) is chosen. None = "within_study" if center_by_study, else
    # "cv". cv: highest coefficient of variation of raw counts, pooled across studies (data service);
    # within_study: highest SD of log2 CPM within studies; mean: highest mean log2 CPM (no variance criterion);
    # dispersion: highest variance of log2 CPM relative to genes of similar mean; all_expressed: every gene with
    # median CPM >= center_min_cpm (num_features ignored). All but cv use center_min_cpm as the expression cut.
    gene_filter: Optional[Literal["cv", "sd", "within_study", "mean", "dispersion", "all_expressed", "tda"]] = None
    # tda: topological gene selection (src/tda.py) on the models' input scale: top tda_prefilter_genes by MAD,
    # 1 - Spearman distance, H0 persistent homology (= single linkage) cut at the radius leaving num_features
    # components, one medoid per component. tda_linkage "average"/"complete": cut that linkage's dendrogram
    # into num_features clusters instead (one gene per co-expression module).
    tda_prefilter_genes: int = Field(default=5000, ge=10)
    tda_linkage: Literal["single", "average", "complete"] = "single"
    # Keep the whole biotype-filtered transcriptome (gene symbols, raw counts) as a dataset, for checks such as
    # the notebook's contamination report. Returned as transcriptome_dataset_id. Nothing is filtered with it.
    keep_transcriptome: bool = True
    # cv and sd: computed on raw counts ("counts", the data service's CV filter) or on the models' input scale
    # ("model_input": log2 CPM, or VST when ml_input is "vst"; genes with median CPM >= center_min_cpm).
    # sd is always on the models' input scale (SD of raw counts just ranks by expression).
    gene_filter_on: Literal["counts", "model_input"] = "counts"
    # What the ML models and TabPFN are given: "counts" (raw; the in-model trans_list log step applies),
    # "log2_cpm" or "vst" (DESeq2-style variance-stabilizing transformation, blind, computed on all samples
    # without labels). With log2_cpm/vst the in-model log step is skipped; standardizing still applies.
    # center_by_study centers whichever scale this is within each study.
    ml_input: Literal["counts", "log2_cpm", "vst"] = "counts"
    center_by_study: bool = False
    center_min_cpm: float = Field(default=1.0, ge=0)   # candidate genes need median CPM >= this
    # Leave-one-study-out evaluation of every model: train on all studies but one, test on that one
    loso_evaluation: bool = True
    reuse_deseq2: bool = True   # reuse DESeq2 from an earlier run with the same data settings (same counts in, same result out)
    # DESeq2's genes and design. "transcriptome": every expressed gene (after the biotype filter, before the
    # gene filter), so DESeq2's statistics and the GO background aren't limited to the models' gene panel;
    # "panel": the same genes as the models (the old behaviour).
    deseq2_scope: Literal["transcriptome", "panel"] = "transcriptome"
    deseq2_design: Optional[str] = None  # DESeq2 formula, e.g. "~ study + condition" or "~ condition". Terms:
                                         # condition (required; the flight vs ground test) and study (each sample's
                                         # OSD study). None = use deseq2_block_study. Overrides it when set.
    deseq2_block_study: bool = True      # design ~ study + condition (flight effect within studies), when there
                                         # are >= 2 studies and at least one has both groups
    deseq2_min_count: int = Field(default=10, ge=0)   # transcriptome: keep genes with >= this many reads in at
                                                      # least as many samples as the smaller group has
    coding_only: bool = True
    keep_biotypes: List[str] = ["protein_coding", "lncRNA"]
    enrichment: EnrichmentConfig = EnrichmentConfig()
    causal: CausalConfig = CausalConfig()   # CRISP causal ensemble (needs causal_service)
    tabpfn: TabPFNConfig = TabPFNConfig()   # TabPFN tabular foundation model (needs tabpfn_service)

class PipelineRequest(BaseModel):
    """Request to run full ML pipeline"""
    osd_ids: Optional[str] = None     # ← Add this for OSD IDs (comma-separated string)
    config: PipelineConfig
    dataset_id: Optional[str] = None  # ← Change this to Optional


class PipelineStatus(str, Enum):
    """Pipeline execution status"""
    PENDING = "pending"
    VALIDATING = "validating"
    TRANSFORMING = "transforming"
    TRAINING = "training"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"

class PipelineResponse(BaseModel):
    """Response from pipeline execution"""
    pipeline_id: str
    status: PipelineStatus
    message: str
    dataset_id: Optional[str] = None
    transformed_dataset_id: Optional[str] = None
    model_id: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    error: Optional[str] = None

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    services: Dict[str, bool]
