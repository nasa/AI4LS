# data_service/src/service.py

import grpc
import logging
import os
import json
import uuid
import hashlib
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO
import requests
import threading

from generated import data_service_pb2, data_service_pb2_grpc


from src.transformations import DataTransformer
from src.biotype_filter import filter_by_biotype

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# NASA OSDR API URLs
NASA_FILES_URL = "https://osdr.nasa.gov/osdr/data/osd/files/{osd_id}"
NASA_DOWNLOAD_URL = "https://osdr.nasa.gov{remote_url}"  # remote_url already has full path


class _DatasetNotFound(Exception):
    def __init__(self, dataset_id):
        super().__init__(f"Dataset {dataset_id} not found: not in memory and no {dataset_id}.parquet on disk. "
                         "Datasets made during a run (filtered, converted, transformed) live only in memory, so "
                         "they are lost if the data service restarts (e.g. after running out of memory).")

class DataServiceImpl(data_service_pb2_grpc.DataServiceServicer):
    """Implementation of DataService gRPC methods"""
    
    def __init__(self, dataset_path: str = "/app/datasets"):
        self.dataset_path = Path(dataset_path)
        self.dataset_path.mkdir(parents=True, exist_ok=True)

        self.transformer = DataTransformer()
        
        # In-memory cache
        self.datasets = {}
        
        # Download cache (maps download parameters to dataset_id)
        self.download_cache_file = self.dataset_path / "download_cache.json"
        self.download_cache = self._load_download_cache()
        
        logger.info(f"DataService initialized with dataset path: {self.dataset_path}")
        logger.info(f"Loaded {len(self.download_cache)} cached downloads")

       # Load Ensembl to gene symbol mapping
        self.ensembl_mapping = {}
        mapping_file = Path("/app/data/ensembl_to_symbol.csv")
        
        if mapping_file.exists():
            try:
                mapping_df = pd.read_csv(mapping_file, sep=',', header=0)
                # Create bidirectional mapping
                self.ensembl_mapping = dict(zip(
                    mapping_df['ensembl_id'],
                    mapping_df['gene_symbol']
                ))
                logger.info(f"✓ Loaded {len(self.ensembl_mapping)} Ensembl→Symbol mappings")
            except Exception as e:
                logger.warning(f"Failed to load Ensembl mapping: {e}")
        else:
            logger.warning(f"Ensembl mapping file not found: {mapping_file}")

    def ConvertFeatureNames(self, request, context):
        """Convert Ensembl IDs to gene symbols in dataset feature names"""
        try:
            dataset_id = request.dataset_id
            logger.info(f"Converting feature names for {dataset_id}...")
            
            # Load dataset (copy: the columns are renamed below, and the source may be shared)
            df = self.datasets.get(dataset_id)
            if df is not None:
                df = df.copy(deep=False)
            if df is None:
                return data_service_pb2.ConvertFeaturesResponse(
                    success=False,
                    error_message=f"Dataset {dataset_id} not found"
                )
            
            '''# Try to convert column names
            original_names = list(df.columns)
            converted_names = []
            conversion_count = 0
            
            for name in original_names:
                # Check if this looks like an Ensembl ID
                if name.startswith('ENS') or name in self.ensembl_mapping:
                    logger.debug(f"converting ID: {name}")
                    # Attempt conversion
                    symbol = self.ensembl_mapping.get(name, name)
                    converted_names.append(symbol)
                    if symbol != name:
                        conversion_count += 1
                        logger.info(f"  {name} → {symbol}")
                else:
                    converted_names.append(name)
                    logger.warn(f"couldn't convert gene ID: {name}")
           
            logger.info(f"converted names: {converted_names}") 
            # Rename columns
            df.columns = converted_names'''

            # Try to convert column names
            original_names = list(df.columns)
            converted_names = []
            conversion_count = 0
            unmapped = []

            for name in original_names:
                name_str = str(name)
                if name_str.startswith('ENS') or name in self.ensembl_mapping:
                    # Mapping may contain the key with a NaN/empty symbol, so check the value
                    symbol = self.ensembl_mapping.get(name)
                    if symbol is None and '.' in name_str:          # ENSMUSG000001.3 -> ENSMUSG000001
                        symbol = self.ensembl_mapping.get(name_str.split('.')[0])
                    if symbol is None or pd.isna(symbol) or str(symbol).strip() == '':
                        converted_names.append(name_str)            # keep the Ensembl ID
                        unmapped.append(name_str)
                    else:
                        converted_names.append(str(symbol).strip())
                        conversion_count += 1
                        logger.debug(f"  {name} → {symbol}")
                else:
                    converted_names.append(name_str)                # metadata column etc.

            logger.info(f"Converted {conversion_count} Ensembl IDs to symbols; "
                        f"{len(unmapped)} had no symbol and kept their Ensembl ID")

            # Several Ensembl IDs can map to the same symbol; make names unique
            seen = {}
            unique_names = []
            for n in converted_names:
                if n in seen:
                    seen[n] += 1
                    unique_names.append(f"{n}_{seen[n]}")
                else:
                    seen[n] = 0
                    unique_names.append(n)
            n_dupes = sum(v for v in seen.values())
            if n_dupes:
                logger.warning(f"{n_dupes} duplicate symbols renamed with _1, _2 ... suffixes")

            df.columns = unique_names
            
            # Store converted dataset
            converted_id = f"symbols_{uuid.uuid4().hex[:12]}"   # was symbols_{dataset_id[:8]} = always "symbols_filtered"
            self.datasets[converted_id] = df
            
            logger.info(f"✓ Converted {conversion_count}/{len(original_names)} feature names")
            
            return data_service_pb2.ConvertFeaturesResponse(
                success=True,
                converted_dataset_id=converted_id,
                original_count=len(original_names),
                converted_count=conversion_count,
                conversion_rate=conversion_count / len(original_names) if original_names else 0
            )
        
        except Exception as e:
            logger.error(f"Error converting features: {e}", exc_info=True)
            return data_service_pb2.ConvertFeaturesResponse(
                success=False,
                error_message=str(e)
            )

    
    def _load_download_cache(self):
        """Load download cache from disk"""
        if self.download_cache_file.exists():
            try:
                with open(self.download_cache_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading download cache: {e}")
                return {}
        return {}
    
    def _save_download_cache(self):
        """Save download cache to disk"""
        try:
            with open(self.download_cache_file, 'w') as f:
                json.dump(self.download_cache, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving download cache: {e}")
    
    def _save_dataset_to_disk(self, dataset_id: str, df: pd.DataFrame):
        """Save dataset to disk as parquet"""
        try:
            filepath = self.dataset_path / f"{dataset_id}.parquet"
            df.to_parquet(filepath, index=True)
            logger.info(f"Saved dataset {dataset_id} to {filepath}")
        except Exception as e:
            logger.error(f"Error saving dataset to disk: {e}")
    
    def _fetch_json(self, url: str):
        """Fetch JSON from URL"""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.json()
    
    def _fetch_text(self, url: str):
        """Fetch text content from URL"""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.text
    
    def _fetch_bytes(self, url: str):
        """Fetch binary content from URL"""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.content
    
    def _find_file(self, files, osd_key, patterns):
        """Find files matching patterns"""
        matches = []

        # DEBUG: Print the actual structure
        if "studies" in files:
            print(f"DEBUG: studies keys: {files['studies'].keys()}")
        if osd_key in files["studies"]:
            print(f"DEBUG: study data for {osd_key}: {files['studies'][osd_key].keys()}")
    
        # Handle different response structures
        if isinstance(files, dict):
            # New API structure: {"studies": {osd_key: {"study_files": [...]}}}
            if "studies" in files and osd_key in files["studies"]:
                study_data = files["studies"][osd_key]
                if "study_files" in study_data:
                    file_list = study_data["study_files"]
                else:
                    logger.error(f"No 'study_files' in study data. Keys: {study_data.keys()}")
                    return []
        
        # Handle different response structures
        if isinstance(files, dict):
            # New API structure: {"studies": {osd_key: {"study_files": [...]}}}
            if "studies" in files and osd_key in files["studies"]:
                study_data = files["studies"][osd_key]
                if "study_files" in study_data:
                    file_list = study_data["study_files"]
                else:
                    logger.error(f"No 'study_files' in study data")
                    return []
            # Old structure: {osd_key: {"files": [...]}}
            elif osd_key in files and "files" in files[osd_key]:
                file_list = files[osd_key]["files"]
            # Alternative: {"files": [...]}
            elif "files" in files:
                file_list = files["files"]
            else:
                logger.error(f"Unexpected files structure. Keys: {files.keys()}")
                return []
        elif isinstance(files, list):
            file_list = files
        else:
            logger.error(f"Unexpected files type: {type(files)}")
            return []
        
        # Extract filenames from file_list
        all_filenames = []
        for item in file_list:
            # Handle if item is a string (filename)
            if isinstance(item, str):
                filename = item
            # Handle if item is a dict with various possible keys
            elif isinstance(item, dict):
                filename = item.get("file_name", item.get("file_url", item.get("filename", "")))
            else:
                continue
            
            if filename:
                all_filenames.append(filename)
        
        logger.info(f"Total files available: {len(all_filenames)}")
        if all_filenames:
            logger.info(f"First 5 files: {all_filenames[:5]}")
        
        # Now search for matches
        for filename in all_filenames:
            # Check if all patterns match (case-insensitive)
            if all(p.lower() in filename.lower() for p in patterns):
                matches.append(filename)
        
        logger.info(f"Found {len(matches)} files matching patterns {patterns}")
        if not matches and all_filenames:
            logger.warning(f"No matches found. Looking for patterns: {patterns}")
            logger.warning(f"Sample filenames: {all_filenames[:10]}")
        
        return matches
    
    def _pick_rna_file(self, matches: list):
        """Pick the best RNA-seq file from matches"""
        # Prefer gene counts over transcript counts
        gene_files = [f for f in matches if 'gene' in f.lower()]
        if gene_files:
            return gene_files[0]
        return matches[0]
    
    def check_for_nans(self, df: pd.DataFrame):
        """Remove rows/columns with excessive NaNs"""
        # Remove rows with >50% NaN
        row_threshold = len(df.columns) * 0.5
        df = df.dropna(thresh=row_threshold)
        
        # Remove columns with >50% NaN
        col_threshold = len(df) * 0.5
        df = df.dropna(axis=1, thresh=col_threshold)
        
        return df

    def FilterByCV(self, request, context):
        """Filter dataset by coefficient of variation"""
        try:
            dataset_id = request.dataset_id
            min_features = request.min_features
            target_column = request.target_column
        
            logger.info(f"Filtering dataset {dataset_id} to {min_features} features by CV...")
        
            # Load dataset
            df = self.datasets.get(dataset_id)
            if df is None:
                return data_service_pb2.FilterByCVResponse(
                    success=False,
                    error_message=f"Dataset {dataset_id} not found"
                )
        
            original_features = df.shape[1]
        
            # Apply CV filtering
            df_filtered = self._filter_cvs(df, min_features=min_features)

            # Always add back target column if it exists
            if target_column and target_column in df.columns and target_column not in df_filtered.columns:
                df_filtered[target_column] = df[target_column]
        
            filtered_features = df_filtered.shape[1]
        
            # Save filtered dataset (unique id, so concurrent runs can't overwrite each other)
            filtered_id = f"filtered_{uuid.uuid4().hex[:12]}"
            self.datasets[filtered_id] = df_filtered
        
            logger.info(f"✓ Filtered {original_features} → {filtered_features} features")
        
            return data_service_pb2.FilterByCVResponse(
                success=True,
                filtered_dataset_id=filtered_id,
                original_features=original_features,
                filtered_features=filtered_features
            )
        except Exception as e:
            logger.error(f"Error filtering by CV: {e}", exc_info=True)
            return data_service_pb2.FilterByCVResponse(
                success=False,
                error_message=str(e)
            )

    def FilterByBiotype(self, request, context):
        """Keep only genes of the requested biotypes (default protein_coding), using a local GTF."""
        try:
            dataset_id = request.dataset_id
            keep_biotypes = list(request.keep_biotypes) or ["protein_coding"]

            df = self.datasets.get(dataset_id)
            if df is None:
                dataset_file = self.dataset_path / f"{dataset_id}.parquet"
                if not dataset_file.exists():
                    return data_service_pb2.FilterByBiotypeResponse(
                        success=False, error_message=f"Dataset {dataset_id} not found")
                df = pd.read_parquet(dataset_file)
                self.datasets[dataset_id] = df

            # The condition column is numeric (encoded 1/0), so protect it explicitly
            protected = set(request.protected_columns)
            protected.update(c for c in df.columns if 'Factor' in str(c) or 'Condition' in str(c))

            logger.info(f"Filtering {dataset_id} to biotypes {keep_biotypes} "
                        f"(protected: {sorted(protected)})...")
            df_filtered, report = filter_by_biotype(
                df,
                keep_biotypes=keep_biotypes,
                protected_columns=sorted(protected),
                keep_unannotated=request.keep_unannotated,
            )
            if report["genes_after"] == 0:
                return data_service_pb2.FilterByBiotypeResponse(
                    success=False,
                    genes_before=report["genes_before"],
                    unannotated=report["unannotated"],
                    error_message=(f"No genes left after keeping {keep_biotypes}. "
                                   f"{report['unannotated']} of {report['genes_before']} genes weren't in the GTF; "
                                   "check the GTF matches this organism."))

            filtered_id = f"coding_{uuid.uuid4().hex[:12]}"
            self.datasets[filtered_id] = df_filtered

            return data_service_pb2.FilterByBiotypeResponse(
                success=True,
                filtered_dataset_id=filtered_id,
                genes_before=report["genes_before"],
                genes_after=report["genes_after"],
                unannotated=report["unannotated"],
                removed_by_biotype={str(k): int(v) for k, v in report["removed_by_biotype"].items()},
            )
        except Exception as e:
            logger.error(f"Error filtering by biotype: {e}", exc_info=True)
            return data_service_pb2.FilterByBiotypeResponse(success=False, error_message=str(e))

    def _filter_cvs(self, df, start=None, step=None, min_features=1000):
        """
        NEW METHOD: Keep exactly top min_features most varied genes
    
        Args:
            df: DataFrame with samples x genes
            min_features: exact number of genes to keep (default: 1000)
            start, step: ignored (kept for backward compatibility)
    
        Returns:
            DataFrame with top min_features genes by coefficient of variation
        """
        logger.info("=" * 80)
        logger.info("FILTERING BY COEFFICIENT OF VARIATION")
        logger.info("=" * 80)
    
        # If we already have fewer genes than min_features, return as-is
        if df.shape[1] <= min_features:
            logger.info(f"Dataset has {df.shape[1]} genes, which is ≤ {min_features}. No filtering needed.")
            return df
    
        logger.info(f"Starting genes: {df.shape[1]}")
        logger.info(f"Target genes: {min_features}")
    
        # Step 1: Remove low-count genes (optional, but good for quality)
        logger.info(f"\nRemoving low-count genes...")
        min_count = df.shape[0] * 50
        numeric_sums = df.sum(numeric_only=True)
        cols_to_keep = numeric_sums[numeric_sums >= min_count].index
        df_filtered = df[cols_to_keep].copy()
        logger.info(f"After removing low-count: {df_filtered.shape[1]} genes")
    
        # Step 2: Calculate coefficient of variation for all genes (vectorized; was a per-gene loop)
        logger.info(f"\nCalculating coefficient of variation...")
        means = df_filtered.mean(axis=0)
        stds = df_filtered.std(axis=0, ddof=0)          # population SD, same as np.std
        cv = (stds / means).where(means != 0, 0.0)
    
        # Step 3: Sort by CV and select top min_features (stable: ties keep column order)
        logger.info(f"Selecting top {min_features} genes by CV...")
        order = np.argsort(-cv.to_numpy(), kind="stable")
        sorted_genes = [(cv.index[i], float(cv.iloc[i])) for i in order]
        top_genes = [gene for gene, _ in sorted_genes[:min_features]]
    
        logger.info(f"CV range: {sorted_genes[-1][1]:.6f} - {sorted_genes[0][1]:.6f}")
        logger.info(f"Top gene CV: {sorted_genes[0][0]} = {sorted_genes[0][1]:.6f}")
        logger.info(f"Bottom gene CV (rank {min_features}): {sorted_genes[min_features-1][0]} = {sorted_genes[min_features-1][1]:.6f}")
    
        # Step 4: Return DataFrame with top genes
        df_result = df_filtered[top_genes]
        logger.info(f"\nFiltered dataset: {df_result.shape[0]} samples × {df_result.shape[1]} genes")
    
        return df_result
    
    
    def transpose_df(self, df):
        # if num cols > num rows, assume cols = genes and rows = samples 
        logger.info(f"before transpose: head is {df.head()}")
        dft = df.T
        logger.info(f"after transpose: head is {dft.head()}")
        dft.columns = dft.iloc[0]
        dft.drop(dft.index[0], inplace=True)
        logger.info(f"after drop index: head is {dft.head()}")
        dft.rename_axis('sample', inplace=True)
        logger.info(f"after rename axis: head is {dft.head()}")
        return dft 

    
    def _generate_download_cache_key(self, osd_id, patterns, factor_name, 
                                     factor_values, exclude_columns):
        """Generate cache key for RAW downloads (no filtering/transformation)"""
        key_parts = [
            str(osd_id),
            ",".join(sorted(patterns)),
            factor_name,
            ",".join(sorted(factor_values)),
            ",".join(sorted(exclude_columns))
        ]
        key_string = "|".join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _build_dataset_info(self, dataset_id: str, df: pd.DataFrame, max_gene_details: int = 50):
        """Build DatasetInfo message from DataFrame.

        Per-column details are built for every non-numeric column (condition, source, ...)
        and only the first `max_gene_details` numeric (gene) columns. Doing all 57k genes
        one by one took ~20 s per study, even on a cache hit. column_names still lists every column.
        """
        numeric = df.select_dtypes(include="number").columns
        numeric_set = set(numeric)
        # Non-numeric columns, plus the condition column (stored as 1/0, so numeric)
        other = [c for c in df.columns
                 if c not in numeric_set or 'Factor' in str(c) or 'Condition' in str(c)]
        other_set = set(other)
        detail_cols = other + [c for c in numeric[:max_gene_details] if c not in other_set]

        null_counts = df[detail_cols].isnull().sum()
        head = df[detail_cols].head(20)

        columns_info = []
        for col in detail_cols:
            s = df[col]
            if col in numeric_set:
                dtype = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(s):
                dtype = "datetime"
            elif isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == "object":
                dtype = "categorical"
            else:
                dtype = "text"
            columns_info.append(data_service_pb2.ColumnInfo(
                name=str(col),
                dtype=dtype,
                null_count=int(null_counts[col]),
                sample_values=head[col].dropna().astype(str).head(3).tolist(),
            ))

        return data_service_pb2.DatasetInfo(
            dataset_id=dataset_id,
            num_rows=int(len(df)),
            num_columns=int(len(df.columns)),
            column_names=[str(c) for c in df.columns],
            sample_names=[str(s) for s in df.index],
            size_bytes=int(df.memory_usage(deep=False).sum()),
            columns=columns_info
        )

    def HealthCheck(self, request, context):
        """Health check endpoint"""
        return data_service_pb2.HealthCheckResponse(
            healthy=True,
            version="1.0.0"
        )
    
    def ValidateDataset(self, request, context):
        """Validate dataset parameters without downloading"""
        logger.info(f"ValidateDataset request: {request}")
        
        errors = []
        warnings = []
        
        # Basic validation
        if not request.osd_id:
            errors.append("osd_id is required")
        
        if not request.factor_name:
            warnings.append("factor_name not specified")
        
        if len(request.factor_values) == 0:
            warnings.append("factor_values not specified")
        
        return data_service_pb2.ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )

    def download_dataset(
        self,
        osd_id,
        dataset_id=None,
        patterns=None,
        factor_name="",
        factor_values=None,
        exclude_columns=None,
        min_features=1000,
        cv_step=0.25,
    ):
        """
        Internal Python API for downloading a dataset.

        This wraps the gRPC DownloadDataset() implementation and converts
        its protobuf response into the dictionary format expected by
        MultiDatasetCombiner.
        """

        if patterns is None:
            patterns = []

        if factor_values is None:
            factor_values = []

        if exclude_columns is None:
            exclude_columns = []

        request = data_service_pb2.DownloadRequest(
            osd_id=str(osd_id),
            dataset_id=str(dataset_id) if dataset_id else "",
            patterns=patterns,
            factor_name=factor_name or "",
            factor_values=factor_values,
            exclude_columns=exclude_columns,
            min_features=min_features,
            cv_step=cv_step,
        )

        # Your DownloadDataset implementation does not currently use
        # the gRPC context, so None is sufficient here.
        response = self.DownloadDataset(request, None)

        # Convert protobuf response to the dictionary expected by
        # MultiDatasetCombiner.
        result = {
            "is_valid": response.is_valid,
            "dataset_id": response.dataset_id,
            "errors": list(response.errors),
            "warnings": list(response.warnings),
            "dataset_info": {},
        }

        if response.HasField("dataset_info"):
            result["dataset_info"] = {
                "dataset_id": response.dataset_info.dataset_id,
                "num_rows": response.dataset_info.num_rows,
                "num_columns": response.dataset_info.num_columns,
            }

        return result
   
    def DownloadDataset(self, request, context):
        """
        Download an RNA-seq counts file from NASA OSDR, apply basic cleanup,
        add metadata/condition, and return RAW dataset (NO CV filtering).
        """
        logger.info(f"request in DownloadDataset: {request}")
        try:
            osd_id = request.osd_id
            patterns = list(request.patterns) or ["Unnormalized", "RSEM"]
            osd_key = f"OSD-{osd_id}"
            factor_name = request.factor_name
            factor_values = list(request.factor_values)
            exclude_columns = list(request.exclude_columns)

            # Generate cache key - ONLY based on download params (no cv_step/min_features)
            cache_dict = {
                "osd_id": osd_id,
                "patterns": sorted(patterns),
                "factor_name": factor_name or "",
                "factor_values": sorted(factor_values) if factor_values else [],
                "exclude_columns": sorted(exclude_columns) if exclude_columns else []
            }
            cache_str = json.dumps(cache_dict, sort_keys=True)
            cache_key = hashlib.md5(cache_str.encode()).hexdigest()
        
            # Check cache
            if cache_key in self.download_cache:
                cached_dataset_id = self.download_cache[cache_key]
                cached_file = self.dataset_path / f"{cached_dataset_id}.parquet"
                
                if cached_file.exists():
                    logger.info(f"✓ Found cached raw dataset for OSD-{osd_id}: {cached_dataset_id}")
                    
                    if cached_dataset_id not in self.datasets:
                        df = pd.read_parquet(cached_file)
                        self.datasets[cached_dataset_id] = df
                    
                    df = self.datasets[cached_dataset_id]
                    dataset_info = self._build_dataset_info(cached_dataset_id, df)
                    
                    return data_service_pb2.ValidationResult(
                        is_valid=True,
                        dataset_id=cached_dataset_id,
                        errors=[],
                        warnings=["Using cached raw dataset from previous download"],
                        dataset_info=dataset_info
                    )
                else:
                    logger.warning(f"Cached dataset file not found, will re-download")
                    del self.download_cache[cache_key]
                    self._save_download_cache()
        
            logger.info(f"Downloading OSD-{osd_id} (cache key: {cache_key})")

            # Step 1: fetch file listing
            files = self._fetch_json(NASA_FILES_URL.format(osd_id=osd_id))
            logger.info(f"API response type: {type(files)}")

            # Step 2: find matching files
            matches = self._find_file(files, osd_key, patterns)
            if not matches:
                return data_service_pb2.ValidationResult(
                    is_valid=False,
                    errors=[f"No files matched patterns {patterns} in {osd_key}"]
                )
            logger.info(f"Matched files: {matches}")

            # Step 3: pick best file (prefer rRNArm)
            rna_file = self._pick_rna_file(matches)
            logger.info(f"Downloading: {rna_file}")

            # Find the file entry in study_files to get remote_url
            study_files = files["studies"][osd_key]["study_files"]
            remote_url = None
            for file_entry in study_files:
                if file_entry.get("file_name") == rna_file:
                    remote_url = file_entry.get("remote_url")
                    break

            if not remote_url:
                return data_service_pb2.ValidationResult(
                    is_valid=False,
                    errors=[f"Could not find download URL for {rna_file}"]
                )


            # Step 4: download file content
            #download_url = NASA_DOWNLOAD_URL.format(osd_id=osd_id, filename=rna_file)
            download_url = NASA_DOWNLOAD_URL.format(remote_url=remote_url)
            logger.info(f"Download URL: {download_url}")
            rna_seq_text = self._fetch_text(download_url)

            # Step 5: parse into DataFrame
            sep = "\t" if "\t" in rna_seq_text.split("\n")[0] else ","
            df = pd.read_csv(StringIO(rna_seq_text), sep=sep)
            logger.info(f"Downloaded shape: {df.shape[0]} by {df.shape[1]}")

            # Step 6: replace nans with 0's
            df = self.check_for_nans(df)
            logger.info(f"After NaN replacement: {df.shape}")

            # Step 7: transpose df into samples x genes
            df = self.transpose_df(df)
            logger.info(f"After transpose: {df.shape[0]} samples × {df.shape[1]} genes")

            # Step 8: remove column names axis
            df.columns.name = None

            # Step 9: set dtype for entire dataframe
            df = df.astype(float)

            # Step 10: Download and add metadata
            matches = self._find_file(files, osd_key, ['metadata', 'zip'])
            if not matches:
                return data_service_pb2.ValidationResult(
                    is_valid=False,
                    errors=[f"No metadata files matched patterns ['metadata', 'zip'] in {osd_key}"]
                )
            
            meta_file = matches[0]
            # Get remote_url for metadata file
            remote_url = None
            for file_entry in study_files:
                if file_entry.get("file_name") == meta_file:
                    remote_url = file_entry.get("remote_url")
                    break

            if not remote_url:
                return data_service_pb2.ValidationResult(
                    is_valid=False,
                    errors=[f"Could not find download URL for metadata {meta_file}"]
                )

            #download_url = NASA_DOWNLOAD_URL.format(osd_id=osd_id, filename=meta_file)
            download_url = NASA_DOWNLOAD_URL.format(remote_url=remote_url)
            meta_zip_data = self._fetch_bytes(download_url)
            
            with open(meta_file, 'wb') as f:
                f.write(meta_zip_data)

            # Step 11: unzip metadata
            #dest_dir = 'TMP'
            dest_dir = '/tmp/metadata_extract'
            os.makedirs(dest_dir, exist_ok=True)
            with zipfile.ZipFile(meta_file, 'r') as zip_ref:
                zip_ref.extractall(dest_dir)

            # Step 12: read metadata
            metadata_file = 's_OSD-' + osd_id + '.txt'
            meta_path = os.path.join(dest_dir, metadata_file)
            meta = pd.read_csv(meta_path, sep='\t', header=0)

            # Check if factor_name exists in metadata
            if factor_name not in meta.columns:
                available_cols = [c for c in meta.columns if 'Factor' in c or 'factor' in c]
                return data_service_pb2.ValidationResult(
                    is_valid=False,
                    errors=[f"Factor '{factor_name}' not found in metadata. Available: {available_cols}"]
                )

            metadata = meta[['Sample Name', factor_name]]
            logger.info(f"Metadata shape: {metadata.shape}")

            # Step 13: combine condition with expression data
            '''conditions = []
            for sample in list(df.index):
                matching = metadata[metadata['Sample Name'] == sample][factor_name]
                if len(matching) > 0:
                    condition = matching.values[0]
                else:
                    condition = 'Unknown'
                conditions.append(condition)
            
            logger.info(f"Conditions: {conditions}")
            df[factor_name] = conditions'''
            
            # Step 13: combine condition with expression data
            conditions = []
            logger.info(f"Factor values for encoding: {factor_values}")

            for sample in list(df.index):
                matching = metadata[metadata['Sample Name'] == sample][factor_name]
                if len(matching) > 0:
                    condition = matching.values[0]
                else:
                    condition = 'Unknown'
    
                # Map based on factor_values
                # First value in factor_values = 1, second value = 0, everything else = -1 (or exclude)
                if len(factor_values) >= 1 and factor_values[0].lower() in condition.lower():
                    conditions.append(1)
                elif len(factor_values) >= 2 and factor_values[1].lower() in condition.lower():
                    conditions.append(0)
                else:
                    # If not in factor_values, mark as -1 or exclude
                    logger.warning(f"Sample {sample} has condition '{condition}' not in factor_values {factor_values}")
                    conditions.append(-1)  # Or you could skip this sample entirely

            logger.info(f"Encoded conditions: {conditions}")
            df[factor_name] = conditions

            # Optional: Filter out samples with -1 (unknown/excluded conditions)
            if -1 in conditions:
                df = df[df[factor_name] != -1]
                logger.info(f"After filtering unknown conditions: {df.shape}")

            # Step 14: validate and store RAW dataset
            errors = []
            warnings = []

            if df.empty:
                errors.append("Downloaded file produced an empty DataFrame")
            if len(df.columns) == 0:
                errors.append("Downloaded file has no columns")

            null_pct = df.isnull().sum().sum() / max(df.shape[0] * df.shape[1], 1)
            if null_pct > 0.5:
                warnings.append(f"Dataset has {null_pct:.1%} missing values")

            dataset_id = request.dataset_id or str(uuid.uuid4())
            
            if not errors:
                self.datasets[dataset_id] = df
                self._save_dataset_to_disk(dataset_id, df)
                
                # Add to cache
                self.download_cache[cache_key] = dataset_id
                self._save_download_cache()
                
                logger.info(f"✓ Stored RAW dataset {dataset_id}: {df.shape}")
                logger.info(f"  Columns include condition: {factor_name}")

            dataset_info = self._build_dataset_info(dataset_id, df)

            return data_service_pb2.ValidationResult(
                is_valid=len(errors) == 0,
                dataset_id=dataset_id,
                errors=errors,
                warnings=warnings,
                dataset_info=dataset_info
            )

        except Exception as e:
            msg = f"DownloadDataset failed: {e}"
            logger.error(msg, exc_info=True)
            return data_service_pb2.ValidationResult(is_valid=False, errors=[msg])
    def FilterDataset(self, request, context):
        """
        Apply CV filtering to raw dataset WITHOUT any transformations.
        For DESeq2 which needs raw counts but can benefit from feature filtering.
        """
        try:
            dataset_id = request.dataset_id
            cv_step = request.cv_step or 0.25
            min_features = request.min_features or 1000
        
            # Load raw dataset
            if dataset_id not in self.datasets:
                dataset_file = self.dataset_path / f"{dataset_id}.parquet"
                if not dataset_file.exists():
                    return data_service_pb2.FilterResponse(
                        success=False,
                        error_message=f"Dataset {dataset_id} not found"
                    )
                df = pd.read_parquet(dataset_file)
                self.datasets[dataset_id] = df
        
            df = self.datasets[dataset_id].copy()
            logger.info(f"Original shape: {df.shape}")
        
            # Extract condition column
            condition_cols = [col for col in df.columns if 'Factor' in col or 'Condition' in col]
            if condition_cols:
                condition_col_name = condition_cols[0]
                condition_values = df[condition_col_name].copy()
                df = df.drop(columns=condition_cols)
            else:
                condition_col_name = None
                condition_values = None

           
        
            # Apply CV filtering (samples × genes)
            if cv_step > 0 and min_features > 0:
                logger.info(f"Applying CV filtering...")
                df = self._filter_cvs(df, start=1, step=cv_step, min_features=min_features)
                logger.info(f"After CV filtering: {df.shape}")
        
            # Add condition back (NO transformations)
            if condition_values is not None and condition_col_name is not None:
                df[condition_col_name] = condition_values.values
        
            # Save filtered dataset
            new_id = f"{dataset_id}_filtered_{uuid.uuid4().hex[:8]}"
            self.datasets[new_id] = df
            self._save_dataset_to_disk(new_id, df)
        
            logger.info(f"✓ Created filtered dataset: {new_id}")
        
            dataset_info = self._build_dataset_info(new_id, df)
        
            return data_service_pb2.FilterResponse(
                success=True,
                filtered_dataset_id=new_id,
                dataset_info=dataset_info
            )
        
        except Exception as e:
            logger.error(f"FilterDataset failed: {e}", exc_info=True)
            return data_service_pb2.FilterResponse(
                success=False,
                error_message=str(e)
            )

    def TransformDataset(self, request, context):
        """
        Apply CV filtering and transformations to a RAW dataset.
        Input: raw dataset (samples × genes + condition)
        Output: transformed dataset (samples × filtered_genes + condition)
        """
        try:
            dataset_id = request.dataset_id
            transformations = list(request.transformations)  # e.g., ["log", "standardize"]
            cv_step = request.cv_step or 0.25
            min_features = request.min_features or 1000
            
            logger.info(f"Transforming dataset {dataset_id}")
            logger.info(f"  Transformations: {transformations}")
            logger.info(f"  CV step: {cv_step}")
            logger.info(f"  Min features: {min_features}")
            
            # Load dataset
            if dataset_id not in self.datasets:
                dataset_file = self.dataset_path / f"{dataset_id}.parquet"
                if not dataset_file.exists():
                    return data_service_pb2.TransformResponse(
                        success=False,
                        error_message=f"Dataset {dataset_id} not found"
                    )
                df = pd.read_parquet(dataset_file)
                self.datasets[dataset_id] = df
            
            df = self.datasets[dataset_id].copy()
            logger.info(f"Original shape: {df.shape}")
            
            # Step 1: Extract condition column
            condition_columns = [col for col in df.columns if 'Factor' in col or 'Condition' in col]
            if condition_columns:
                condition_col_name = condition_columns[0]
                condition_values = df[condition_col_name].copy()
                df = df.drop(columns=condition_columns)
                logger.info(f"Extracted condition column: '{condition_col_name}'")
                logger.info(f"  Condition distribution: {condition_values.value_counts().to_dict()}")
            else:
                condition_col_name = None
                condition_values = None
                logger.info("No condition column found")
            
            # Now df is: samples × genes (all numeric)
            logger.info(f"Expression matrix: {df.shape[0]} samples × {df.shape[1]} genes")
            
            # Step 2: Apply CV filtering (assumes samples × genes)
            if cv_step > 0 and min_features > 0:
                logger.info(f"Applying CV filtering (start=1, step={cv_step}, min={min_features})...")
                df = self._filter_cvs(df, start=1, step=cv_step, min_features=min_features)
                logger.info(f"After CV filtering: {df.shape[0]} samples × {df.shape[1]} genes")
            
            # Step 3: Apply transformations
            for transform_type in transformations:
                columns = list(df.columns)  # Apply to all gene columns
                
                if transform_type == "log" or transform_type == "l":
                    logger.info("Applying log transformation...")
                    df = self.transformer.log_transform(df, columns)
                
                elif transform_type == "standardize" or transform_type == "s":
                    logger.info("Applying standardization...")
                    df = self.transformer.standardize(df, columns)
                
                elif transform_type == "normalize" or transform_type == "n":
                    logger.info("Applying normalization...")
                    df = self.transformer.normalize(df, columns)
                
                elif transform_type == "tpm" or transform_type == "t":
                    logger.info("Applying TPM transformation...")
                    df = self.transformer.tpm_transform(df, columns)
                
                elif transform_type == "one_hot_encode":
                    logger.info("Applying one-hot encoding...")
                    df = self.transformer.one_hot_encode(df, columns)
                
                else:
                    logger.warning(f"Unknown transformation: {transform_type}")
            
            # Step 4: Add condition column back
            if condition_values is not None and condition_col_name is not None:
                df[condition_col_name] = condition_values.values
                logger.info(f"✓ Added condition column '{condition_col_name}' back")
            
            logger.info(f"Final transformed shape: {df.shape}")
            
            # Step 5: Save transformed dataset
            new_id = f"{dataset_id}_transformed_{uuid.uuid4().hex[:8]}"
            self.datasets[new_id] = df
            self._save_dataset_to_disk(new_id, df)
            
            logger.info(f"✓ Created transformed dataset: {new_id}")
            
            # Build response
            dataset_info = self._build_dataset_info(new_id, df)
            
            return data_service_pb2.TransformResponse(
                success=True,
                transformed_dataset_id=new_id,
                dataset_info=dataset_info
            )
            
        except Exception as e:
            logger.error(f"TransformDataset failed: {e}", exc_info=True)
            return data_service_pb2.TransformResponse(
                success=False,
                error_message=str(e)
            ) 
    def UploadDataset(self, request, context):
        """Upload dataset (legacy - for backward compatibility)"""
        try:
            from io import BytesIO
            dataset_id = request.dataset_id or str(uuid.uuid4())
            
            if request.format == "parquet":
                # keeps the sample index and column types (used by the orchestration service)
                df = pd.read_parquet(BytesIO(request.file_content))
            elif request.format == "csv":
                df = pd.read_csv(BytesIO(request.file_content))
            elif request.format == "json":
                df = pd.read_json(BytesIO(request.file_content))
            else:
                return data_service_pb2.ValidationResult(
                    is_valid=False,
                    errors=[f"Unsupported format: {request.format}"]
                )
            
            # Exclude columns if specified
            exclude_columns = list(request.exclude_columns) if request.exclude_columns else []
            if exclude_columns:
                df = df.drop(columns=exclude_columns, errors='ignore')
            
            errors = []
            warnings = []
            
            if df.empty:
                errors.append("Dataset is empty")
            if len(df.columns) == 0:
                errors.append("Dataset has no columns")
            
            if not errors:
                self.datasets[dataset_id] = df
                self._save_dataset_to_disk(dataset_id, df)
                logger.info(f"Uploaded dataset {dataset_id}: {df.shape}")
            
            dataset_info = self._build_dataset_info(dataset_id, df)
            
            return data_service_pb2.ValidationResult(
                is_valid=len(errors) == 0,
                dataset_id=dataset_id,
                errors=errors,
                warnings=warnings,
                dataset_info=dataset_info
            )
            
        except Exception as e:
            logger.error(f"UploadDataset error: {e}", exc_info=True)
            return data_service_pb2.ValidationResult(
                is_valid=False,
                errors=[str(e)]
            )
    
    def ApplyTransformation(self, request, context):
        """Apply transformations (legacy - redirects to TransformDataset)"""
        try:
            dataset_id = request.dataset_id
            
            # Convert old transformation format to new
            transform_names = []
            for t in request.transformations:
                if t.type in ["log", "standardize", "normalize"]:
                    transform_names.append(t.type)
            
            # Call new TransformDataset
            new_request = data_service_pb2.TransformRequest(
                dataset_id=dataset_id,
                transformations=transform_names,
                cv_step=0.25,
                min_features=1000
            )
            
            response = self.TransformDataset(new_request, context)
            
            # Convert response to old format
            return data_service_pb2.TransformationResult(
                success=response.success,
                transformed_dataset_id=response.transformed_dataset_id,
                error_message=response.error_message,
                transformed_info=response.dataset_info
            )
            
        except Exception as e:
            logger.error(f"ApplyTransformation error: {e}", exc_info=True)
            return data_service_pb2.TransformationResult(
                success=False,
                error_message=str(e)
            )
    
    def GetDatasetInfo(self, request, context):
        """Get dataset info"""
        try:
            dataset_id = request.dataset_id
            
            # Load from disk if not in memory
            if dataset_id not in self.datasets:
                dataset_file = self.dataset_path / f"{dataset_id}.parquet"
                if not dataset_file.exists():
                    raise _DatasetNotFound(dataset_id)
                
                df = pd.read_parquet(dataset_file)
                self.datasets[dataset_id] = df
            
            df = self.datasets[dataset_id]
            return self._build_dataset_info(dataset_id, df)
            
        except _DatasetNotFound as e:
            logger.error(f"GetDatasetInfo: {e}")
            context.abort(grpc.StatusCode.NOT_FOUND, str(e))
        except Exception as e:
            logger.error(f"GetDatasetInfo error: {e}", exc_info=True)
            context.abort(grpc.StatusCode.INTERNAL, f"{type(e).__name__}: {e}")
    
    def GetDataset(self, request, context):
        """Stream dataset back to client"""
        try:
            dataset_id = request.dataset_id
            logger.info(f"GetDataset requested for: {dataset_id}")
            logger.info(f"Datasets in self.datasets: {list(self.datasets.keys())}")
            logger.info(f"dataset_id in self.datasets: {dataset_id in self.datasets}")
            logger.info(f"self.dataset_path: {self.dataset_path}")
            logger.info(f"Datasets in cache: {list(self.datasets.keys())}")  # ← ADD THIS

            chunk_size = request.chunk_size or 10000
        
            # Load from disk if not in memory
            if dataset_id not in self.datasets:
                logger.warning(f"Dataset {dataset_id} not in memory cache, checking disk...")
                dataset_file = self.dataset_path / f"{dataset_id}.parquet"
                logger.info(f"Looking for file at: {dataset_file}")
                logger.info(f"File exists: {dataset_file.exists()}")
                if not dataset_file.exists():
                    raise _DatasetNotFound(dataset_id)
            
                df = pd.read_parquet(dataset_file)
                self.datasets[dataset_id] = df
        
            df = self.datasets[dataset_id]
        
            # Stream by ROWS
            num_chunks = (len(df) + chunk_size - 1) // chunk_size
            logger.info(f"Streaming {len(df)} rows in {num_chunks} chunks")
        
            for i in range(num_chunks):
                try:
                    start_idx = i * chunk_size
                    end_idx = min((i + 1) * chunk_size, len(df))
                    chunk_df = df.iloc[start_idx:end_idx]
                
                    #csv_data = chunk_df.to_csv(index=True)
                    parquet_bytes = chunk_df.to_parquet()
                
                    '''yield data_service_pb2.DataChunk(
                        data=csv_data.encode('utf-8'),
                        chunk_number=i,
                        is_final=(i == num_chunks - 1)
                    )'''
                    yield data_service_pb2.DataChunk(
                        data=parquet_bytes,
                        chunk_number=i,
                        is_final=(i == num_chunks - 1)
                    )
                except Exception as e:
                    logger.error(f"Error in chunk {i}: {e}", exc_info=True)
                    raise
        
            logger.info(f"Finished streaming dataset {dataset_id}")
    
        except _DatasetNotFound as e:
            # (context.abort inside the try used to be caught below and re-sent as INTERNAL with no message)
            logger.error(f"GetDataset: {e}")
            context.abort(grpc.StatusCode.NOT_FOUND, str(e))
        except Exception as e:
            logger.error(f"GetDataset error: {e}", exc_info=True)
            context.abort(grpc.StatusCode.INTERNAL, f"{type(e).__name__}: {e}") 

    def StreamDataset(self, request, context):
        """Stream dataset (alias for GetDataset)"""
        return self.GetDataset(request, context)

# ============================================================================
# ADD THIS TO THE END OF service.py
# ============================================================================


from src.multi_dataset_combiner import MultiDatasetCombiner, TISSUE_REGISTRY


class MultiDatasetServiceImpl(data_service_pb2_grpc.MultiDatasetServiceServicer):
    """Implementation of MultiDatasetService gRPC methods"""
    
    def __init__(self, data_service_impl):
        """
        Initialize with reference to DataServiceImpl so we can access its data_client
        
        Args:
            data_service_impl: The DataServiceImpl instance from server.py
        """
        self.data_service = data_service_impl
        self.combiner = MultiDatasetCombiner(data_service_impl)  # Pass data_service as the "client"
        self._combine_locks = {}
        self._combine_locks_guard = threading.Lock()
        logger.info("MultiDatasetService initialized")
    
    def GetOSDIDsForTissue(self, request, context):
        """Get OSD IDs for a tissue type"""
        try:
            osd_ids = self.combiner.get_osd_ids_for_tissue(request.tissue_name)
            return data_service_pb2.GetOSDIDsResponse(
                success=True,
                osd_ids=osd_ids
            )
        except Exception as e:
            logger.error(f"Error getting OSD IDs for tissue {request.tissue_name}: {e}")
            #return multi_dataset_service_pb2.GetOSDIDsResponse(
            return data_service_pb2.GetOSDIDsResponse(
                success=False,
                error_message=str(e)
            )
    
    def DownloadMultipleDatasets(self, request, context):
        """Download multiple datasets"""
        try:
            osd_ids = list(request.osd_ids)
            patterns = list(request.patterns) if request.patterns else []
            exclude_columns = list(request.exclude_columns) if request.exclude_columns else []
            
            datasets = self.combiner.download_multiple_datasets(
                osd_ids=osd_ids,
                patterns=patterns,
                factor_name=request.factor_name,
                factor_values=list(request.factor_values),
                exclude_columns=exclude_columns,
                min_features=request.min_features if request.min_features > 0 else 1000,
                cv_step=request.cv_step if request.cv_step > 0 else 0.25
            )
            
            # Build response mapping
            dataset_ids = {}
            sample_counts = {}
            for osd_id, df in datasets.items():
                #dataset_id = osd_id
                #dataset_ids[osd_id] = dataset_id
                #sample_counts[osd_id] = str(len(df))
                dataset_ids[osd_id] = osd_id  # ✓ Return OSD ID, file is saved as OSD ID
                sample_counts[osd_id] = str(len(df))
            
            #return multi_dataset_service_pb2.DownloadMultipleDatasetsResponse(
            return data_service_pb2.DownloadMultipleDatasetsResponse(
                success=True,
                dataset_ids=dataset_ids,
                sample_counts=sample_counts
            )
        except Exception as e:
            logger.error(f"Error downloading multiple datasets: {e}")
            #return multi_dataset_service_pb2.DownloadMultipleDatasetsResponse(
            return data_service_pb2.DownloadMultipleDatasetsResponse(
                success=False,
                error_message=str(e)
            )
    
    def FindCommonGenes(self, request, context):
        """Find common genes across datasets"""
        try:
            # Load datasets from disk based on dataset_ids
            datasets = {}
            for dataset_id in request.dataset_ids:
                dataset_path = Path("./datasets") / f"{dataset_id}.parquet"
                if dataset_path.exists():
                    datasets[dataset_id] = pd.read_parquet(dataset_path)
            
            if not datasets:
                raise ValueError("No datasets found on disk")
            
            common_genes = self.combiner.find_common_genes(datasets)
            
            #return multi_dataset_service_pb2.FindCommonGenesResponse(
            return data_service_pb2.FindCommonGenesResponse(
                success=True,
                common_genes=list(common_genes),
                count=len(common_genes)
            )
        except Exception as e:
            logger.error(f"Error finding common genes: {e}")
            #return multi_dataset_service_pb2.FindCommonGenesResponse(
            return data_service_pb2.FindCommonGenesResponse(
                success=False,
                error_message=str(e)
            )
    
    def _load_dataset(self, dataset_id: str) -> pd.DataFrame:
        """Dataset from the shared in-memory cache, else from disk (and then cached)."""
        df = self.data_service.datasets.get(dataset_id)
        if df is None:
            path = self.data_service.dataset_path / f"{dataset_id}.parquet"
            if not path.exists():
                raise ValueError(f"Dataset {dataset_id} not found in memory or at {path}")
            df = pd.read_parquet(path)
            self.data_service.datasets[dataset_id] = df
        return df

    def _combined_cache_key(self, dataset_ids, common_genes) -> str:
        """Same studies + same raw files + same gene list -> same key.

        Each raw file's size and modification time are included, so if a study is
        re-downloaded (e.g. with different factor values) the old combination isn't reused.
        """
        parts = []
        for dataset_id in sorted(dataset_ids):
            path = self.data_service.dataset_path / f"{dataset_id}.parquet"
            st = path.stat() if path.exists() else None
            parts.append(f"{dataset_id}:{st.st_size if st else 0}:{int(st.st_mtime) if st else 0}")
        genes_hash = hashlib.md5(",".join(sorted(common_genes or [])).encode()).hexdigest()
        return hashlib.md5(("|".join(parts) + "|" + genes_hash).encode()).hexdigest()[:16]

    def _combine_response(self, combined_id: str, combined_df: pd.DataFrame):
        samples_per_source = {str(k): int(v) for k, v in combined_df['source_dataset'].value_counts().items()}
        condition_column = next((c for c in combined_df.columns if 'Factor' in c or 'Condition' in c), None)
        return data_service_pb2.CombineDatasetsResponse(
            success=True,
            combined_dataset_id=combined_id,
            total_samples=len(combined_df),
            total_genes=len([c for c in combined_df.columns if c not in ['source_dataset', condition_column or '']]),
            samples_per_source=samples_per_source,
            condition_column=condition_column or ""
        )

    def CombineDatasets(self, request, context):
        """Combine multiple datasets into one (reused when the same studies are requested again)"""
        try:
            dataset_ids = list(request.dataset_ids)
            common_genes = list(request.common_genes) if request.common_genes else None

            # Reuse an earlier combination of exactly these studies
            combined_id = f"combined_{self._combined_cache_key(dataset_ids, common_genes)}"
            output_path = self.data_service.dataset_path / f"{combined_id}.parquet"

            # One combine per set of studies: parallel runs asking for the same studies
            # wait here for the first one to finish, then reuse its result
            with self._combine_locks_guard:
                key_lock = self._combine_locks.setdefault(combined_id, threading.Lock())
            with key_lock:
                return self._combine_locked(combined_id, output_path, dataset_ids, common_genes)
        except Exception as e:
            logger.error(f"Error combining datasets: {e}", exc_info=True)
            return data_service_pb2.CombineDatasetsResponse(
                success=False,
                error_message=str(e)
            )

    def _combine_locked(self, combined_id, output_path, dataset_ids, common_genes):
        """Body of CombineDatasets, run while holding the lock for this set of studies."""
        if combined_id in self.data_service.datasets or output_path.exists():
            combined_df = self._load_dataset(combined_id)
            logger.info(f"✓ Reusing combined dataset {combined_id} for studies {sorted(dataset_ids)}")
            return self._combine_response(combined_id, combined_df)

        # Use the copies already in memory instead of re-reading each parquet file
        datasets = {}
        for dataset_id in dataset_ids:
            try:
                datasets[dataset_id] = self._load_dataset(dataset_id)
            except ValueError as e:
                logger.warning(str(e))
        if not datasets:
            raise ValueError("None of the requested datasets were found")
        logger.info(f"Combining {len(datasets)} datasets: "
                    f"{ {k: v.shape for k, v in datasets.items()} }")

        combined_df, dataset_map = self.combiner.combine_datasets(
            datasets=datasets,
            common_genes=common_genes
        )

        # Write to a temp file and rename, so a parallel run never reads a half-written file
        tmp_path = output_path.with_suffix(f".tmp-{uuid.uuid4().hex[:8]}")
        combined_df.to_parquet(tmp_path)
        os.replace(tmp_path, output_path)
        self.data_service.datasets[combined_id] = combined_df
        logger.info(f"✓ Saved combined dataset: {output_path}")

        return self._combine_response(combined_id, combined_df)

    def CombineByTissue(self, request, context):
        """Combine datasets by tissue name (convenience method)"""
        try:
            # Step 1: Get OSD IDs for tissue
            osd_ids = self.combiner.get_osd_ids_for_tissue(request.tissue_name)
            
            # Step 2: Download datasets
            patterns = list(request.patterns) if request.patterns else []
            datasets = self.combiner.download_multiple_datasets(
                osd_ids=osd_ids,
                patterns=patterns,
                factor_name=request.factor_name,
                factor_values=list(request.factor_values),
                min_features=request.min_features if request.min_features > 0 else 1000,
                cv_step=request.cv_step if request.cv_step > 0 else 0.25
            )
            
            # Step 3: Find common genes
            common_genes = self.combiner.find_common_genes(datasets)
            
            # Step 4: Combine datasets
            combined_df, dataset_map = self.combiner.combine_datasets(
                datasets=datasets,
                common_genes=common_genes
            )
            
            # Save combined dataset
            combined_id = str(uuid.uuid4())
            output_path = Path("./datasets") / f"{combined_id}.parquet"
            combined_df.to_parquet(output_path)
            
            # Count samples per source
            samples_per_source = {}
            for source, count in combined_df['source_dataset'].value_counts().items():
                samples_per_source[source] = int(count)
            
            # Find condition column
            condition_column = None
            for col in combined_df.columns:
                if 'Factor' in col or 'Condition' in col:
                    condition_column = col
                    break
            
            #return multi_dataset_service_pb2.CombineByTissueResponse(
            return data_service_pb2.CombineByTissueResponse(
                success=True,
                combined_dataset_id=combined_id,
                total_samples=len(combined_df),
                total_genes=len([c for c in combined_df.columns if c not in ['source_dataset', condition_column or '']]),
                samples_per_source=samples_per_source,
                condition_column=condition_column or ""
            )
        except Exception as e:
            logger.error(f"Error combining by tissue: {e}")
            #return multi_dataset_service_pb2.CombineByTissueResponse(
            return data_service_pb2.CombineByTissueResponse(
                success=False,
                error_message=str(e)
            )
