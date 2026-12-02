#!/usr/bin/env python3
"""
DataServiceClient - Updated for Merged Multi-Dataset Service

The multi_dataset_service definitions are merged into data_service.proto,
so we import from data_service_pb2, not a separate multi_dataset_service_pb2
"""

import grpc
import logging
from typing import List, Dict, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# gRPC's default receive limit is 4 MB per message; one chunk of a raw study (~57k genes) is ~40-50 MB
MAX_MESSAGE_BYTES = 1024 * 1024 * 1024


class DataServiceClient:
    """Client for data service with multi-dataset support"""
    
    def __init__(self, host='localhost', port=50051, service_url=None):
        """
        Initialize data service client
        
        Args:
            host: Service host (default localhost)
            port: Service port (default 50051)
            service_url: Full service URL (e.g., "localhost:50051")
        """
        if service_url:
            self.service_url = service_url
        else:
            if ':' in host:
                self.service_url = host
            else:
                self.service_url = f"{host}:{port}"
        
        # Import here to avoid issues if protobuf files not yet generated
        try:
            #from data_service.generated import data_service_pb2, data_service_pb2_grpc
            #from generated import data_service_pb2, data_service_pb2_grpc
            from src.generated import data_service_pb2, data_service_pb2_grpc
            self.data_service_pb2 = data_service_pb2
            self.data_service_pb2_grpc = data_service_pb2_grpc
        except ImportError as e:
            logger.error(f"Failed to import protobuf modules: {e}")
            logger.error("Make sure to regenerate data_service.proto:")
            logger.error("  python regenerate_data_service_proto.py")
            raise
        
        self.channel = grpc.insecure_channel(self.service_url, options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ])
        self.multi_stub = self.data_service_pb2_grpc.MultiDatasetServiceStub(self.channel)

    def convert_feature_names(self, dataset_id: str) -> Dict:
        """Convert Ensembl IDs to gene symbols"""
        try:
            stub = self.data_service_pb2_grpc.DataServiceStub(self.channel)
        
            request = self.data_service_pb2.ConvertFeaturesRequest(
                dataset_id=dataset_id
            )
        
            response = stub.ConvertFeatureNames(request)
            
            return {
                "success": response.success,
                "converted_dataset_id": response.converted_dataset_id,
                "original_count": response.original_count,
                "converted_count": response.converted_count,
                "conversion_rate": float(response.conversion_rate),
                "error_message": response.error_message if not response.success else None
            }
        except Exception as e:
            logger.error(f"Error converting features: {e}")
            return {
                "success": False,
                "error_message": str(e)
            }

    def filter_by_cv(self, dataset_id: str, min_features: int, target_column: str=None) -> Dict:
        """Filter dataset by coefficient of variation"""
        try:
            # Create stub for DataService
            stub = self.data_service_pb2_grpc.DataServiceStub(self.channel)
        
            request = self.data_service_pb2.FilterByCVRequest(
                dataset_id=dataset_id,
                min_features=min_features,
                target_column=target_column or ""
            )
        
            response = stub.FilterByCV(request)
        
            return {
                "success": response.success,
                "filtered_dataset_id": response.filtered_dataset_id,
                "original_features": response.original_features,
                "filtered_features": response.filtered_features,
                "error_message": response.error_message if not response.success else None
            }
        except Exception as e:
            logger.error(f"Error filtering by CV: {e}")
            return {
                "success": False,
                "error_message": str(e)
            }

    def filter_by_biotype(self, dataset_id: str, keep_biotypes: List[str] = None,
                          protected_columns: List[str] = None, keep_unannotated: bool = False) -> Dict:
        """Keep only genes of the given biotypes (default protein_coding)"""
        try:
            stub = self.data_service_pb2_grpc.DataServiceStub(self.channel)
            request = self.data_service_pb2.FilterByBiotypeRequest(
                dataset_id=dataset_id,
                keep_biotypes=keep_biotypes or ["protein_coding"],
                protected_columns=[c for c in (protected_columns or []) if c],
                keep_unannotated=keep_unannotated,
            )
            response = stub.FilterByBiotype(request)
            return {
                "success": response.success,
                "filtered_dataset_id": response.filtered_dataset_id,
                "genes_before": response.genes_before,
                "genes_after": response.genes_after,
                "unannotated": response.unannotated,
                "removed_by_biotype": dict(response.removed_by_biotype),
                "error_message": response.error_message if not response.success else None,
            }
        except Exception as e:
            logger.error(f"Error filtering by biotype: {e}")
            return {"success": False, "error_message": str(e)}

    # ============================================================================
    # MULTI-DATASET SERVICE METHODS
    # ============================================================================
    
    def get_osd_ids_for_tissue(self, tissue_name: str) -> List[str]:
        """
        Get OSD IDs for a tissue type
        
        Args:
            tissue_name: Name of tissue (e.g., "liver", "muscle")
        
        Returns:
            List of OSD IDs for that tissue
        """
        try:
            request = self.data_service_pb2.GetOSDIDsRequest(tissue_name=tissue_name)
            response = self.multi_stub.GetOSDIDsForTissue(request)
            
            if not response.success:
                raise Exception(response.error_message)
            
            logger.info(f"Found {len(response.osd_ids)} OSD IDs for {tissue_name}")
            return list(response.osd_ids)
        except Exception as e:
            logger.error(f"Error getting OSD IDs for tissue {tissue_name}: {e}")
            raise
    
    def download_multiple_datasets(
        self,
        osd_ids: List[str],
        patterns: List[str] = None,
        factor_name: str = None,
        factor_values: List[str] = None,
        exclude_columns: List[str] = None,
        min_features: int = 1000,
        cv_step: float = 0.25
    ) -> Dict[str, str]:
        """
        Download multiple datasets
        
        Args:
            osd_ids: List of OSD IDs to download
            patterns: Optional list of patterns to filter samples
            factor_name: Name of factor for filtering
            factor_values: List of factor values to include
            exclude_columns: List of columns to exclude
            min_features: Minimum features after CV filtering
            cv_step: CV filtering threshold
        
        Returns:
            Dict mapping OSD ID -> dataset_id
        """
        try:
            if patterns is None:
                patterns = []
            if factor_values is None:
                factor_values = []
            if exclude_columns is None:
                exclude_columns = []
            
            request = self.data_service_pb2.DownloadMultipleDatasetsRequest(
                osd_ids=osd_ids,
                patterns=patterns,
                factor_name=factor_name or "",
                factor_values=factor_values,
                exclude_columns=exclude_columns,
                min_features=min_features,
                cv_step=cv_step
            )
            response = self.multi_stub.DownloadMultipleDatasets(request)
            
            if not response.success:
                raise Exception(response.error_message)
            
            logger.info(f"Downloaded {len(response.dataset_ids)} datasets")
            return dict(response.dataset_ids)
        except Exception as e:
            logger.error(f"Error downloading multiple datasets: {e}")
            raise
    
    def find_common_genes(self, dataset_ids: List[str]) -> List[str]:
        """
        Find genes common to all datasets
        
        Args:
            dataset_ids: List of dataset IDs to analyze
        
        Returns:
            List of common gene names
        """
        try:
            request = self.data_service_pb2.FindCommonGenesRequest(
                dataset_ids=dataset_ids
            )
            response = self.multi_stub.FindCommonGenes(request)
            
            if not response.success:
                raise Exception(response.error_message)
            
            logger.info(f"Found {response.count} common genes")
            return list(response.common_genes)
        except Exception as e:
            logger.error(f"Error finding common genes: {e}")
            raise
    
    def combine_datasets(
        self,
        dataset_ids: List[str],
        common_genes: List[str] = None,
        output_name: str = None
    ) -> Tuple[str, Dict[str, int], str]:
        """
        Combine multiple datasets into one
        
        Args:
            dataset_ids: List of dataset IDs to combine
            common_genes: Optional list of genes to keep (if None, will compute)
            output_name: Optional name for combined dataset
        
        Returns:
            Tuple of (combined_dataset_id, samples_per_source, condition_column)
        """
        try:
            if common_genes is None:
                common_genes = []
            
            logger.info(f"here is the number of common genes {len(common_genes)}") 
            logger.info(f"here is the list of dataset ids {dataset_ids}") 
            logger.info(f"here is the output name {output_name}") 
            request = self.data_service_pb2.CombineDatasetsRequest(
                dataset_ids=dataset_ids,
                common_genes=common_genes,
                output_name=output_name or ""
            )
            # JC this is the call that is failing
            response = self.multi_stub.CombineDatasets(request)
            logger.info(f"here is the response from self.multi_stub.CombineDatasets {response}") 
            if not response.success:
                raise Exception(response.error_message)
            
            logger.info(f"Combined dataset created: {response.combined_dataset_id}")
            logger.info(f"  Total samples: {response.total_samples}")
            logger.info(f"  Total genes: {response.total_genes}")
            
            return response.combined_dataset_id, dict(response.samples_per_source), response.condition_column
        except Exception as e:
            logger.error(f"Error combining datasets: {e}")
            raise
    
    def combine_by_tissue(
        self,
        tissue_name: str,
        patterns: List[str] = None,
        factor_name: str = None,
        factor_values: List[str] = None,
        min_features: int = 1000,
        cv_step: float = 0.25,
        output_name: str = None
    ) -> Tuple[str, Dict[str, int], str]:
        """
        Combine all datasets for a tissue in one call (convenience method)
        
        Args:
            tissue_name: Name of tissue to combine
            patterns: Optional patterns to filter samples
            factor_name: Name of factor for filtering
            factor_values: List of factor values to include
            min_features: Minimum features after CV filtering
            cv_step: CV filtering threshold
            output_name: Optional name for combined dataset
        
        Returns:
            Tuple of (combined_dataset_id, samples_per_source, condition_column)
        """
        try:
            if patterns is None:
                patterns = []
            if factor_values is None:
                factor_values = []
            
            request = self.data_service_pb2.CombineByTissueRequest(
                tissue_name=tissue_name,
                patterns=patterns,
                factor_name=factor_name or "",
                factor_values=factor_values,
                min_features=min_features,
                cv_step=cv_step,
                output_name=output_name or ""
            )
            response = self.multi_stub.CombineByTissue(request)
            
            if not response.success:
                raise Exception(response.error_message)
            
            logger.info(f"Combined {tissue_name} datasets: {response.combined_dataset_id}")
            logger.info(f"  Total samples: {response.total_samples}")
            logger.info(f"  Total genes: {response.total_genes}")
            
            return response.combined_dataset_id, dict(response.samples_per_source), response.condition_column
        except Exception as e:
            logger.error(f"Error combining by tissue: {e}")
            raise
    
    def close(self):
        """Close the channel"""
        self.channel.close()

    def upload_dataframe(self, df, dataset_id: str) -> str:
        """Store a DataFrame in the data service under dataset_id (parquet, so the sample index and
        column types are kept; also written to its disk, so it survives a data service restart).
        Returns the dataset id."""
        from io import BytesIO
        if not hasattr(self, "data_stub"):
            self.data_stub = self.data_service_pb2_grpc.DataServiceStub(self.channel)
        # The request message's name differs between proto versions; look it up from the service definition
        method = self.data_service_pb2.DESCRIPTOR.services_by_name["DataService"].methods_by_name["UploadDataset"]
        request_cls = getattr(self.data_service_pb2, method.input_type.name)
        buf = BytesIO()
        df.to_parquet(buf, index=True)
        try:
            resp = self.data_stub.UploadDataset(
                request_cls(file_content=buf.getvalue(), format="parquet", dataset_id=dataset_id), timeout=600)
        except grpc.RpcError as e:
            raise RuntimeError(f"UploadDataset({dataset_id}) failed: {e.code().name}: {e.details()}") from None
        if not resp.is_valid:
            raise RuntimeError(f"UploadDataset({dataset_id}) rejected: {'; '.join(resp.errors)}"
                               + (" (is the data service updated to accept parquet uploads?)"
                                  if any("Unsupported format" in e for e in resp.errors) else ""))
        logger.info(f"✓ Uploaded dataset {resp.dataset_id or dataset_id}: {df.shape}")
        return resp.dataset_id or dataset_id

    def get_dataset(self, dataset_id):
        """Fetch a dataset from the data service (streamed in chunks) as a DataFrame.
        Works for in-memory datasets too (filtered/converted ones are never written to disk).
        Raises a RuntimeError naming the gRPC status if the fetch fails."""
        import pandas as pd
        from io import BytesIO

        if not hasattr(self, "data_stub"):
            self.data_stub = self.data_service_pb2_grpc.DataServiceStub(self.channel)
        logger.info(f"Fetching dataset {dataset_id} from data service...")
        request = self.data_service_pb2.GetDatasetRequest(dataset_id=dataset_id)
        try:
            chunks = [chunk.data for chunk in self.data_stub.GetDataset(request, timeout=600)]
        except grpc.RpcError as e:
            raise RuntimeError(f"GetDataset({dataset_id}) failed: {e.code().name}: {e.details()}") from None
        if not chunks:
            raise FileNotFoundError(f"Dataset {dataset_id} not found")
        # Each chunk is a complete parquet file (a slice of rows), so read them one by one;
        # joining the bytes only worked when the whole dataset fit in one chunk
        parts = [pd.read_parquet(BytesIO(c)) for c in chunks]
        df = parts[0] if len(parts) == 1 else pd.concat(parts, axis=0)
        logger.info(f"✓ Loaded dataset {dataset_id}: {df.shape[0]} samples × {df.shape[1]} features "
                    f"({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})")
        return df


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    # Initialize client
    client = DataServiceClient('localhost', 50051)
    
    # Example 1: Get OSD IDs for liver tissue
    try:
        liver_osds = client.get_osd_ids_for_tissue("liver")
        print(f"Liver datasets: {liver_osds}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Example 2: Combine liver datasets in one call
    try:
        combined_id, samples_per_source, condition_col = client.combine_by_tissue(
            tissue_name="liver",
            factor_name="Factor Value[Spaceflight]",
            factor_values=["Ground Control", "Space Flight"],
            min_features=500
        )
        print(f"Combined dataset: {combined_id}")
        print(f"Samples per source: {samples_per_source}")
    except Exception as e:
        print(f"Error: {e}")
    
    client.close()
