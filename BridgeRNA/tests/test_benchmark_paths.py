"""Check portable benchmark input resolution without opening source datasets."""
from pathlib import Path
import importlib.util,json

def load_paths():
 p=Path(__file__).resolve().parents[1]/'benchmarks/_shared/release_paths.py'
 spec=importlib.util.spec_from_file_location('benchmark_paths_test',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module

def test_external_root_and_packaged_vocabulary(tmp_path,monkeypatch):
 monkeypatch.setenv('BRIDGERNA_BENCHMARK_ASSETS',str(tmp_path))
 m=load_paths()
 assert m.external_asset('data/tcga/example.h5')==tmp_path/'data/tcga/example.h5'
 assert m.external_asset('data/ensembl/canonical_genes.csv').is_file()


def test_model_bundle_and_config_resolution(tmp_path,monkeypatch):
 assets=tmp_path/'assets';bundle=tmp_path/'bundle'
 monkeypatch.setenv('BRIDGERNA_BENCHMARK_ASSETS',str(assets));monkeypatch.setenv('BRIDGERNA_MODEL_BUNDLE',str(bundle))
 m=load_paths();config=tmp_path/'config.json';config.write_text(json.dumps({'matrix':'external_assets/data/x.npy','checkpoint':'external_assets/model/r7hnr92k/best_model.pt','seed':42}))
 c=m.load_benchmark_json(config)
 assert c['matrix']==str(assets/'data/x.npy') and c['checkpoint']==str(bundle/'model.pt') and c['seed']==42
