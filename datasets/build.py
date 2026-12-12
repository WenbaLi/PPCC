import importlib

from utils import registry


DATASETS = registry.Registry('dataset')

# DATASET_MODULES = {
#     'Completion3D': 'datasets.Completion3DDataset',
#     'KITTI': 'datasets.KITTIDataset',
#     'PCN': 'datasets.PCNDataset',
#     'PCNv2': 'datasets.PCNDataset',
#     'Projected_ShapeNet': 'datasets.Projected_ShapeNet',
#     'ShapeNet': 'datasets.ShapeNet55Dataset',
# }
DATASET_MODULES = {
    'PCN': 'datasets.PCNDataset',
}



def import_dataset(name):
    if name not in DATASET_MODULES:
        raise KeyError(f'Unknown dataset "{name}". Available: {sorted(DATASET_MODULES)}')
    if DATASETS.get(name) is None:
        importlib.import_module(DATASET_MODULES[name])


def build_dataset_from_cfg(cfg, default_args = None):
    """
    Build a dataset, defined by `dataset_name`.
    Args:
        cfg (eDICT): 
    Returns:
        Dataset: a constructed dataset specified by dataset_name.
    """
    import_dataset(cfg.NAME)
    return DATASETS.build(cfg, default_args = default_args)
