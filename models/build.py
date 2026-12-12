import importlib

from utils import registry


MODELS = registry.Registry('models')

MODEL_MODULES = {
    'AdaPoinTr': 'models.AdaPoinTr',
    'GRNet': 'models.GRNet',
    'PointAttN': 'models.PointAttN',
    'PointSea': 'models.PointSea',
    'SnowFlakeNet': 'models.SnowFlakeNet',
    'SymmCompletion': 'models.SymmCompletion',
}


def import_model(name):
    if name not in MODEL_MODULES:
        raise KeyError(f'Unknown model "{name}". Available: {sorted(MODEL_MODULES)}')
    if MODELS.get(name) is None:
        importlib.import_module(MODEL_MODULES[name])


def build_model_from_cfg(cfg, **kwargs):
    """
    Build a dataset, defined by `dataset_name`.
    Args:
        cfg (eDICT): 
    Returns:
        Dataset: a constructed dataset specified by dataset_name.
    """
    import_model(cfg.NAME)
    return MODELS.build(cfg, **kwargs)
