"""Registry of side-chain packers. Add a new model by registering its
`SidechainPacker` subclass here (or via `register_packer`) — callers select by name."""
from .base import SidechainPacker
from .models.ligandmpnn_sc import LigandMPNNSidechainPacker

_REGISTRY = {
    "ligandmpnn_sc": LigandMPNNSidechainPacker,
}


def register_packer(name, cls):
    if not issubclass(cls, SidechainPacker):
        raise TypeError(f"{cls} is not a SidechainPacker")
    _REGISTRY[name] = cls


def available_packers():
    return sorted(_REGISTRY)


def get_packer(name, **kwargs) -> SidechainPacker:
    """Instantiate a registered packer, e.g.
    get_packer('ligandmpnn_sc', checkpoint_path=..., device=...)."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown packer '{name}'; available: {available_packers()}")
    return _REGISTRY[name](**kwargs)
