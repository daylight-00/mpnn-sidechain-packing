"""Side-chain packing for Foundry MPNN.

Modular: pick an implementation by name via the registry; all implementations
satisfy `SidechainPacker`, so a future AtomWorks-native packer is a drop-in.

    import mpnn.packing as P
    packer = P.get_packer("ligandmpnn_sc", checkpoint_path=CKPT, device=dev)
    atom_array, out = packer.pack(input_features, S_sampled)   # Foundry MPNN output
    P.write_cif(atom_array, "designed_packed.cif")

See sc_bridge/STAGE{1,2,3}_RESULTS.md. The current packer reuses
`ligandmpnn_sc_v_32_002_16.pt` with no retraining (bit-exact vs original).
"""
from .base import SidechainPacker
from .registry import available_packers, get_packer, register_packer
from .io import write_cif, ligand_atom_array_from_foundry

# Back-compat low-level API (the ligandmpnn_sc functions).
from .models.ligandmpnn_sc import (
    LigandMPNNSidechainPacker,
    build_packer,
    foundry_features_to_protein_dict,
    pack_protein_dict,
    packed_to_atom_array,
)

__all__ = [
    "SidechainPacker", "get_packer", "available_packers", "register_packer",
    "write_cif", "ligand_atom_array_from_foundry",
    "LigandMPNNSidechainPacker", "build_packer",
    "foundry_features_to_protein_dict", "pack_protein_dict", "packed_to_atom_array",
]
