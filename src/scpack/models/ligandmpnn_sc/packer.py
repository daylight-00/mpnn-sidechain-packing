"""LigandMPNN side-chain packer (reuses ligandmpnn_sc_v_32_002_16.pt, no retraining).

Internal representation: atom14 + MPNN 21-letter alphabet + the vendored OpenFold
geometry kernel (see _vendor/). Validated bit-exact vs the original LigandMPNN path
(sc_bridge/STAGE{1,2,3}_RESULTS.md). The module-level functions are the low-level
back-compat API; `LigandMPNNSidechainPacker` is the pluggable `SidechainPacker`.
"""
import copy

import numpy as np
import torch

from . import _vendor  # noqa: F401  (activates the import shim for the next 3 imports)
import sc_utils  # vendored
import features as _features  # vendored featurize + get_nearest_neighbours
from openfold.np import residue_constants as rc  # vendored

from ...base import SidechainPacker

# Foundry token order (STANDARD_AA + UNK) -> MPNN alphabet index.
FOUNDRY_TO_MPNN = [0, 14, 11, 2, 1, 13, 3, 5, 6, 7, 9, 8, 10, 4, 12, 15, 16, 18, 19, 17, 20]
MPNN_LETTERS = "ACDEFGHIKLMNPQRSTVWYX"
_ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL", "X": "UNK",
}
_PACKER_KWARGS = dict(
    node_features=128, edge_features=128, num_positional_embeddings=16,
    num_chain_embeddings=16, num_rbf=16, hidden_dim=128, num_encoder_layers=3,
    num_decoder_layers=3, atom_context_num=16, lower_bound=0.0, upper_bound=20.0,
    top_k=32, dropout=0.0, augment_eps=0.0, atom37_order=False, num_mix=3,
)


def build_packer(checkpoint_path, device):
    """Instantiate the Packer and load ligandmpnn_sc weights (strict)."""
    model = sc_utils.Packer(device=device, **_PACKER_KWARGS)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def foundry_features_to_protein_dict(feats, S_tokens, device):
    """Bridge Foundry MPNN `input_features` (+ sequence in Foundry token order) to
    the packer `protein_dict`. Fed by Foundry's own tokenization (no re-parse)."""
    fmap = torch.tensor(FOUNDRY_TO_MPNN, device=device)
    X = feats["X_backbone"][0].to(device).float()              # [L,4,3] N,CA,C,O
    mask = feats["residue_mask"][0].to(device).to(torch.int32)
    R_idx = feats["R_idx"][0].to(device).to(torch.int32)
    chain_labels = feats["chain_labels"][0].to(device).to(torch.int32)
    S = fmap[S_tokens[0].to(device).long()].to(torch.int32)    # MPNN alphabet

    Y = feats["Y"][0].to(device).float()
    Y_t = feats["Y_t"][0].to(device).to(torch.int32)           # atomic number
    Y_m = feats["Y_m"][0].to(device).to(torch.int32)
    keep = (Y_t != 1) & (Y_t != 0) & (Y_m == 1)                # drop H/unknown
    if bool(keep.any()):
        Y, Y_t = Y[keep], Y_t[keep]
        Y_m = torch.ones_like(Y_t)
    else:
        Y = torch.zeros([1, 3], device=device)
        Y_t = torch.zeros([1], dtype=torch.int32, device=device)
        Y_m = torch.zeros([1], dtype=torch.int32, device=device)

    L = X.shape[0]
    return {
        "X": X, "mask": mask, "Y": Y, "Y_t": Y_t, "Y_m": Y_m,
        "R_idx": R_idx, "chain_labels": chain_labels, "S": S,
        "chain_mask": torch.ones(L, dtype=torch.int32, device=device),
    }


def pack_protein_dict(protein_dict, model_sc, *, seed=111, num_denoising_steps=3,
                      num_samples=16, repack_everything=1, use_ligand_context=1,
                      device=None):
    """featurize -> seed -> pack_side_chains. Returns the packer output dict."""
    device = device or protein_dict["X"].device
    feat = _features.featurize(
        protein_dict, cutoff_for_score=8.0, use_atom_context=use_ligand_context,
        number_of_ligand_atoms=16, model_type="ligand_mpnn",
    )
    feat["S"] = feat["S"].long()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        out = sc_utils.pack_side_chains(
            copy.deepcopy(feat), model_sc, num_denoising_steps, num_samples,
            repack_everything,
        )
    return out


def packed_to_atom_array(X, X_m, S, R_idx, chain_labels, b_factors,
                         ligand_atom_array=None):
    """Build an AtomArray of packed protein side chains (+ optional ligand). Atom
    names come from the vendored `restype_name_to_atom14_names` (same atom14 order
    as the packer's output), so this is correct for all residue types incl. TRP."""
    import biotite.structure as struc
    atoms = []
    for i in range(X.shape[0]):
        res3 = _ONE_TO_THREE[MPNN_LETTERS[int(S[i])]]
        names = rc.restype_name_to_atom14_names[res3]
        chain = chr(ord("A") + int(chain_labels[i]))
        for s in range(14):
            nm = names[s]
            if not nm or not X_m[i, s]:
                continue
            a = struc.Atom(
                X[i, s].astype(np.float64),
                chain_id=chain, res_id=int(R_idx[i]), res_name=res3,
                atom_name=nm, element=nm[0], hetero=False,
            )
            a.b_factor = float(b_factors[i, s])
            atoms.append(a)
    arr = struc.array(atoms)
    arr.set_annotation("b_factor", np.array([a.b_factor for a in atoms], dtype=np.float32))
    if ligand_atom_array is not None:
        arr = arr + ligand_atom_array
    return arr


class LigandMPNNSidechainPacker(SidechainPacker):
    """Pluggable wrapper: holds a loaded packer and runs the full
    bridge -> featurize -> pack -> writeback pipeline."""

    name = "ligandmpnn_sc"

    def __init__(self, checkpoint_path, device):
        self.device = device
        self.model = build_packer(checkpoint_path, device)

    def pack(self, input_features, sequence_tokens, *, device=None, seed=111,
             ligand_atom_array=None, repack_everything=1, use_ligand_context=1,
             num_denoising_steps=3, num_samples=16):
        device = device or self.device
        pd = foundry_features_to_protein_dict(input_features, sequence_tokens, device)
        out = pack_protein_dict(
            pd, self.model, seed=seed, num_denoising_steps=num_denoising_steps,
            num_samples=num_samples, repack_everything=repack_everything,
            use_ligand_context=use_ligand_context, device=device,
        )
        aa = packed_to_atom_array(
            out["X"][0].cpu().numpy(), out["X_m"][0].cpu().numpy(),
            pd["S"].cpu().numpy(), pd["R_idx"].cpu().numpy(),
            pd["chain_labels"].cpu().numpy(), out["b_factors"][0].cpu().numpy(),
            ligand_atom_array=ligand_atom_array,
        )
        return aa, out
