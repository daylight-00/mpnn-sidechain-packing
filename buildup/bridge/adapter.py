"""
AtomWorks `AtomArray` -> LigandMPNN packer `protein_dict` adapter.

This is the ONLY new code Strategy A needs on the input side: it reproduces
`data_utils.parse_PDB`'s output dict from an AtomWorks-parsed structure. The
(reused, verbatim) `data_utils.featurize` + `sc_utils.pack_side_chains` then run
unchanged. Validated bit-exact against the original pipeline (see validate_stage1.py).

Requires: PYTHONPATH includes /home/hwjang/design/atomworks/src
"""
import numpy as np
import torch

# LigandMPNN spec constants (verbatim from data_utils.parse_PDB).
RESTYPE_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
RESTYPE_STR_TO_INT = {
    "A": 0, "C": 1, "D": 2, "E": 3, "F": 4, "G": 5, "H": 6, "I": 7, "K": 8,
    "L": 9, "M": 10, "N": 11, "P": 12, "Q": 13, "R": 14, "S": 15, "T": 16,
    "V": 17, "W": 18, "Y": 19, "X": 20,
}
WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O", "TIP", "TIP3", "SOL"}

# atom37 name->slot order, verbatim from data_utils.parse_PDB (note O=4, CB=3).
ATOM_ORDER = {
    "N": 0, "CA": 1, "C": 2, "CB": 3, "O": 4, "CG": 5, "CG1": 6, "CG2": 7,
    "OG": 8, "OG1": 9, "SG": 10, "CD": 11, "CD1": 12, "CD2": 13, "ND1": 14,
    "ND2": 15, "OD1": 16, "OD2": 17, "SD": 18, "CE": 19, "CE1": 20, "CE2": 21,
    "CE3": 22, "NE": 23, "NE1": 24, "NE2": 25, "OE1": 26, "OE2": 27, "CH2": 28,
    "NH1": 29, "NH2": 30, "OH": 31, "CZ": 32, "CZ2": 33, "CZ3": 34, "NZ": 35,
    "OXT": 36,
}
# backbone slots within atom37, used to build X=[N,CA,C,O] and the residue mask.
_BB37 = [ATOM_ORDER["N"], ATOM_ORDER["CA"], ATOM_ORDER["C"], ATOM_ORDER["O"]]


# Foundry token order (STANDARD_AA + UNK, 3-letter alphabetical) -> MPNN index,
# derived via 1-letter codes "ARNDCQEGHILKMFPSTWYVX" -> RESTYPE_STR_TO_INT.
FOUNDRY_TO_MPNN = [0, 14, 11, 2, 1, 13, 3, 5, 6, 7, 9, 8, 10, 4, 12, 15, 16, 18, 19, 17, 20]


def foundry_features_to_protein_dict(feats, S_tokens, device):
    """Bridge Foundry MPNN `input_features` (+ a sequence in Foundry token order)
    to the LigandMPNN packer `protein_dict`. This is the Stage-2/3 path: the packer
    is fed by Foundry's own tokenization (no re-parse), so residue handling matches
    the design model exactly.

    feats     : dict of Foundry input_features tensors, batched [1, ...].
    S_tokens  : [1, L] sequence in Foundry token order (e.g. S_sampled, the design).
    """
    fmap = torch.tensor(FOUNDRY_TO_MPNN, device=device)
    X = feats["X_backbone"][0].to(device).float()              # [L,4,3] N,CA,C,O
    mask = feats["residue_mask"][0].to(device).to(torch.int32)  # [L]
    R_idx = feats["R_idx"][0].to(device).to(torch.int32)
    chain_labels = feats["chain_labels"][0].to(device).to(torch.int32)
    S = fmap[S_tokens[0].to(device).long()].to(torch.int32)     # [L] MPNN alphabet

    Y = feats["Y"][0].to(device).float()                        # [N,3]
    Y_t = feats["Y_t"][0].to(device).to(torch.int32)            # [N] atomic number
    Y_m = feats["Y_m"][0].to(device).to(torch.int32)            # [N]
    keep = (Y_t != 1) & (Y_t != 0) & (Y_m == 1)                 # drop H/unknown
    if keep.any():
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


def atom_array_to_protein_dict(pdb_path, device):
    """Parse `pdb_path` with AtomWorks and assemble the LigandMPNN protein_dict.

    Returns a dict with X[L,4,3], mask[L], Y[N,3], Y_t[N], Y_m[N], R_idx[L],
    chain_labels[L], S[L], chain_mask[L] (all torch tensors on `device`),
    matching data_utils.parse_PDB field-for-field for the packing path.

    Notes
    -----
    * `Y_t` uses atomic number, which equals LigandMPNN's element_dict index
      (element_list is in periodic order, dict is 1-indexed): H=1, C=6, ... .
      H (1) and unknown (0) are dropped, like parse_PDB.
    * Non-polymer split: AtomWorks separates polymer/non-polymer into distinct
      chains and gives protein residues their original chain id, so the protein
      chain partition matches prody. `chain_labels` integer values may differ
      from prody's getChindices(), but the packer only uses same-chain equality,
      which is invariant to relabeling (verified: identical partition).
    """
    from atomworks.io.parser import parse
    import biotite.structure as struc

    res = parse(
        pdb_path, file_type="pdb", ccd_mirror_path=None,
        build_assembly=None, add_missing_atoms=False,
        convert_mse_to_met=False, hydrogen_policy="keep",
    )
    aa = res["asym_unit"][0]
    aa = aa[aa.occupancy > 0]  # mirror parse_PDB: select("occupancy > 0")

    resn = aa.res_name
    is_prot = np.array([r in RESTYPE_3TO1 for r in resn])
    is_water = np.isin(resn, list(WATER_RESNAMES))
    prot = aa[is_prot]
    other = aa[(~is_prot) & (~is_water)]  # ligands, ions, nucleotides

    starts = struc.get_residue_starts(prot)
    ends = np.append(starts[1:], len(prot))
    L = len(starts)
    xyz37 = np.zeros([L, 37, 3], np.float32)
    xyz37_m = np.zeros([L, 37], np.int32)
    S, R_idx, chain_of_res = [], [], []
    for ri, (s, e) in enumerate(zip(starts, ends)):
        names = prot.atom_name[s:e]
        for nm, slot in ATOM_ORDER.items():
            if nm == "OXT":
                continue  # parse_PDB's atom_types list omits OXT; match it exactly
            hit = np.where(names == nm)[0]
            if len(hit):
                xyz37[ri, slot] = prot.coord[s + hit[0]]
                xyz37_m[ri, slot] = 1
        rn = prot.res_name[s]
        S.append(RESTYPE_STR_TO_INT[RESTYPE_3TO1.get(rn, "X")])
        R_idx.append(int(prot.res_id[s]))
        chain_of_res.append(prot.chain_id[s])
    # X = [N, CA, C, O] (atom14-style backbone); mask = all four present.
    X = xyz37[:, _BB37, :]
    Xm = xyz37_m[:, _BB37]
    mask = (Xm[:, 0] * Xm[:, 1] * Xm[:, 2] * Xm[:, 3]).astype(np.int32)

    seen, cidx = {}, []
    for c in chain_of_res:
        seen.setdefault(c, len(seen))
        cidx.append(seen[c])
    chain_labels = np.array(cidx, np.int32)

    if len(other):
        Y = other.coord.astype(np.float32)
        Y_t = other.atomic_number.astype(np.int32)
        keep = (Y_t != 1) & (Y_t != 0)
        Y, Y_t = Y[keep], Y_t[keep]
        Y_m = np.ones_like(Y_t)
    else:
        Y = np.zeros([1, 3], np.float32)
        Y_t = np.zeros([1], np.int32)
        Y_m = np.zeros([1], np.int32)

    def t(a, dt):
        return torch.tensor(a, device=device, dtype=dt)

    return {
        "X": t(X, torch.float32),
        "mask": t(mask, torch.int32),
        "Y": t(Y, torch.float32),
        "Y_t": t(Y_t, torch.int32),
        "Y_m": t(Y_m, torch.int32),
        "R_idx": t(np.array(R_idx, np.int32), torch.int32),
        "chain_labels": t(chain_labels, torch.int32),
        "S": t(np.array(S, np.int32), torch.int32),
        "chain_mask": t(np.ones(L, np.int32), torch.int32),
        "xyz_37": t(xyz37, torch.float32),
        "xyz_37_m": t(xyz37_m, torch.int32),
    }
