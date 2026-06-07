"""
Strategy-A, Stage-1 (external/standalone) validation.

Goal: prove an AtomWorks `AtomArray` -> packer `protein_dict` adapter reproduces
the original LigandMPNN `parse_PDB` output bit-exactly, so the (reused, verbatim)
`featurize()` + packer then match the Strategy-C oracle.

Ladder:
  rung0 : replay vendored packer from oracle["input"]            -> must == oracle["output"]
  rung1 : AtomWorks adapter protein_dict  vs  prody parse_PDB    -> field-by-field
  rung2 : featurize(adapter) vs oracle["input"]                  -> tensor-by-tensor
  final : pack_side_chains(featurize(adapter)) vs oracle["output"]

Run:
  PYTHONPATH=/home/hwjang/design/LigandMPNN:/home/hwjang/design/atomworks/src \
    python /home/hwjang/design/sc_bridge/validate_stage1.py
"""
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from adapter import atom_array_to_protein_dict

SC_CKPT = "/home/hwjang/design/checkpoints/mpnn/ligandmpnn_sc_v_32_002_16.pt"
SEED, STEPS, SAMPLES, REPACK = 111, 3, 16, 1

# ---- comparison helpers -----------------------------------------------------
def cmp(name, a, b):
    a = a.detach().cpu()
    b = b.detach().cpu()
    if a.shape != b.shape:
        print(f"  {name:14s} SHAPE MISMATCH {tuple(a.shape)} vs {tuple(b.shape)}")
        return False
    if a.is_floating_point():
        d = (a - b).abs().max().item()
        ok = d < 1e-5
        print(f"  {name:14s} {'OK ' if ok else 'XX '} max|d|={d:.3e}")
    else:
        eq = int((a == b).sum())
        tot = a.numel()
        ok = eq == tot
        print(f"  {name:14s} {'OK ' if ok else 'XX '} match {eq}/{tot}")
    return ok


def main(PDB, ORACLE):
    from data_utils import parse_PDB, featurize
    from sc_utils import Packer, pack_side_chains

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oracle = torch.load(ORACLE, map_location=dev, weights_only=False)
    # Drive the run from the oracle's own settings (no flag duplication).
    repack = int(oracle["meta"].get("repack_everything", 1))
    use_ctx = int(oracle["meta"].get("use_ligand_context", 1))
    print(f"\n########## {os.path.basename(PDB)} "
          f"(repack={repack}, ligand_ctx={use_ctx}, "
          f"chain_mask={'alt' if (oracle['input']['chain_mask']==0).any() else 'ones'}) ##########")

    def build_packer():
        m = Packer(node_features=128, edge_features=128, num_positional_embeddings=16,
                   num_chain_embeddings=16, num_rbf=16, hidden_dim=128,
                   num_encoder_layers=3, num_decoder_layers=3, atom_context_num=16,
                   lower_bound=0.0, upper_bound=20.0, top_k=32, dropout=0.0,
                   augment_eps=0.0, atom37_order=False, device=dev, num_mix=3)
        ck = torch.load(SC_CKPT, map_location=dev, weights_only=True)
        m.load_state_dict(ck["model_state_dict"]); m.to(dev).eval()
        return m

    def run_packer(feature_dict, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            return pack_side_chains(copy.deepcopy(feature_dict), model_sc,
                                    STEPS, SAMPLES, repack)

    model_sc = build_packer()

    # rung0: replay from oracle input -> oracle output --------------------
    print("[rung0] replay vendored packer from oracle['input']:")
    fd = {k: v.clone().to(dev) for k, v in oracle["input"].items()}
    fd["S"] = fd["S"].long()
    out0 = run_packer(fd, SEED)
    cmp("X(packed)", out0["X"][0], oracle["output"]["X"].to(dev))

    # rung1: adapter protein_dict vs prody parse_PDB ----------------------
    print("[rung1] AtomWorks adapter protein_dict  vs  prody parse_PDB:")
    ref_pd, _, _, _, _ = parse_PDB(PDB, device=dev, chains=[],
                                   parse_all_atoms=True,
                                   parse_atoms_with_zero_occupancy=False)
    ref_pd["chain_mask"] = torch.ones(ref_pd["X"].shape[0], dtype=torch.int32, device=dev)
    my_pd = atom_array_to_protein_dict(PDB, dev)
    print(f"   L: adapter={my_pd['X'].shape[0]}  prody={ref_pd['X'].shape[0]}"
          f"   |  flat ligand atoms: adapter={my_pd['Y'].shape[0]} prody={ref_pd['Y'].shape[0]}")
    for k in ["X", "mask", "S", "R_idx", "chain_labels", "xyz_37", "xyz_37_m"]:
        if my_pd[k].shape[0] == ref_pd[k].shape[0]:
            cmp(k, my_pd[k].float(), ref_pd[k].float())
    for k in ["Y", "Y_t", "Y_m"]:
        if my_pd[k].shape == ref_pd[k].shape:
            cmp(k, my_pd[k].float(), ref_pd[k].float())
        else:
            print(f"  {k:14s} flat-shape differs {tuple(my_pd[k].shape)} vs {tuple(ref_pd[k].shape)}")

    # rung2: featurize(adapter) vs oracle['input'] ------------------------
    print("[rung2] featurize(adapter) vs oracle['input']:")
    # use the exact chain_mask the oracle was built with (debatched -> [L]).
    my_pd["chain_mask"] = oracle["input"]["chain_mask"][0].to(my_pd["chain_mask"].dtype)
    feat = featurize(my_pd, cutoff_for_score=8.0, use_atom_context=use_ctx,
                     number_of_ligand_atoms=16, model_type="ligand_mpnn")
    feat["S"] = feat["S"].long()
    allok = True
    for k in ["X", "S", "Y", "Y_t", "Y_m", "mask", "chain_mask", "R_idx", "xyz_37"]:
        if k in feat and k in oracle["input"]:
            allok &= cmp(k, feat[k], oracle["input"][k].to(dev))

    # final: packer on adapter featurize vs oracle output -----------------
    print("[final] pack_side_chains(featurize(adapter)) vs oracle['output']:")
    outf = run_packer(feat, SEED)
    cmp("X(packed)", outf["X"][0], oracle["output"]["X"].to(dev))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", default="/home/hwjang/design/LigandMPNN/inputs/1BC8.pdb")
    ap.add_argument("--oracle", default="/home/hwjang/design/LigandMPNN/sc_oracle/oracle_1BC8.pt")
    a = ap.parse_args()
    main(a.pdb, a.oracle)
