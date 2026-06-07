"""
Stage 2: Foundry MPNN design  ->  packer  (the end-to-end intended pipeline).

Consumes the captured Foundry tokenized output (run_foundry_capture.py), bridges it
to the packer feature_dict (adapter.foundry_features_to_protein_dict), runs the
Stage-1-validated vendored packer on the FOUNDRY-DESIGNED sequence, and checks:
  - bridge field mapping (S remap round-trips; X = X_backbone; Y_t = atomic number),
  - determinism (replay -> bit-exact),
  - structural sanity of the packed side chains (bond lengths, clashes).

Note: bit-exact-vs-original is NOT the metric here — Foundry's AtomWorks parse differs
from prody's (e.g. 1BC8: 92 vs 93 residues), a divergence already characterized in
Stage 1. The packer math itself was proven bit-exact in Stage 1.

PYTHONPATH=LigandMPNN:foundry/src:foundry/models/mpnn/src:atomworks/src \
  python validate_stage2.py
"""
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from adapter import foundry_features_to_protein_dict, FOUNDRY_TO_MPNN

CAP = "/home/hwjang/design/sc_bridge/foundry_capture_1BC8.pt"
SC_CKPT = "/home/hwjang/design/checkpoints/mpnn/ligandmpnn_sc_v_32_002_16.pt"
SEED, STEPS, SAMPLES, REPACK = 111, 3, 16, 1
MPNN_LETTERS = "ACDEFGHIKLMNPQRSTVWYX"
FOUNDRY_LETTERS = "ARNDCQEGHILKMFPSTWYVX"


def build_packer(dev):
    from sc_utils import Packer
    m = Packer(node_features=128, edge_features=128, num_positional_embeddings=16,
               num_chain_embeddings=16, num_rbf=16, hidden_dim=128, num_encoder_layers=3,
               num_decoder_layers=3, atom_context_num=16, lower_bound=0.0, upper_bound=20.0,
               top_k=32, dropout=0.0, augment_eps=0.0, atom37_order=False, device=dev, num_mix=3)
    ck = torch.load(SC_CKPT, map_location=dev, weights_only=True)
    m.load_state_dict(ck["model_state_dict"]); m.to(dev).eval()
    return m


def run_packer(model_sc, fd, seed):
    from sc_utils import pack_side_chains
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        return pack_side_chains(copy.deepcopy(fd), model_sc, STEPS, SAMPLES, REPACK)


def main():
    from data_utils import featurize
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.load(CAP, map_location=dev, weights_only=False)
    feats, S_des = cap["input_features"], cap["S_sampled"]
    L = S_des.shape[1]
    print(f"Foundry parsed L={L} residues (prody parses 93 for 1BC8 -> parse divergence).")

    # ---- bridge field-mapping checks ----------------------------------------
    print("\n[bridge checks]")
    pd = foundry_features_to_protein_dict(feats, S_des, dev)
    # S remap: decode bridge S (MPNN) vs Foundry-decoded designed seq -> must agree
    s_mpnn = "".join(MPNN_LETTERS[i] for i in pd["S"].tolist())
    s_found = "".join(FOUNDRY_LETTERS[i] for i in S_des[0].tolist())
    print(f"  S remap round-trips (MPNN==Foundry decode): {s_mpnn == s_found}")
    print(f"  designed seq: {s_mpnn[:60]}...")
    print(f"  X == X_backbone: {torch.equal(pd['X'], feats['X_backbone'][0].to(dev).float())}")
    print(f"  flat ligand atoms kept: {pd['Y'].shape[0]} (Y_t set={sorted(set(pd['Y_t'].tolist()))} = atomic #s)")

    # ---- featurize + pack (Foundry-designed sequence) -----------------------
    pd["chain_mask"] = pd["chain_mask"]
    feat = featurize(pd, cutoff_for_score=8.0, use_atom_context=1,
                     number_of_ligand_atoms=16, model_type="ligand_mpnn")
    feat["S"] = feat["S"].long()
    model_sc = build_packer(dev)
    out1 = run_packer(model_sc, feat, SEED)
    out2 = run_packer(model_sc, feat, SEED)
    X1, X2 = out1["X"][0].cpu(), out2["X"][0].cpu()
    Xm = out1["X_m"][0].cpu()
    print("\n[packer run]")
    print(f"  packed X shape {tuple(X1.shape)}  X_m atoms={int(Xm.sum())}  finite={torch.isfinite(X1).all().item()}")
    print(f"  determinism replay max|dX|={float((X1-X2).abs().max()):.3e}  (expect 0)")

    # ---- structural sanity --------------------------------------------------
    # atom14 order: 0=N,1=CA,2=C,3=O,4=CB
    S_idx = pd["S"].cpu().numpy()
    GLY = MPNN_LETTERS.index("G")
    def bond(i, j):  # mean+std of bond length over residues where both atoms exist
        m = (Xm[:, i] > 0) & (Xm[:, j] > 0)
        d = (X1[m, i] - X1[m, j]).norm(dim=-1)
        return d.mean().item(), d.std().item(), int(m.sum())
    print("\n[structural sanity]  (ideal: N-CA~1.46, CA-C~1.52, CA-CB~1.53)")
    for nm, (i, j) in {"N-CA": (0, 1), "CA-C": (1, 2), "CA-CB": (1, 4)}.items():
        mu, sd, n = bond(i, j)
        print(f"  {nm:6s} mean={mu:.3f} std={sd:.3f} (n={n})")
    # clash check: min distance between atoms of non-adjacent residues
    flat = X1.reshape(-1, 3); fm = Xm.reshape(-1) > 0
    res_of_atom = np.repeat(np.arange(X1.shape[0]), 14)
    pts = flat[fm]; rid = res_of_atom[fm.numpy()]
    d = torch.cdist(pts, pts)
    big = d + torch.eye(len(pts)) * 99 + (torch.abs(torch.tensor(rid)[:, None] - torch.tensor(rid)[None, :]) <= 1) * 99
    print(f"  min non-bonded inter-residue (|Δres|>1) distance: {big.min().item():.2f} A  (clash if <2.0)")
    print(f"  b-factor (confidence) range: [{out1['b_factors'][0].min():.2f}, {out1['b_factors'][0].max():.2f}]")

    # Save packed X (LigandMPNN-path) as the Stage-3 vendoring reference.
    torch.save({"X": X1, "X_m": Xm, "S": pd["S"].cpu(), "R_idx": pd["R_idx"].cpu(),
                "chain_labels": pd["chain_labels"].cpu(),
                "b_factors": out1["b_factors"][0].cpu()},
               "/home/hwjang/design/sc_bridge/stage2_packedX_1BC8.pt")


if __name__ == "__main__":
    main()
