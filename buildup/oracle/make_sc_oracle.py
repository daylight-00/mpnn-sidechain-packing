"""
Strategy-C reference oracle for LigandMPNN side-chain packing.

Isolates the *packer* (no sequence redesign) so the result is deterministic and
replayable: parse a PDB -> featurize -> keep the NATIVE sequence -> seed -> pack.
Dumps the EXACT packer input tensors and output tensors to a .pt file, so a
future Foundry/AtomWorks port (Strategy A) can be validated by replaying the
same input under the same seed and comparing coordinates.

Run from the LigandMPNN repo root (so `sc_utils`, `data_utils`, vendored
`openfold` resolve):
    python sc_oracle/make_sc_oracle.py --pdb inputs/1BC8.pdb \
        --sc_ckpt /home/hwjang/design/checkpoints/mpnn/ligandmpnn_sc_v_32_002_16.pt \
        --out sc_oracle/oracle_1BC8.pt
"""
import argparse
import copy

import numpy as np
import torch

from data_utils import featurize, parse_PDB
from sc_utils import Packer, pack_side_chains


def build_packer(sc_ckpt, device):
    # Exactly the constructor used in run.py:95-118.
    model_sc = Packer(
        node_features=128,
        edge_features=128,
        num_positional_embeddings=16,
        num_chain_embeddings=16,
        num_rbf=16,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        atom_context_num=16,
        lower_bound=0.0,
        upper_bound=20.0,
        top_k=32,
        dropout=0.0,
        augment_eps=0.0,
        atom37_order=False,
        device=device,
        num_mix=3,
    )
    ckpt = torch.load(sc_ckpt, map_location=device, weights_only=True)
    model_sc.load_state_dict(ckpt["model_state_dict"])
    model_sc.to(device)
    model_sc.eval()
    return model_sc


def pack_once(model_sc, sc_feature_dict, seed, steps, samples, repack_everything):
    # Seed immediately before packing -> deterministic RNG for the sampling loop.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    fd = copy.deepcopy(sc_feature_dict)
    with torch.no_grad():
        out = pack_side_chains(fd, model_sc, steps, samples, repack_everything)
    return out


def sc_rmsd(a, b, mask):
    # a,b: [L,14,3] ; mask: [L,14] ; exclude backbone slots 0..3 (N,CA,C,O)
    m = mask.clone().bool()
    m[:, :4] = False
    da = (a - b)[m]
    return float(torch.sqrt((da ** 2).sum(-1).mean())) if da.numel() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--sc_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--repack_everything", type=int, default=1)
    ap.add_argument("--use_ligand_context", type=int, default=1)
    ap.add_argument("--chain_mask", choices=["ones", "alt"], default="ones")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Parse + featurize exactly as run.py does for the packing path.
    protein_dict, _, _, _, _ = parse_PDB(
        args.pdb, device=device, chains=[], parse_all_atoms=True,
        parse_atoms_with_zero_occupancy=False,
    )
    # chain_mask pattern (designable=1, fixed=0). "alt" fixes even positions so
    # repack_everything=0 actually exercises the keep-true-chi path on fixed residues.
    L = protein_dict["X"].shape[0]
    if args.chain_mask == "alt":
        cm = (torch.arange(L, device=device) % 2).to(torch.int32)
    else:
        cm = torch.ones(L, dtype=torch.int32, device=device)
    protein_dict["chain_mask"] = cm

    feature_dict = featurize(
        protein_dict, cutoff_for_score=8.0,
        use_atom_context=args.use_ligand_context,
        number_of_ligand_atoms=16, model_type="ligand_mpnn",
    )
    sc_feature_dict = copy.deepcopy(feature_dict)
    B = 1
    for k, v in sc_feature_dict.items():
        if k == "S":
            continue
        try:
            nd = len(v.shape)
            sc_feature_dict[k] = v.repeat(*([B] + [1] * (nd - 1)))
        except Exception:
            pass
    # Keep the NATIVE sequence (no redesign) -> packer is fully isolated.
    # featurize returns S as int32 [L]; the packer's one_hot needs Long [B, L]
    # (run.py normally overwrites S with the long sampled sequence).
    S = sc_feature_dict["S"].long()
    if S.dim() == 1:
        S = S.unsqueeze(0)
    sc_feature_dict["S"] = S

    # Snapshot the exact packer INPUT before packing mutates the dict.
    # Save EVERY tensor-valued entry (the packer reads R_idx,S,X,Y,Y_t,Y_m,
    # chain_labels,chain_mask,mask,xyz_37 — snapshot all to be complete).
    packer_input = {
        k: v.detach().cpu().clone()
        for k, v in sc_feature_dict.items()
        if torch.is_tensor(v)
    }

    model_sc = build_packer(args.sc_ckpt, device)

    # Two replays with the SAME seed -> must be bit-identical (determinism check).
    out1 = pack_once(model_sc, sc_feature_dict, args.seed, args.steps,
                     args.samples, args.repack_everything)
    out2 = pack_once(model_sc, sc_feature_dict, args.seed, args.steps,
                     args.samples, args.repack_everything)
    # One run with a DIFFERENT seed -> shows packing stochasticity.
    out3 = pack_once(model_sc, sc_feature_dict, args.seed + 1, args.steps,
                     args.samples, args.repack_everything)

    X1, X2, X3 = out1["X"][0].cpu(), out2["X"][0].cpu(), out3["X"][0].cpu()
    Xm = out1["X_m"][0].cpu()
    replay_rmsd = sc_rmsd(X1, X2, Xm)
    altseed_rmsd = sc_rmsd(X1, X3, Xm)
    max_abs_replay = float((X1 - X2).abs().max())

    print(f"residues (L)            : {L}")
    print(f"packer input keys       : {sorted(packer_input)}")
    print(f"X (packed) shape        : {tuple(X1.shape)}  X_m sum={int(Xm.sum())}")
    print(f"same-seed replay  SC-RMSD: {replay_rmsd:.6f} A   max|dX|={max_abs_replay:.3e}")
    print(f"diff-seed         SC-RMSD: {altseed_rmsd:.6f} A   (expect > 0)")

    oracle = {
        "meta": {
            "pdb": args.pdb, "seed": args.seed, "steps": args.steps,
            "samples": args.samples, "repack_everything": args.repack_everything,
            "use_ligand_context": args.use_ligand_context,
            "sc_ckpt": args.sc_ckpt,
            "replay_sc_rmsd": replay_rmsd, "altseed_sc_rmsd": altseed_rmsd,
            "max_abs_replay": max_abs_replay,
        },
        "input": packer_input,
        "output": {
            "X": X1, "X_m": Xm,
            "b_factors": out1["b_factors"][0].cpu(),
            "mean": out1["mean"][0].cpu(),
            "concentration": out1["concentration"][0].cpu(),
            "mix_logits": out1["mix_logits"][0].cpu(),
            "sample": out1["sample"][0].cpu(),
            "log_prob": out1["log_prob"][0].cpu(),
        },
    }
    torch.save(oracle, args.out)
    print(f"saved oracle -> {args.out}")


if __name__ == "__main__":
    main()
