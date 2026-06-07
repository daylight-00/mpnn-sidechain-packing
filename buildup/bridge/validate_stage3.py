"""
Stage 3 validation: the INTERNALIZED foundry `mpnn.packing` reproduces the
LigandMPNN-path packed coordinates bit-exactly (vendoring fidelity), and the
write-back produces a valid AtomArray.

Run with ONLY foundry + atomworks on the path (NOT LigandMPNN), so `sc_utils`
etc. resolve to the vendored copy:
  PYTHONPATH=foundry/src:foundry/models/mpnn/src:atomworks/src python validate_stage3.py
"""
import torch

from scpack import (
    build_packer, foundry_features_to_protein_dict, pack_protein_dict,
    packed_to_atom_array, write_cif, get_packer, available_packers,
)

CAP = "/home/hwjang/design/sc_bridge/foundry_capture_1BC8.pt"
REF = "/home/hwjang/design/sc_bridge/stage2_packedX_1BC8.pt"
SC_CKPT = "/home/hwjang/design/checkpoints/mpnn/ligandmpnn_sc_v_32_002_16.pt"
OUT_CIF = "/home/hwjang/design/sc_bridge/foundry_run/1BC8_packed_stage3.cif"


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.load(CAP, map_location=dev, weights_only=False)
    feats, S_des = cap["input_features"], cap["S_sampled"]

    # --- internalized packing ---
    pd = foundry_features_to_protein_dict(feats, S_des, dev)
    packer = build_packer(SC_CKPT, dev)
    out = pack_protein_dict(pd, packer, seed=111)
    X = out["X"][0].cpu()
    Xm = out["X_m"][0].cpu()

    # --- vendoring fidelity: bit-exact vs LigandMPNN-path reference ---
    ref = torch.load(REF, map_location="cpu", weights_only=False)
    d = (X - ref["X"]).abs().max().item()
    print(f"[vendoring fidelity] mpnn.packing vs LigandMPNN-path packed X: max|dX|={d:.3e}")
    assert d == 0.0, "vendored stack diverged from LigandMPNN!"

    # --- write-back to AtomArray + CIF ---
    aa = packed_to_atom_array(
        X.numpy(), Xm.numpy(), pd["S"].cpu().numpy(),
        pd["R_idx"].cpu().numpy(), pd["chain_labels"].cpu().numpy(),
        out["b_factors"][0].cpu().numpy(),
    )
    n_res = len(set(zip(aa.chain_id, aa.res_id)))
    sc = (~((aa.atom_name == "N") | (aa.atom_name == "CA") |
            (aa.atom_name == "C") | (aa.atom_name == "O"))).sum()
    print(f"[write-back] AtomArray atoms={aa.array_length()}  residues={n_res}  side-chain atoms={int(sc)}")
    # coords in the AtomArray must equal the packed coords they came from
    import numpy as np
    # spot check: first CA matches packed X[0,1]
    ca0 = aa.coord[(aa.res_id == int(pd["R_idx"][0])) & (aa.atom_name == "CA")][0]
    print(f"  coord round-trip (res0 CA): writeback={ca0.round(3)} packed={X[0,1].numpy().round(3)} "
          f"match={np.allclose(ca0, X[0,1].numpy())}")
    write_cif(aa, OUT_CIF)
    print(f"[cif] wrote {OUT_CIF}")

    # --- modular interface: registry-selected packer must match the low-level path ---
    print(f"\n[modular API] available packers: {available_packers()}")
    packer = get_packer("ligandmpnn_sc", checkpoint_path=SC_CKPT, device=dev)
    aa2, out2 = packer.pack(feats, S_des, seed=111)
    d2 = (out2["X"][0].cpu() - ref["X"]).abs().max().item()
    print(f"  get_packer('ligandmpnn_sc').pack(): AtomArray atoms={aa2.array_length()}  "
          f"packed max|dX| vs ref={d2:.3e}")
    assert d2 == 0.0 and aa2.array_length() == aa.array_length(), "registry path diverged!"
    print("  modular (class+registry) path == low-level path == reference  ✓")

    # --- ligand in output: complete complex CIF (protein side chains + ligand) ---
    from scpack import ligand_atom_array_from_foundry
    lig = ligand_atom_array_from_foundry(cap["atom_array"])
    aa3, _ = packer.pack(feats, S_des, seed=111, ligand_atom_array=lig)
    out_complex = OUT_CIF.replace(".cif", "_complex.cif")
    write_cif(aa3, out_complex)
    n_lig = lig.array_length() if lig is not None else 0
    print(f"\n[ligand] ligand atoms={n_lig} (resnames={sorted(set(lig.res_name.tolist())) if lig is not None else []})")
    print(f"  complex AtomArray atoms={aa3.array_length()} (= {aa.array_length()} protein + {n_lig} ligand)")
    # re-parse complex CIF
    import biotite.structure.io.pdbx as _pdbx
    rp = _pdbx.get_structure(_pdbx.CIFFile.read(out_complex), model=1)
    print(f"  complex CIF re-parse: {rp.array_length()} atoms  ->  wrote {out_complex}")


if __name__ == "__main__":
    main()
