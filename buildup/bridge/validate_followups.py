"""
Follow-up validation:
  #2  design_and_pack (engine post-step): 1BC8 @seed111 must reproduce the Stage-2
      reference packed X (bit-exact), proving engine->pack is correct & reproducible.
  #3  same path on 2GFB / 4GYT: runs, finite, structurally sane, complex CIF round-trips.

PYTHONPATH=foundry/src:foundry/models/mpnn/src:atomworks/src python validate_followups.py
"""
import numpy as np
import torch
import biotite.structure.io.pdbx as pdbx

from scpack.inference import design_and_pack

DESIGN_CKPT = "/home/hwjang/design/checkpoints/mpnn/ligandmpnn_v_32_010_25.pt"
SC_CKPT = "/home/hwjang/design/checkpoints/mpnn/ligandmpnn_sc_v_32_002_16.pt"
REF = "/home/hwjang/design/sc_bridge/stage2_packedX_1BC8.pt"
OUT = "/home/hwjang/design/sc_bridge/foundry_run/followups"
INPUTS = "/home/hwjang/design/LigandMPNN/inputs"


def sanity(aa, out):
    X = out["X"][0].cpu()
    Xm = out["X_m"][0].cpu()
    # CA-CB bond over non-GLY (atom14: 1=CA,4=CB)
    m = (Xm[:, 1] > 0) & (Xm[:, 4] > 0)
    cacb = (X[m, 1] - X[m, 4]).norm(dim=-1)
    finite = torch.isfinite(X).all().item()
    return finite, cacb.mean().item(), cacb.std().item()


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- #2: 1BC8 reproduces the Stage-2 reference ----
    print("########## #2  design_and_pack(1BC8) vs Stage-2 reference ##########")
    res = design_and_pack(f"{INPUTS}/1BC8.pdb", design_checkpoint=DESIGN_CKPT,
                          sc_checkpoint=SC_CKPT, device=dev, out_dir=OUT,
                          name="1BC8", seed=111, include_ligand=True)
    path, aa, out = res[0]
    ref = torch.load(REF, map_location="cpu", weights_only=False)
    d = (out["X"][0].cpu() - ref["X"]).abs().max().item()
    print(f"  designs={len(res)}  complex atoms={aa.array_length()}  packed max|dX| vs ref={d:.3e}")
    assert d == 0.0, "engine->pack did not reproduce the reference!"
    print("  engine post-step reproduces reference bit-exactly ✓  ->", path)

    # ---- #3: other structures: runs, sane, CIF round-trips ----
    for name in ["4GYT", "2GFB"]:
        print(f"\n########## #3  design_and_pack({name}) ##########")
        res = design_and_pack(f"{INPUTS}/{name}.pdb", design_checkpoint=DESIGN_CKPT,
                              sc_checkpoint=SC_CKPT, device=dev, out_dir=OUT,
                              name=name, seed=111, include_ligand=True)
        path, aa, out = res[0]
        finite, mu, sd = sanity(aa, out)
        L = out["X"].shape[1]
        rp = pdbx.get_structure(pdbx.CIFFile.read(path), model=1)
        print(f"  L={L}  complex atoms={aa.array_length()}  finite={finite}  "
              f"CA-CB mean={mu:.3f}±{sd:.3f}  CIF re-parse={rp.array_length()} atoms")
        assert finite and abs(mu - 1.53) < 0.05 and rp.array_length() == aa.array_length()
        print(f"  ok -> {path}")

    print("\nALL FOLLOW-UPS PASSED")


if __name__ == "__main__":
    main()
