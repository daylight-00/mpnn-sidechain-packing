"""
Stage 2, step 1: run the Foundry MPNN on a structure and CAPTURE its tokenized
network_input + designed sequence (S_sampled), so we can bridge them to the packer.

PYTHONPATH=foundry/src:foundry/models/mpnn/src:atomworks/src python run_foundry_capture.py
"""
import argparse
import os

import torch

from mpnn.inference_engines.mpnn import MPNNInferenceEngine
from mpnn.utils.inference import MPNN_PER_INPUT_INFERENCE_DEFAULTS

LIG_CKPT = "/home/hwjang/design/checkpoints/mpnn/ligandmpnn_v_32_010_25.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", default="/home/hwjang/design/LigandMPNN/inputs/1BC8.pdb")
    ap.add_argument("--name", default="1BC8")
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--out", default="/home/hwjang/design/sc_bridge/foundry_capture_1BC8.pt")
    a = ap.parse_args()

    out_dir = "/home/hwjang/design/sc_bridge/foundry_run"
    os.makedirs(out_dir, exist_ok=True)

    engine = MPNNInferenceEngine(
        model_type="ligand_mpnn", checkpoint_path=LIG_CKPT,
        is_legacy_weights=True, out_directory=out_dir,
        write_fasta=False, write_structures=False,
    )

    cap = {}
    orig_forward = engine.model.forward

    def capture_forward(network_input):
        out = orig_forward(network_input)
        cap["network_input"] = network_input
        cap["network_output"] = out
        return out

    engine.model.forward = capture_forward

    input_dict = {**MPNN_PER_INPUT_INFERENCE_DEFAULTS,
                  "structure_path": a.pdb, "name": a.name, "seed": a.seed}
    engine.run(input_dicts=[input_dict], atom_arrays=None)

    ni = cap["network_input"]
    no = cap["network_output"]
    feats = ni["input_features"]
    print("\n=== network_input['input_features'] keys / shapes / dtypes ===")
    saved = {}
    for k, v in feats.items():
        if torch.is_tensor(v):
            print(f"  {k:28s} {tuple(v.shape)} {v.dtype}")
            saved[k] = v.detach().cpu()
        else:
            print(f"  {k:28s} {type(v).__name__} = {str(v)[:60]}")
    S_sampled = no["decoder_features"]["S_sampled"].detach().cpu()
    print("\nS_sampled:", tuple(S_sampled.shape), S_sampled.dtype)

    atom_array = ni.get("atom_array", None)
    torch.save({"input_features": saved, "S_sampled": S_sampled,
                "atom_array": atom_array, "pdb": a.pdb, "seed": a.seed}, a.out)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
