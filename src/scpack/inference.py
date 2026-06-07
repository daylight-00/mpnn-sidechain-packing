"""Packing as a post-step of MPNN inference.

`design_and_pack` runs the MPNNInferenceEngine to design sequence(s) for a
structure, then packs each design with a registered SidechainPacker and writes a
packed (optionally ligand-complete) CIF — without modifying the engine. It
captures the tokenized `network_input` + `S_sampled` by wrapping `model.forward`.

This is a heavier import (pulls the engine); import it explicitly:
    from mpnn.packing.inference import design_and_pack
"""
import os

# Foundry MPNN engine: ABSOLUTE imports resolved from PYTHONPATH (cloned foundry),
# so this package is location-independent — it works standalone as `scpack` or
# symlinked into foundry as `mpnn.packing` with no code change.
from mpnn.inference_engines.mpnn import MPNNInferenceEngine
from mpnn.utils.inference import MPNN_PER_INPUT_INFERENCE_DEFAULTS
from .registry import get_packer
from .io import write_cif, ligand_atom_array_from_foundry


def design_and_pack(structure_path, *, design_checkpoint, sc_checkpoint, device,
                    out_dir, name="design", model_type="ligand_mpnn",
                    is_legacy_weights=True, seed=111, packer_name="ligandmpnn_sc",
                    include_ligand=True, input_overrides=None):
    """Design with the MPNN engine, then pack each design. Returns a list of
    (cif_path, atom_array, packer_output)."""
    os.makedirs(out_dir, exist_ok=True)
    engine = MPNNInferenceEngine(
        model_type=model_type, checkpoint_path=design_checkpoint,
        is_legacy_weights=is_legacy_weights, out_directory=out_dir,
        write_fasta=False, write_structures=False,
    )

    captures = []
    _orig_forward = engine.model.forward

    def _capturing_forward(network_input):
        out = _orig_forward(network_input)
        captures.append((network_input, out))
        return out

    engine.model.forward = _capturing_forward

    input_dict = {**MPNN_PER_INPUT_INFERENCE_DEFAULTS,
                  "structure_path": structure_path, "name": name, "seed": seed,
                  **(input_overrides or {})}
    engine.run(input_dicts=[input_dict], atom_arrays=None)

    packer = get_packer(packer_name, checkpoint_path=sc_checkpoint, device=device)
    results = []
    idx = 0
    for network_input, out in captures:
        feats = network_input["input_features"]
        S_sampled = out["decoder_features"]["S_sampled"].detach().cpu()
        lig = (ligand_atom_array_from_foundry(network_input["atom_array"])
               if include_ligand else None)
        for b in range(S_sampled.shape[0]):
            aa, o = packer.pack(feats, S_sampled[b:b + 1], device=device,
                                seed=seed, ligand_atom_array=lig)
            path = os.path.join(out_dir, f"{name}_packed_{idx}.cif")
            write_cif(aa, path)
            results.append((path, aa, o))
            idx += 1
    return results
