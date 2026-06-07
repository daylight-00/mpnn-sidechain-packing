"""Pluggable side-chain packer interface.

The contract is defined at the Foundry boundary: a packer consumes the MPNN
inference tokenized output (`network_input["input_features"]`) plus a designed
sequence (in Foundry token order), and returns a packed biotite/AtomWorks
`AtomArray` (+ a raw output dict). Each implementation owns its internal
representation (atom14 / alphabet / geometry); callers only see this interface,
so a future AtomWorks-native packer is a drop-in replacement.
"""
from abc import ABC, abstractmethod


class SidechainPacker(ABC):
    @abstractmethod
    def pack(self, input_features, sequence_tokens, *, device=None, seed=111,
             ligand_atom_array=None, **opts):
        """Pack side chains.

        input_features : Foundry MPNN `network_input["input_features"]` (dict).
        sequence_tokens: [1, L] designed sequence in Foundry token order.
        Returns (atom_array, output_dict).
        """
        raise NotImplementedError
