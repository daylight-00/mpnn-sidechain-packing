"""Model-agnostic I/O for the packing package (biotite/AtomWorks-native)."""
import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from atomworks.enums import ChainType

# annotations the packed-protein AtomArray carries (must match for concatenation).
_KEEP_ANNOT = ("chain_id", "res_id", "res_name", "atom_name", "element", "hetero")


def write_cif(atom_array, path):
    """Write a biotite AtomArray to an mmCIF file."""
    f = pdbx.CIFFile()
    pdbx.set_structure(f, atom_array)
    f.write(path)


def ligand_atom_array_from_foundry(atom_array):
    """Extract the packer's ligand context (everything that is NOT a protein
    residue and NOT water) from a Foundry/AtomWorks-parsed AtomArray, as a clean
    AtomArray whose annotations match the packed-protein output so it can be
    concatenated. Includes nucleotides (DNA/RNA are AtomWorks polymers, so
    `~is_polymer` alone would miss them — matches LigandMPNN's 'not protein and
    not water'). Returns None if there are no ligand atoms.
    """
    if isinstance(atom_array, list):
        atom_array = atom_array[0]
    a = atom_array
    keep = (a.chain_type != int(ChainType.POLYPEPTIDE_L)) & (a.chain_type != int(ChainType.WATER))
    lig = a[keep]
    n = lig.array_length()
    if n == 0:
        return None
    atoms = []
    for i in range(n):
        at = struc.Atom(
            lig.coord[i].astype(np.float64),
            chain_id=str(lig.chain_id[i]), res_id=int(lig.res_id[i]),
            res_name=str(lig.res_name[i]), atom_name=str(lig.atom_name[i]),
            element=str(lig.element[i]), hetero=True,
        )
        atoms.append(at)
    arr = struc.array(atoms)
    arr.set_annotation("b_factor", np.zeros(n, dtype=np.float32))
    return arr
