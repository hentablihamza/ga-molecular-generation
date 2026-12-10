"""Small random edits that keep the search from stalling.

Crossover only shuffles pieces that already exist in the parents. Mutation adds
fresh variation: grow a chain, trim an atom, shift a bond order, or hang a small
ring or group off the skeleton. Every edit is checked with RDKit before it is
accepted, so a mutation that breaks valence is simply discarded and the original
molecule is returned unchanged.
"""

import random

from rdkit import Chem

# Menu of atoms and fragments that mutation can graft on. It is a generic set of
# building blocks used all over medicinal chemistry (halogens, amides,
# sulfonamides, a few rings). Nothing in it is specific to one target drug.
# Each fragment attaches through its first atom.
_ADD_ATOMS = (6, 6, 7, 8, 9, 16, 17)  # C (twice, it is the commonest), N, O, F, S, Cl
_FRAGMENTS = (
    "C", "O", "N", "Cl", "F", "C(F)(F)F", "C#N",
    "C(=O)O", "C(=O)N", "S(=O)(=O)N", "S(=O)(=O)C",
    "c1ccccc1", "C1CCCCC1", "c1ccncc1", "c1ccsc1", "c1cn[nH]c1", "c1c[nH]cn1",
    # azoles and saturated rings joined through a ring nitrogen
    "n1cccn1", "n1ccnc1", "n1cccc1", "N1CCCCC1", "N1CCOCC1",
)


def _finalize(rwmol):
    """Sanitize an edited molecule and return canonical SMILES, or None."""
    mol = rwmol.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
        return None
    return Chem.MolToSmiles(mol)


def add_atom(mol):
    """Attach one new atom to a random atom that still has room for a bond."""
    candidates = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() > 0]
    if not candidates:
        return None
    rw = Chem.RWMol(mol)
    anchor = random.choice(candidates)
    new_idx = rw.AddAtom(Chem.Atom(random.choice(_ADD_ATOMS)))
    rw.AddBond(anchor, new_idx, Chem.BondType.SINGLE)
    return _finalize(rw)


def delete_atom(mol):
    """Remove a random terminal (degree-one) atom.

    Trimming only leaf atoms keeps the rest of the graph connected, which avoids
    accidentally splitting the molecule in two.
    """
    terminals = [a.GetIdx() for a in mol.GetAtoms() if a.GetDegree() == 1]
    if not terminals or mol.GetNumAtoms() <= 2:
        return None
    rw = Chem.RWMol(mol)
    rw.RemoveAtom(random.choice(terminals))
    return _finalize(rw)


def change_bond_order(mol):
    """Flip a random acyclic single/double bond to the other order."""
    editable = [
        b.GetIdx()
        for b in mol.GetBonds()
        if not b.IsInRing()
        and b.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)
    ]
    if not editable:
        return None
    rw = Chem.RWMol(mol)
    bond = rw.GetBondWithIdx(random.choice(editable))
    if bond.GetBondType() == Chem.BondType.SINGLE:
        bond.SetBondType(Chem.BondType.DOUBLE)
    else:
        bond.SetBondType(Chem.BondType.SINGLE)
    return _finalize(rw)


def attach_fragment(mol):
    """Graft a small fragment (a group or a ring) onto a free valence."""
    candidates = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() > 0]
    if not candidates:
        return None
    frag = Chem.MolFromSmiles(random.choice(_FRAGMENTS))
    if frag is None:
        return None

    anchor = random.choice(candidates)
    combined = Chem.CombineMols(mol, frag)
    rw = Chem.RWMol(combined)
    # The fragment's first atom sits right after the original atoms.
    frag_anchor = mol.GetNumAtoms()
    rw.AddBond(anchor, frag_anchor, Chem.BondType.SINGLE)
    return _finalize(rw)


_OPERATORS = (add_atom, delete_atom, change_bond_order, attach_fragment)


def mutate(smiles, rate=0.3, force=False):
    """Apply one random edit with probability `rate`.

    With force=True the rate roll is skipped and an edit is always attempted.
    Returns the mutated SMILES on success, or the input SMILES if the edit was
    skipped or produced an invalid structure. That contract lets the GA call
    mutate on every child without special-casing failures.
    """
    if not force and random.random() > rate:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    operator = random.choice(_OPERATORS)
    result = operator(mol)
    return result if result is not None else smiles
