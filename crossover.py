"""Fragment-recombination crossover.

This is my own crossover operator, cleaned up from an earlier prototype. The
idea: take two parent molecules, cut each one at a single acyclic bond so it
splits into two halves, then glue a half of the first parent onto a half of the
second. Rings are never cut, so the aromatic and aliphatic ring systems that
carry most of the pharmacophore stay intact and only the linkers between them
are rearranged. That is the same move a medicinal chemist makes when swapping
one side chain for another.

Three steps mirror the original prototype:
  * get_acyclic_bonds   -> which bonds are safe to cut (originally bonds-out-of-ring)
  * split_at_bond       -> break one bond and read off the two connected halves
  * weld_fragments      -> join a half of A to a half of B with a fresh bond

The additions over the prototype are the parts that make it usable in a loop:
RDKit sanitization on every candidate, rejection of anything that fails valence
or kekulization, support for rebuilding with either a single or a double bond,
and deduplication by canonical SMILES.
"""

import random

from rdkit import Chem

from utils import canonical_smiles

# Bond orders we are willing to use when re-joining two halves. Keeping this
# short avoids exotic valences that rarely sanitize.
_WELD_ORDERS = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)


def get_acyclic_bonds(mol):
    """Return the indices of bonds that lie outside any ring.

    These are the only bonds we cut. Breaking a ring bond would leave a dangling
    open ring that rarely makes chemical sense, so those are left alone.
    """
    return [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing()]


def split_at_bond(mol, bond_idx):
    """Cut one bond and return the two resulting fragments.

    RDKit fragments the molecule on that single bond and marks each cut end with
    a dummy atom (atomic number 0). Those dummies are the attachment points that
    weld_fragments later uses to know where a new bond may form. If the cut does
    not cleanly yield two pieces (for example a bond that turned out to be in a
    ring system), the function returns None so the caller can move on.
    """
    broken = Chem.FragmentOnBonds(mol, [bond_idx], addDummies=True)
    pieces = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False)
    if len(pieces) != 2:
        return None
    return pieces


def _attachment_atom(fragment):
    """Find the dummy atom in a fragment and the real atom it marks.

    Returns the index of the dummy and the index of its single neighbour, which
    is the atom that will receive the new bond once the dummy is removed.
    """
    for atom in fragment.GetAtoms():
        if atom.GetAtomicNum() == 0:
            neighbours = atom.GetNeighbors()
            if len(neighbours) != 1:
                return None
            return atom.GetIdx(), neighbours[0].GetIdx()
    return None


def weld_fragments(frag_a, frag_b, bond_type):
    """Join two fragments into one molecule at their dummy attachment points.

    Both fragments are combined into a single editable molecule. The two dummy
    atoms are removed and a bond of the requested order is drawn between the real
    atoms they were marking. The result is sanitized; anything that fails valence
    or aromaticity checks returns None.
    """
    info_a = _attachment_atom(frag_a)
    info_b = _attachment_atom(frag_b)
    if info_a is None or info_b is None:
        return None

    dummy_a, anchor_a = info_a
    dummy_b, anchor_b = info_b

    combined = Chem.CombineMols(frag_a, frag_b)
    editable = Chem.RWMol(combined)

    # In the combined molecule, fragment B's atom indices are shifted by the
    # number of atoms in fragment A.
    offset = frag_a.GetNumAtoms()
    anchor_b_combined = anchor_b + offset
    dummy_b_combined = dummy_b + offset

    editable.AddBond(anchor_a, anchor_b_combined, bond_type)

    # Remove the dummies from the higher index first so the lower index stays
    # valid during deletion.
    for idx in sorted([dummy_a, dummy_b_combined], reverse=True):
        editable.RemoveAtom(idx)

    candidate = editable.GetMol()
    try:
        Chem.SanitizeMol(candidate)
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
        return None
    return Chem.MolToSmiles(candidate)


def crossover(parent_a, parent_b, max_children=None, shuffle=True):
    """Recombine two parent SMILES into a set of valid child SMILES.

    For each pair of cut points (one acyclic bond in each parent) the two parents
    split into halves A1/A2 and B1/B2. We try the four cross pairings
    (A1+B1, A1+B2, A2+B1, A2+B2) with both a single and a double weld bond, keep
    whatever sanitizes, and drop duplicates by canonical SMILES. Parents
    themselves are filtered out so a child is always something new.

    Pass max_children to stop early once enough distinct children are collected,
    which is what the GA uses to avoid an exhaustive sweep every generation.
    """
    mol_a = Chem.MolFromSmiles(parent_a)
    mol_b = Chem.MolFromSmiles(parent_b)
    if mol_a is None or mol_b is None:
        return []

    bonds_a = get_acyclic_bonds(mol_a)
    bonds_b = get_acyclic_bonds(mol_b)
    if not bonds_a or not bonds_b:
        return []

    if shuffle:
        random.shuffle(bonds_a)
        random.shuffle(bonds_b)

    parent_keys = {canonical_smiles(parent_a), canonical_smiles(parent_b)}
    seen, children = set(), []

    for ba in bonds_a:
        halves_a = split_at_bond(mol_a, ba)
        if halves_a is None:
            continue
        for bb in bonds_b:
            halves_b = split_at_bond(mol_b, bb)
            if halves_b is None:
                continue
            for ha in halves_a:
                for hb in halves_b:
                    for order in _WELD_ORDERS:
                        smi = weld_fragments(ha, hb, order)
                        if smi is None or smi in seen or smi in parent_keys:
                            continue
                        seen.add(smi)
                        children.append(smi)
                        if max_children and len(children) >= max_children:
                            return children
    return children


def crossover_one(parent_a, parent_b):
    """Return a single random child, or None if recombination produced nothing.

    Convenience wrapper for the GA inner loop, where one offspring per parent
    pair is enough.
    """
    kids = crossover(parent_a, parent_b, max_children=8)
    if not kids:
        return None
    return random.choice(kids)
