"""Shared helpers: SMILES parsing, fingerprints, similarity and a drawing grid.

The heavier logic lives in the crossover, mutation and objective modules. This
file only removes repetition.
"""

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem import rdFingerprintGenerator

# Recombining and mutating molecules produces plenty of structures that fail
# valence or kekulization checks. Those are rejected in code, so the RDKit
# logger is switched off to keep the console output readable.
RDLogger.DisableLog("rdApp.*")

# One shared Morgan (ECFP4-style) generator: radius 2, 2048 bits. Every
# similarity number in the project comes from this fingerprint.
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def mol_from_smiles(smiles):
    """Parse a SMILES string and return a molecule, or None if it is invalid.

    Returning None instead of raising lets the GA, crossover and mutation code
    treat a bad structure as something to skip.
    """
    if not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def canonical_smiles(smiles):
    """Canonical SMILES, used as the identity key when comparing molecules."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def morgan_fp(mol):
    """Morgan fingerprint (radius 2, 2048 bits) as an RDKit bit vector."""
    return _MORGAN.GetFingerprint(mol)


def tanimoto(fp_a, fp_b):
    """Tanimoto similarity between two fingerprints (0 to 1)."""
    return DataStructs.TanimotoSimilarity(fp_a, fp_b)


def draw_grid(smiles_list, legends, out_path, mols_per_row=4):
    """Save a labelled grid image of the given molecules."""
    mols, labels = [], []
    for smi, leg in zip(smiles_list, legends):
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        mols.append(mol)
        labels.append(leg)
    img = Draw.MolsToGridImage(
        mols, molsPerRow=mols_per_row, subImgSize=(300, 260), legends=labels
    )
    img.save(out_path)
    return out_path
