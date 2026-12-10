"""Fitness for target rediscovery.

The GA is asked to build a molecule that looks like a chosen reference drug.
"Looks like" means Tanimoto similarity between Morgan fingerprints, so the main
term is that similarity. Two small side terms keep the answer from drifting into
something nobody could make or take:

    fitness = W_SIMILARITY * similarity
            + W_QED * QED
            - W_SA * normalized_SA

  * similarity     Tanimoto to the target, 0 to 1
  * QED            Bickerton drug-likeness, 0 to 1 (higher is better)
  * normalized_SA  Ertl synthetic accessibility rescaled to 0 to 1 (lower is better)

The weights are plain constants below so they are easy to change. With the
defaults a jump of 0.1 in similarity outweighs anything QED or SA can add, so
the curve is driven by similarity.
"""

import os
import sys

from rdkit import RDConfig
from rdkit.Chem import QED

from utils import mol_from_smiles, morgan_fp, tanimoto

# Weights of the three terms. Similarity dominates on purpose.
W_SIMILARITY = 1.0
W_QED = 0.10
W_SA = 0.05

# Molecules bigger than this are thrown away. Without a cap the search can
# inflate similarity by piling on atoms, which has nothing to do with the target.
MAX_HEAVY_ATOMS = 40

# The synthetic accessibility scorer ships in RDKit's Contrib folder instead of
# the main package. It is imported at runtime; if the folder is missing the SA
# term is skipped (reported as NaN) and the run still works.
_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
try:
    sys.path.append(_SA_DIR)
    import sascorer  # noqa: E402
    HAVE_SA = True
except ImportError:
    sascorer = None
    HAVE_SA = False
    print("Warning: RDKit SA_Score contrib not found, SA term disabled.")

# Raw SA scores run from about 1 (easy) to 10 (hard).
_SA_MIN, _SA_MAX = 1.0, 10.0


class TargetScorer:
    """Scores molecules against one fixed target structure."""

    def __init__(self, target_smiles):
        target = mol_from_smiles(target_smiles)
        if target is None:
            raise ValueError(f"Could not parse target SMILES: {target_smiles}")
        self.target_fp = morgan_fp(target)

    def similarity(self, mol):
        return tanimoto(morgan_fp(mol), self.target_fp)

    def score(self, smiles):
        """Return a dict with similarity, qed, sa and the combined fitness."""
        mol = mol_from_smiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
            return {"smiles": smiles, "similarity": 0.0, "qed": 0.0,
                    "sa": float("nan"), "combined": -1.0}

        sim = self.similarity(mol)
        q = QED.qed(mol)
        if HAVE_SA:
            sa_raw = sascorer.calculateScore(mol)
            sa_norm = min(max((sa_raw - _SA_MIN) / (_SA_MAX - _SA_MIN), 0.0), 1.0)
        else:
            sa_raw, sa_norm = float("nan"), 0.0

        combined = W_SIMILARITY * sim + W_QED * q - W_SA * sa_norm
        return {"smiles": smiles, "similarity": sim, "qed": q,
                "sa": sa_raw, "combined": combined}

    def score_population(self, smiles_list):
        """Score a list of SMILES and sort best first by combined fitness."""
        scored = [self.score(s) for s in smiles_list]
        scored.sort(key=lambda r: r["combined"], reverse=True)
        return scored
