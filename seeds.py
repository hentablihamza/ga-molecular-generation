"""Starting population for the demo.

The run must show the GA building something, so the first generation is made of
tiny, generic molecules that look nothing like the target: solvents, simple
amines, short chains and single rings. No known drug or analog is in here.

A hand-written list alone would be small, so the rest of the starting
population is padded with random assemblies: a couple of random mutations
applied to the list entries. Anything that happens to start too close to the
target is dropped, which keeps the starting similarity low.
"""

import random

from mutation import mutate
from utils import canonical_smiles, mol_from_smiles, morgan_fp, tanimoto

BASE_SEEDS = [
    # one-ring aromatics and aliphatics
    "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "Oc1ccccc1", "Nc1ccccc1",
    "COc1ccccc1", "c1ccncc1", "Cc1ccncc1", "C1CCCCC1", "CC1CCCCC1",
    "NC1CCCCC1", "OC1CCCCC1", "C1CCNCC1", "C1CCOC1", "c1ccsc1", "c1cc[nH]c1",
    # short chains and small functional groups
    "CCO", "CCCO", "CCN", "CCCN", "CCCC", "CC(C)C", "CC(=O)O", "CC(=O)N",
    "CCC(=O)O", "CNC", "CCOC", "CC(C)O", "CC=O", "CCC#N",
    "NCCO", "CCS", "OCCO",
    # a few two-piece molecules
    "OCc1ccccc1", "NCc1ccccc1", "CC(=O)c1ccccc1", "CCOC(C)=O",
]

# Seeds more similar to the target than this are discarded.
MAX_SEED_SIMILARITY = 0.20


def build_seed_population(size, target_smiles, rng_seed=7):
    """Return `size` canonical SMILES that are all dissimilar to the target."""
    rnd = random.Random(rng_seed)
    state = random.getstate()
    random.seed(rng_seed)  # mutation uses the global generator

    target_fp = morgan_fp(mol_from_smiles(target_smiles))

    def far_enough(smi):
        mol = mol_from_smiles(smi)
        return mol is not None and tanimoto(morgan_fp(mol), target_fp) < MAX_SEED_SIMILARITY

    pop, seen = [], set()
    for smi in BASE_SEEDS:
        canon = canonical_smiles(smi)
        if canon and canon not in seen and far_enough(canon):
            seen.add(canon)
            pop.append(canon)

    # Random assemblies: take a base molecule and apply one to three random edits.
    tries = 0
    while len(pop) < size and tries < 20000:
        tries += 1
        smi = rnd.choice(BASE_SEEDS)
        for _ in range(rnd.randint(1, 3)):
            smi = mutate(smi, force=True)
        canon = canonical_smiles(smi)
        mol = mol_from_smiles(canon) if canon else None
        # keep the starting molecules small
        if mol is None or mol.GetNumHeavyAtoms() > 14:
            continue
        if canon not in seen and far_enough(canon):
            seen.add(canon)
            pop.append(canon)

    random.setstate(state)
    return pop[:size]
