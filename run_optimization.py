"""Target rediscovery with a genetic algorithm.

Run it with:

    python run_optimization.py

The GA starts from tiny generic molecules (benzene, short amines, ...) that look
nothing like the target drug, then evolves them with fragment crossover and
mutation to maximise Morgan-fingerprint Tanimoto similarity to the target.
No data download and no trained model are needed, it only needs RDKit.

The results/ folder gets the fitness curve, an evolution strip with the best
molecule at a handful of generations next to the target, a grid of the best
molecules, and a CSV of the top candidates. A novelty check at the end reports
whether the best molecule was already in the starting population.
"""

import json
import os
import random

import matplotlib
matplotlib.use("Agg")  # draw straight to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

from ga import MoleculeGA
from objectives import W_QED, W_SA, W_SIMILARITY, TargetScorer
from seeds import build_seed_population
from utils import canonical_smiles, draw_grid, mol_from_smiles

# ---- what to rediscover ---------------------------------------------------
TARGET_NAME = "celecoxib"
TARGET_SMILES = "O=S(=O)(N)c1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(C)cc2)cc1"

# ---- GA settings ----------------------------------------------------------
POPULATION = 100
GENERATIONS = 50
MUTATION_RATE = 0.5
ELITISM = 4
RANDOM_SEED = 42

TOP_K = 12          # molecules shown in the grid and CSV
RESULTS_DIR = "results"

# How many generation panels go into the evolution strip, counting gen 0 and
# the last generation.
N_CHECKPOINTS = 6


def plot_curves(history, target_name, out_path):
    """Left: similarity to the target. Right: the combined fitness."""
    gens = range(len(history["best_sim"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.plot(gens, history["best_sim"], color="tab:blue", lw=2, label="best")
    ax1.plot(gens, history["mean_sim"], color="tab:orange", lw=1.5, label="population mean")
    ax1.set_xlabel("generation")
    ax1.set_ylabel(f"Tanimoto similarity to {target_name}")
    ax1.set_title("Similarity to the target")
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.plot(gens, history["best_fitness"], color="tab:blue", lw=2, label="best")
    ax2.plot(gens, history["mean_fitness"], color="tab:orange", lw=1.5, label="population mean")
    ax2.set_xlabel("generation")
    ax2.set_ylabel("combined fitness")
    ax2.set_title("Combined fitness (similarity + QED - SA)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left")

    fig.suptitle(f"Target rediscovery: {target_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def pick_checkpoints(best_smiles_per_gen, n_points=N_CHECKPOINTS):
    """Generations shown in the evolution strip, in order.

    The default is n_points evenly spaced generations from 0 to the last one
    (0, 10, 20, 30, 40, 50 for a 50 generation run), so it scales with whatever
    GENERATIONS is set to. A panel whose molecule is the same as the panel
    before it is fine, the strip is meant to be honest about plateaus.

    Only when every evenly spaced panel shows the same molecule does the
    function fall back to the generations where the best molecule changed, so
    the strip still shows a real progression instead of a row of copies.
    """
    last = len(best_smiles_per_gen) - 1
    if last <= 0:
        return [0]
    n_points = max(2, min(n_points, last + 1))
    even = sorted({int(round(i * last / (n_points - 1))) for i in range(n_points)})

    if len({best_smiles_per_gen[g] for g in even}) > 1:
        return even

    # All even panels identical: look for changes anywhere in the run.
    changes = [g for g in range(1, last + 1)
               if best_smiles_per_gen[g] != best_smiles_per_gen[g - 1]]
    if not changes:
        return even  # the best really never changed; show the even panels

    slots = n_points - 2  # room left between gen 0 and the last gen
    if slots <= 0:
        return sorted({0, last})
    if len(changes) > slots:
        step = (len(changes) - 1) / max(slots - 1, 1)
        changes = sorted({changes[int(round(i * step))] for i in range(slots)})
    return sorted({0, *changes, last})


def draw_evolution_strip(checkpoints, out_path):
    """One row: best molecule at each checkpoint, target on the right."""
    mols = [Chem.MolFromSmiles(c["smiles"]) for c in checkpoints]
    mols.append(Chem.MolFromSmiles(checkpoints[0]["target_smiles"]))
    labels = [f"gen {c['generation']}, sim {c['similarity']:.2f}" for c in checkpoints]
    labels.append(f"target: {TARGET_NAME}")

    drawer = rdMolDraw2D.MolDraw2DCairo(300 * len(mols), 320, 300, 320)
    opts = drawer.drawOptions()
    opts.legendFontSize = 20
    opts.padding = 0.08
    drawer.DrawMolecules(mols, legends=labels)
    drawer.FinishDrawing()
    with open(out_path, "wb") as fh:
        fh.write(drawer.GetDrawingText())
    return out_path


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # The crossover and mutation code uses Python's global random module.
    random.seed(RANDOM_SEED)

    scorer = TargetScorer(TARGET_SMILES)
    target_canon = canonical_smiles(TARGET_SMILES)

    seeds = build_seed_population(POPULATION, TARGET_SMILES)
    start_scores = scorer.score_population(seeds)
    print(f"Target: {TARGET_NAME}  {target_canon}")
    print(f"Weights: similarity {W_SIMILARITY}, QED {W_QED}, SA penalty {W_SA}")
    print(f"Seed population: {len(seeds)} small generic molecules, "
          f"best starting similarity {start_scores[0]['similarity']:.3f}\n")

    ga = MoleculeGA(
        scorer=scorer,
        seed_smiles=seeds,
        population_size=POPULATION,
        n_generations=GENERATIONS,
        mutation_rate=MUTATION_RATE,
        elitism=ELITISM,
        seed=RANDOM_SEED,
    )
    final = ga.run()

    # ---- evolution strip --------------------------------------------------
    best_per_gen = ga.history["best_smiles"]
    checkpoints = []
    for g in pick_checkpoints(best_per_gen):
        checkpoints.append({
            "generation": g,
            "smiles": best_per_gen[g],
            "similarity": round(ga.history["best_sim"][g], 4),
            "target_smiles": target_canon,
        })
    strip_path = os.path.join(RESULTS_DIR, "evolution_strip.png")
    draw_evolution_strip(checkpoints, strip_path)

    # ---- novelty check ----------------------------------------------------
    best = final[0]
    best_smiles = canonical_smiles(best["smiles"])
    in_seed = best_smiles in ga.seed_set
    is_target = best_smiles == target_canon

    # ---- plots ------------------------------------------------------------
    curve_path = os.path.join(RESULTS_DIR, "fitness_curve.png")
    plot_curves(ga.history, TARGET_NAME, curve_path)

    top = final[:TOP_K]
    legends = []
    for r in top:
        tag = "seed" if r["smiles"] in ga.seed_set else "new"
        legends.append(f"sim {r['similarity']:.2f} QED {r['qed']:.2f} SA {r['sa']:.1f} [{tag}]")
    grid_path = os.path.join(RESULTS_DIR, "top_molecules.png")
    draw_grid([r["smiles"] for r in top], legends, grid_path)

    target_path = os.path.join(RESULTS_DIR, "target_molecule.png")
    Draw.MolToImage(mol_from_smiles(TARGET_SMILES), size=(400, 320)).save(target_path)

    # ---- csv + summary ----------------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, "top_molecules.csv")
    pd.DataFrame(
        [
            {
                "smiles": r["smiles"],
                "similarity": round(r["similarity"], 4),
                "qed": round(r["qed"], 4),
                "sa": round(r["sa"], 4),
                "combined": round(r["combined"], 4),
                "origin": "seed" if r["smiles"] in ga.seed_set else "novel",
            }
            for r in top
        ]
    ).to_csv(csv_path, index=False)

    summary = {
        "target_name": TARGET_NAME,
        "target_smiles": target_canon,
        "population": POPULATION,
        "generations": GENERATIONS,
        "start_best_similarity": round(ga.history["best_sim"][0], 4),
        "end_best_similarity": round(ga.history["best_sim"][-1], 4),
        "best_smiles": best_smiles,
        "best_qed": round(best["qed"], 4),
        "best_sa": round(best["sa"], 4),
        "best_novel_not_in_seed_set": not in_seed,
        "best_equals_target": is_target,
        "checkpoints": [
            {k: c[k] for k in ("generation", "smiles", "similarity")}
            for c in checkpoints
        ],
    }
    summary_path = os.path.join(RESULTS_DIR, "summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\nSaved:")
    for p in (curve_path, strip_path, grid_path, csv_path, target_path, summary_path):
        print(f"  {p}")

    print(f"\nBest similarity: {summary['start_best_similarity']:.3f} (generation 0) "
          f"-> {summary['end_best_similarity']:.3f} (generation {GENERATIONS})")
    print(f"Best molecule: {best_smiles}")
    print(f"  similarity {best['similarity']:.3f} | QED {best['qed']:.3f} | SA {best['sa']:.2f}")
    print(f"Best molecule novel (not in seed set): {'no' if in_seed else 'yes'}")
    print(f"Best molecule equals the target: {'yes' if is_target else 'no'}")


if __name__ == "__main__":
    main()
