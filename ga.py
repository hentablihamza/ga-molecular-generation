"""The evolutionary loop.

Each generation does the following:
  1. score every molecule (similarity to the target plus the small QED/SA terms),
  2. copy the best few straight into the next population (elitism),
  3. fill the rest by picking two parents in tournaments, recombining them with
     the fragment crossover, and mutating the child,
  4. record the best and mean values for the plots.

Because the elite are always carried over, the best fitness can only stay level
or go up from one generation to the next.
"""

import random

from crossover import crossover_one
from mutation import mutate
from utils import canonical_smiles


class MoleculeGA:
    def __init__(
        self,
        scorer,
        seed_smiles,
        population_size=100,
        n_generations=50,
        mutation_rate=0.5,
        elitism=4,
        tournament_size=3,
        seed=42,
    ):
        self.scorer = scorer
        self.population_size = population_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.tournament_size = tournament_size
        self.rng = random.Random(seed)

        # Keep an untouched copy of the starting molecules for the novelty check.
        self.seed_set = {canonical_smiles(s) for s in seed_smiles}
        self.population = list(self.seed_set)

        # Per-generation numbers used by the plots.
        self.history = {"best_fitness": [], "mean_fitness": [],
                        "best_sim": [], "mean_sim": [], "best_smiles": []}
        self.scored = []

    def _tournament(self):
        """Pick one parent: the fittest of a small random sample."""
        k = min(self.tournament_size, len(self.scored))
        contenders = self.rng.sample(self.scored, k)
        return max(contenders, key=lambda r: r["combined"])["smiles"]

    def _make_child(self):
        parent_a = self._tournament()
        parent_b = self._tournament()
        child = crossover_one(parent_a, parent_b)
        if child is None:
            # No valid recombination for this pair, so mutate one parent instead.
            return mutate(parent_a, force=True)
        return mutate(child, rate=self.mutation_rate)

    def run(self, verbose=True):
        """Run the search and return the final population, best first."""
        self.scored = self.scorer.score_population(self.population)
        self._record(0, verbose)

        for gen in range(1, self.n_generations + 1):
            next_pop = [r["smiles"] for r in self.scored[: self.elitism]]
            seen = set(next_pop)

            attempts = 0
            while len(next_pop) < self.population_size and attempts < 5000:
                attempts += 1
                canon = canonical_smiles(self._make_child())
                if canon and canon not in seen:
                    seen.add(canon)
                    next_pop.append(canon)

            self.scored = self.scorer.score_population(next_pop)
            self._record(gen, verbose)

        return self.scored

    def _record(self, gen, verbose):
        sc = self.scored
        n = len(sc)
        top = sc[0]
        self.history["best_fitness"].append(top["combined"])
        self.history["mean_fitness"].append(sum(r["combined"] for r in sc) / n)
        self.history["best_sim"].append(top["similarity"])
        self.history["mean_sim"].append(sum(r["similarity"] for r in sc) / n)
        # Remember which molecule was on top, so the evolution strip can draw it.
        self.history["best_smiles"].append(top["smiles"])
        if verbose:
            print(
                f"Gen {gen:2d} | best sim {top['similarity']:.3f} | "
                f"mean sim {self.history['mean_sim'][-1]:.3f} | "
                f"fitness {top['combined']:.3f} | {top['smiles']}"
            )
