# ga-molecular-generation

This repo is about the two operators at the core of a genetic algorithm,
**crossover** and **mutation**, and how they can be used to generate molecules.
It also shows how a GA can be pointed at a design goal instead of just shuffling
structures. Here the molecules are handled as graphs, atoms for nodes and bonds
for edges, so the operators work on the chemistry itself:

- **Crossover** is a fragment-recombination operator (`crossover.py`). Each of
  two parent graphs is cut at one acyclic bond, and a fragment from the first
  parent is joined to a fragment from the second. Rings stay intact, so ring
  systems pass between generations as units while the linkers and substituents
  around them are swapped.
- **Mutation** (`mutation.py`) introduces variation that recombination alone
  cannot produce. It adds or removes an atom, changes a bond order, or grafts a
  small group or ring from a generic list of building blocks onto the graph.

What turns this into goal-directed design is selection. After each generation
every molecule gets a score from the objective, fitter ones are picked more
often as parents, and a handful of the best are copied over untouched
(elitism). Repeat that for a few dozen generations and the population drifts
toward better scores.

## Worked example: celecoxib

To see this in action I ran it on a target rediscovery problem. The results
further down are from that run and trace how the search moved from the starting
fragments to where it ended up. The target is **celecoxib**:

```
Cc1ccc(-n2nc(C(F)(F)F)cc2-c2ccc(S(N)(=O)=O)cc2)cc1
```

![Celecoxib, the target](results/target_molecule.png)

The starting population is deliberately far from the target: benzene, pyridine,
cyclohexane, short amines and alcohols, and random small assemblies of these.
No known drug or celecoxib analog is in there, and none of the seeds gets above
0.20 Tanimoto to celecoxib. So anything good at the end had to be built by
crossover and mutation along the way, and the curves show that happening.

## Fitness

Similarity to the target is the Tanimoto coefficient between Morgan (ECFP)
fingerprints, radius 2, 2048 bits, computed with RDKit. The fitness adds two
small side terms so the molecules stay drug-like and reasonable to synthesise:

```
fitness = 1.0 * similarity + 0.10 * QED - 0.05 * normalized_SA
```

- **similarity**: Tanimoto to the target, 0 to 1
- **QED**: Bickerton quantitative estimate of drug-likeness, 0 to 1
- **normalized_SA**: Ertl synthetic accessibility score rescaled from 1-10 to 0-1

You can change the weights at the top of `objectives.py`. As set, similarity
counts ten times as much as QED.

## Generation loop

Each generation scores the population, keeps the elite, and fills the remaining
slots with children. A child comes from fragment-recombination crossover of two
tournament-selected parents, followed by mutation at a set rate. If a pair of
parents yields no valid recombination, one parent is mutated instead. Children
are canonicalized and duplicates within a generation are dropped. Because the
elite are always kept, the best fitness is non-decreasing from one generation to
the next.

## Results

Settings: population 100, 50 generations, mutation rate 0.5. A run takes about
18 seconds on a CPU.

![Best and mean fitness per generation](results/fitness_curve.png)

The best similarity to celecoxib climbed like this:

| generation | best similarity |
| --- | --- |
| 0 | 0.155 |
| 10 | 0.323 |
| 20 | 0.396 |
| 30 | 0.450 |
| 40 | 0.450 |
| 50 | 0.488 |

![Best molecule at each checkpoint, target on the right](results/evolution_strip.png)

The winning molecule is **4'-methylbiphenyl-4-sulfonamide**:

```
Cc1ccc(-c2ccc(S(N)(=O)=O)cc2)cc1
```

| similarity | QED | SA |
| --- | --- | --- |
| 0.488 | 0.885 | 1.48 |

At the end of the run the winner is converted to canonical SMILES and compared
with every molecule in the seed population. It is not there, and the console
prints `Best molecule novel (not in seed set): yes`. All 12 molecules in
`results/top_molecules.csv` are marked `novel` as well.

![Top molecules from the final generation](results/top_molecules.png)

### A close relative, not the target itself

The best similarity stops at 0.488. Celecoxib has a central pyrazole carrying a
CF3 group, flanked by a p-tolyl ring and a benzenesulfonamide ring. The GA
recovers the sulfonamide-phenyl and the tolyl pieces and joins them directly
into a biphenyl, but it does not assemble the CF3-pyrazole core that links them
in celecoxib. The winner is therefore a novel close relative of celecoxib, not
an exact rediscovery.

I don't see this as a failure. The GA was never handed celecoxib, it built
something related from scratch, and in generative design a new scaffold that
keeps the important pieces of a known drug is often more useful than a copy of
it.

### Fingerprint similarity and how molecules look

Tanimoto similarity on ECFP fingerprints counts shared circular atom
environments, not overall shape. A molecule that looks closer to the target to
the eye can score lower than one that shares more local substructures. That is
normal for fingerprint similarity. You can see it in the strip above, where the
best molecule at generation 10 looks busier than the ones after it.

## Running it

```
pip install -r requirements.txt
python run_optimization.py
```

Requirements are RDKit, numpy, pandas and matplotlib. Nothing is downloaded at
runtime. To use another target, change `TARGET_SMILES` and `TARGET_NAME` at the
top of `run_optimization.py`; population size and number of generations are in
the same block.

The synthetic accessibility score comes from RDKit's `Contrib/SA_Score` folder,
which is imported when the script starts. If that folder is not present, the SA
term is left out and the script prints a warning.

## Output files

Everything goes to `results/`:

- `fitness_curve.png`: best and population-mean similarity and fitness per generation
- `evolution_strip.png`: the best molecule at generations 0, 10, 20, 30, 40 and 50, with the target on the right
- `top_molecules.png`: grid of the top 12 molecules with their similarity, QED and SA
- `top_molecules.csv`: the same 12 molecules with an `origin` column (`seed` or `novel`)
- `target_molecule.png`: picture of the target
- `summary.json`: start and end similarity, the winner, the novelty check and the strip checkpoints

## Code layout

| file | contents |
| --- | --- |
| `run_optimization.py` | entry point: settings, run, plots, novelty check |
| `ga.py` | the evolutionary loop |
| `crossover.py` | fragment-recombination crossover |
| `mutation.py` | mutation operators |
| `objectives.py` | similarity, QED, SA and the combined fitness |
| `seeds.py` | the small starting molecules |
| `utils.py` | SMILES parsing, fingerprints, drawing |

## License

Apache License 2.0, see [LICENSE](LICENSE).
