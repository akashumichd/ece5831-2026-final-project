"""Compare two ways of guessing an opponent's sets on held-out teams:
  counts - Foul Play's way: pick each Pokemon's set by how common it is
  belief - the same counts re-weighted by the joint belief model (belief_sampler.py)

Usage: python eval_sampler.py [teams] [worlds] [model_path] [tag]   (run from belief/)
"""
import json
import sys

import numpy as np

from belief_sampler import BeliefSampler
from train_belief import MAX_MOVES, TEAM_SIZE, load_data

NEVER_SHARED = ["stealthrock", "terablast", "stickyweb"]  # no generated team has two users of these


def evaluate(num_teams=2000, worlds=8, model_path=None):
    data, vocab = load_data()
    n = len(data["species"])
    species, moves = data["species"], np.sort(data["moves"], axis=2)

    # count table from the training teams only: species -> {move set: count}
    table = {}
    for s, m in zip(species[:n - 50000].reshape(-1), moves[:n - 50000].reshape(-1, MAX_MOVES)):
        sets = table.setdefault(int(s), {})
        sets[tuple(m)] = sets.get(tuple(m), 0) + 1

    sampler = BeliefSampler(model_path) if model_path else BeliefSampler()
    rng = np.random.default_rng(0)
    names = vocab["moves"]
    never_shared = [names.index(move) for move in NEVER_SHARED]
    total = {"counts": {"right": 0, "impossible": 0}, "belief": {"right": 0, "impossible": 0}}
    guesses = teams_scored = 0

    for t in rng.choice(np.arange(n - 25000, n), num_teams, replace=False):
        # hide information the same way training did: some Pokemon seen, each showing 0 to 4 moves
        seen = np.flatnonzero(rng.random(TEAM_SIZE).argsort() < rng.integers(1, TEAM_SIZE + 1))
        mons, truth = [], []
        for slot in seen:
            real = tuple(moves[t, slot])
            has = [m for m in real if m >= 0]
            shown = list(rng.permutation(has)[:rng.integers(0, MAX_MOVES + 1)])
            options = [(s, c) for s, c in table.get(int(species[t, slot]), {}).items() if set(shown) <= set(s)]
            if real not in [s for s, _ in options]:
                continue  # a set the training teams never had
            mons.append({"species": vocab["species"][species[t, slot] - 1],
                         "moves": [names[m] for m in shown], "item": None, "ability": None, "tera": None,
                         "candidates": [[names[m] for m in s if m >= 0] for s, _ in options],
                         "counts": [c for _, c in options], "sets": [s for s, _ in options]})
            truth.append(real)
        if not mons:
            continue
        teams_scored += 1
        guesses += len(mons) * worlds

        picks = {"belief": sampler.sample(mons, worlds, rng),
                 "counts": [[rng.choice(len(mon["counts"]), p=np.array(mon["counts"]) / sum(mon["counts"]))
                             for mon in mons] for _ in range(worlds)]}
        for method, chosen in picks.items():
            for world in chosen:
                guessed = [mons[k]["sets"][c] for k, c in enumerate(world)]
                total[method]["right"] += sum(g == real for g, real in zip(guessed, truth))
                total[method]["impossible"] += any(sum(move in g for g in guessed) > 1 for move in never_shared)

    results = {"teams": teams_scored, "worlds_per_team": worlds}
    for method, counts in total.items():
        results[method] = {"exact_set": counts["right"] / guesses,
                           "impossible_team": counts["impossible"] / (teams_scored * worlds)}
        print(f"{method:7} exact move set {results[method]['exact_set']:.1%}   "
              f"impossible team {results[method]['impossible_team']:.2%}")
    return results


if __name__ == "__main__":
    # optional third argument: a model file and a tag for the results file (default: the bot's model)
    results = evaluate(int(sys.argv[1]) if len(sys.argv) > 1 else 2000, int(sys.argv[2]) if len(sys.argv) > 2 else 8,
                       sys.argv[3] if len(sys.argv) > 3 else None)
    tag = "_" + sys.argv[4] if len(sys.argv) > 4 else ""
    with open(f"../results/sampler_eval{tag}.json", "w") as f:
        json.dump(results, f, indent=1)
