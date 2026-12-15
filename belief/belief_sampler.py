"""Team-aware set sampling for Foul Play, using the joint belief model.

Foul Play guesses each revealed opponent Pokemon's set from a count table, one Pokemon
at a time, so two Pokemon in one guessed team can both get Stealth Rock. Here the counts
are re-weighted by how much the rest of the team changes the model's prediction, and the
team is filled in one Pokemon at a time so later picks see the earlier ones.

Self-check: python belief_sampler.py
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "belief_joint.keras")
VOCAB_PATH = os.path.join(HERE, "..", "data", "vocab.json")
EPS = 1e-4


def normalize(name):
    """'Stealth Rock' -> 'stealthrock', the id format Showdown and Foul Play use."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


class BeliefSampler:
    def __init__(self, model_path=MODEL_PATH):
        import keras  # imported here so Foul Play's search worker processes never load TensorFlow

        self.model = keras.models.load_model(model_path, compile=False)
        with open(VOCAB_PATH) as f:
            vocab = json.load(f)
        self.num_moves = len(vocab["moves"])
        self.move_id = {normalize(name): i for i, name in enumerate(vocab["moves"])}
        # id 0 means unknown, as in training
        self.ids = {key: {normalize(name): i + 1 for i, name in enumerate(vocab[key])}
                    for key in ["species", "item", "ability", "tera"]}

    def move_probs(self, inputs):
        """Chance of each move for each Pokemon: (batch, team, num_moves)."""
        logits = np.asarray(self.model(inputs, training=False)["moves"])
        return np.clip(1 / (1 + np.exp(-logits)), EPS, 1 - EPS)

    def sample(self, mons, num_worlds, rng):
        """Pick a set for each revealed Pokemon in each of num_worlds guessed teams.

        mons: one dict per revealed Pokemon with species, moves (shown so far), item, ability,
        tera, candidates (the move lists of the sets still possible) and counts (how often the
        generator makes each). Returns choices[world][pokemon] = index into candidates, or None.
        """
        n, num_moves = len(mons), self.num_moves
        known = {key: np.array([[self.ids[key].get(normalize(mon[key]), 0) for mon in mons]], "int32")
                 for key in ["species", "item", "ability", "tera"]}
        shown = np.zeros((1, n, num_moves), "float32")
        for k, mon in enumerate(mons):
            for move in mon["moves"]:
                if normalize(move) in self.move_id:
                    shown[0, k, self.move_id[normalize(move)]] = 1

        # what the model expects from each Pokemon by itself (a team of one)
        alone = self.move_probs({"moves": shown[0][:, None, :], **{key: a.T for key, a in known.items()}})[:, 0, :]

        # one copy of the team per world; sampled moves get written into `moves` as we go
        team = {key: np.repeat(a, num_worlds, axis=0) for key, a in known.items()}
        moves = np.repeat(shown, num_worlds, axis=0)
        choices = [[None] * n for _ in range(num_worlds)]

        for k, mon in enumerate(mons):
            if not mon["candidates"]:
                continue
            counts = np.array(mon["counts"], "float64")
            weights = np.tile(counts / counts.sum(), (num_worlds, 1))

            # 0/1 rows: the still-hidden moves each candidate set would add
            hidden = np.zeros((len(counts), num_moves), "float32")
            for c, set_moves in enumerate(mon["candidates"]):
                for move in set_moves:
                    move = self.move_id.get(normalize(move))
                    if move is not None and shown[0, k, move] == 0:
                        hidden[c, move] = 1
            possible = hidden.max(axis=0)  # moves this Pokemon could still turn out to have

            if known["species"][0, k] != 0:
                with_team = self.move_probs({"moves": moves, **team})[:, k, :]
                # log of (chance given the team) / (chance alone), for having and for not having each move
                has = np.log(with_team / alone[k])
                has_not = np.log((1 - with_team) / (1 - alone[k])) * possible
                log_ratio = has @ hidden.T + has_not @ (1 - hidden).T  # (worlds, candidates)
                weights = weights * np.exp(log_ratio)
                weights /= weights.sum(axis=1, keepdims=True)

            for w in range(num_worlds):
                c = rng.choice(len(counts), p=weights[w])
                choices[w][k] = c
                moves[w, k] = np.maximum(moves[w, k], hidden[c])
        return choices


def sample_for_foul_play(sampler, opponent, remaining_sets, num_worlds):
    """Adapter for Foul Play's objects. Returns {pokemon name: [chosen set for each world]}."""
    revealed = [opponent.active] + list(opponent.reserve)
    mons = []
    for pkmn in revealed:
        sets = remaining_sets.get(pkmn.name, []) if pkmn.is_alive() else []
        mons.append({
            "species": pkmn.name,
            "moves": [move.name for move in pkmn.moves],
            "item": pkmn.item,
            "ability": pkmn.ability,
            "tera": pkmn.tera_type,
            "candidates": [s.pkmn_moveset.moves for s in sets],
            "counts": [s.pkmn_set.count for s in sets],
        })
    choices = sampler.sample(mons, num_worlds, np.random.default_rng())
    picked = {}
    for k, pkmn in enumerate(revealed):
        if mons[k]["candidates"]:
            sets = remaining_sets[pkmn.name]
            picked[pkmn.name] = [sets[choices[w][k]] for w in range(num_worlds)]
    return picked


if __name__ == "__main__":
    # Garchomp has shown Stealth Rock. Skarmory's two sets are equally common, one with
    # Stealth Rock. Counts alone would pick the Stealth Rock set half the time.
    sampler = BeliefSampler()
    garchomp = {"species": "Garchomp", "moves": ["stealthrock"], "item": None, "ability": None, "tera": None,
                "candidates": [], "counts": []}
    skarmory = {"species": "Skarmory", "moves": [], "item": None, "ability": None, "tera": None,
                "candidates": [["bodypress", "bravebird", "roost", "stealthrock"],
                               ["bodypress", "bravebird", "roost", "spikes"]],
                "counts": [100, 100]}
    rng = np.random.default_rng(0)
    worlds = 2000
    with_rocks = sum(choice[1] == 0 for choice in sampler.sample([garchomp, skarmory], worlds, rng)) / worlds
    alone = sum(choice[0] == 0 for choice in sampler.sample([skarmory], worlds, rng)) / worlds
    print(f"Skarmory guessed with Stealth Rock: {with_rocks:.1%} after Garchomp showed it, {alone:.1%} with no teammate")
    assert with_rocks < 0.15 and 0.4 < alone < 0.6
