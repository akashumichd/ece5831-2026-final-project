"""Belief model v1: predict an opponent's hidden moves, item, ability and tera type.

Trains the same network two ways and compares them on held-out teams:
  independent - sees one Pokemon at a time
  joint       - sees the whole team, so a Pokemon can attend to its teammates

Usage: python train_belief.py [epochs] [max_teams] [tag]
       tag names the run (default v1); any other tag saves to its own model and results files
"""
import glob
import json
import os
import sys
import time

import keras
import numpy as np
from keras import layers, ops

TEAM_SIZE = 6
MAX_MOVES = 4
EMBED_DIM = 128
NUM_LAYERS = 2
NUM_HEADS = 4
BATCH_SIZE = 256
CACHE = "../data/teams_encoded.npz"
VOCAB = "../data/vocab.json"
# moves the team generator limits to one user per team (from analyze_teams.py)
TEAM_LIMITED_MOVES = ["stealthrock", "terablast", "stickyweb", "toxicspikes", "defog", "rapidspin"]


def load_data():
    """Read the generated teams and turn names into integer ids (cached after the first run)."""
    if os.path.exists(CACHE):
        with open(VOCAB) as f:
            return dict(np.load(CACHE)), json.load(f)

    teams = []
    for path in sorted(glob.glob("../data/teams_*.jsonl")):
        with open(path) as f:
            teams.extend(json.loads(line) for line in f)

    mons = [mon for team in teams for mon in team]
    vocab = {
        "species": sorted({m["species"] for m in mons}),
        "moves": sorted({move for m in mons for move in m["moves"]}),
        "item": sorted({m["item"] for m in mons}),
        "ability": sorted({m["ability"] for m in mons}),
        "tera": sorted({m["tera"] for m in mons}),
    }
    # id 0 means "unknown" for everything except moves
    index = {key: {name: i + (key != "moves") for i, name in enumerate(names)} for key, names in vocab.items()}

    n = len(teams)
    data = {key: np.zeros((n, TEAM_SIZE), "int16") for key in ["species", "item", "ability", "tera"]}
    data["moves"] = np.full((n, TEAM_SIZE, MAX_MOVES), -1, "int16")  # -1 pads sets with fewer than 4 moves
    for t, team in enumerate(teams):
        for s, mon in enumerate(team):
            for key in ["species", "item", "ability", "tera"]:
                data[key][t, s] = index[key][mon[key]]
            for k, move in enumerate(mon["moves"]):
                data["moves"][t, s, k] = index["moves"][move]

    np.savez(CACHE, **data)
    with open(VOCAB, "w") as f:
        json.dump(vocab, f)
    return data, vocab


def multi_hot(move_ids, keep, num_moves):
    """(batch, 6, 4) move ids -> (batch, 6, num_moves) 0/1 array, only for the moves marked in keep."""
    out = np.zeros(move_ids.shape[:2] + (num_moves + 1,), "float32")
    ids = np.where(keep & (move_ids >= 0), move_ids, num_moves)  # everything else goes to a spare column
    np.put_along_axis(out, ids.astype("int64"), 1.0, axis=2)
    return out[:, :, :num_moves]


def make_batch(data, rng, num_moves):
    """Hide information the way a battle does and return (what we see, what we must predict)."""
    n = len(data["species"])
    # between 1 and 6 of the opponent's Pokemon have been seen
    seen = rng.random((n, TEAM_SIZE)).argsort(axis=1) < rng.integers(1, TEAM_SIZE + 1, (n, 1))
    # each seen Pokemon has shown 0 to 4 of its moves
    shown = rng.random((n, TEAM_SIZE, MAX_MOVES)).argsort(axis=2) < rng.integers(0, MAX_MOVES + 1, (n, TEAM_SIZE, 1))
    shown &= seen[:, :, None]
    known = {"item": 0.25, "ability": 0.25, "tera": 0.10}
    known = {key: (rng.random((n, TEAM_SIZE)) < p) & seen for key, p in known.items()}

    inputs = {
        "species": np.where(seen, data["species"], 0),
        "moves": multi_hot(data["moves"], shown, num_moves),
    }
    all_moves = multi_hot(data["moves"], np.ones_like(shown), num_moves)
    # -1 = not scored: moves already shown, and every move of an unseen Pokemon
    targets = {"moves": np.where(seen[:, :, None] & (inputs["moves"] == 0), all_moves, -1.0)}
    for key in ["item", "ability", "tera"]:
        inputs[key] = np.where(known[key], data[key], 0)
        targets[key] = np.where(seen & ~known[key], data[key], 0)  # 0 = not scored
    return inputs, targets


def one_mon_at_a_time(arrays):
    """(batch, 6, ...) -> (batch * 6, 1, ...): each Pokemon becomes its own team of one."""
    return {key: a.reshape((-1, 1) + a.shape[2:]) for key, a in arrays.items()}


class MaskedTeams(keras.utils.PyDataset):
    """Training batches with fresh random masks every time."""

    def __init__(self, data, num_moves, independent, seed):
        super().__init__()
        self.data, self.num_moves, self.independent = data, num_moves, independent
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(data["species"]))

    def __len__(self):
        return len(self.order) // BATCH_SIZE

    def __getitem__(self, i):
        rows = np.sort(self.order[i * BATCH_SIZE:(i + 1) * BATCH_SIZE])
        inputs, targets = make_batch({key: a[rows] for key, a in self.data.items()}, self.rng, self.num_moves)
        if self.independent:
            inputs, targets = one_mon_at_a_time(inputs), one_mon_at_a_time(targets)
        return inputs, targets

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.order))


def masked_move_loss(y_true, y_pred):
    """Binary cross-entropy over the hidden moves only, averaged per Pokemon."""
    scored = ops.cast(y_true >= 0, "float32")
    bce = ops.binary_crossentropy(ops.maximum(y_true, 0.0), y_pred, from_logits=True)
    num_mons = ops.sum(ops.max(scored, axis=-1))
    return ops.sum(bce * scored) / ops.maximum(num_mons, 1.0)


def build_model(sizes):
    """Transformer encoder over the Pokemon of a team. Works for a team of 6 or a team of 1."""
    species = keras.Input((None,), dtype="int32", name="species")
    moves = keras.Input((None, sizes["moves"]), name="moves")
    item = keras.Input((None,), dtype="int32", name="item")
    ability = keras.Input((None,), dtype="int32", name="ability")
    tera = keras.Input((None,), dtype="int32", name="tera")

    # one vector per Pokemon: add up the embeddings of everything we know about it
    x = (layers.Embedding(sizes["species"] + 1, EMBED_DIM)(species)
         + layers.Dense(EMBED_DIM, use_bias=False)(moves)
         + layers.Embedding(sizes["item"] + 1, EMBED_DIM)(item)
         + layers.Embedding(sizes["ability"] + 1, EMBED_DIM)(ability)
         + layers.Embedding(sizes["tera"] + 1, EMBED_DIM)(tera))

    for _ in range(NUM_LAYERS):
        attention = layers.MultiHeadAttention(NUM_HEADS, EMBED_DIM // NUM_HEADS)(x, x)
        x = layers.LayerNormalization()(x + attention)
        hidden = layers.Dense(EMBED_DIM * 4, activation="relu")(x)
        x = layers.LayerNormalization()(x + layers.Dense(EMBED_DIM)(hidden))

    outputs = {
        "moves": layers.Dense(sizes["moves"], name="moves_out")(x),
        "item": layers.Dense(sizes["item"] + 1, name="item_out")(x),
        "ability": layers.Dense(sizes["ability"] + 1, name="ability_out")(x),
        "tera": layers.Dense(sizes["tera"] + 1, name="tera_out")(x),
    }
    model = keras.Model([species, moves, item, ability, tera], outputs)
    skip_unknown = keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=0)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss={"moves": masked_move_loss, "item": skip_unknown, "ability": skip_unknown, "tera": skip_unknown})
    return model


def log_softmax(logits):
    logits = logits - logits.max(axis=-1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))


def evaluate(model, data, vocab, independent, seed=123):
    """Score a model on held-out teams. The seed fixes the masks so both models get the same test."""
    rng = np.random.default_rng(seed)
    num_moves = len(vocab["moves"])
    limited = {name: vocab["moves"].index(name) for name in TEAM_LIMITED_MOVES}
    # which species can have each team-limited move at all
    can_learn = np.zeros((len(vocab["species"]) + 1, num_moves), bool)
    flat_species = np.repeat(data["species"].reshape(-1), MAX_MOVES)
    flat_moves = data["moves"].reshape(-1)
    can_learn[flat_species[flat_moves >= 0], flat_moves[flat_moves >= 0]] = True

    total = {}

    def add(name, value, count):
        total[name] = total.get(name, 0.0) + float(value)
        total[name + "_n"] = total.get(name + "_n", 0.0) + float(count)

    n = len(data["species"])
    for start in range(0, n, 1024):
        inputs, targets = make_batch({key: a[start:start + 1024] for key, a in data.items()}, rng, num_moves)
        feed = one_mon_at_a_time(inputs) if independent else inputs
        pred = model.predict_on_batch(feed)
        pred = {key: p.reshape(targets["moves"].shape[:2] + (-1,)) for key, p in pred.items()}

        for key in ["item", "ability", "tera"]:
            scored = targets[key] > 0
            logp = log_softmax(pred[key])
            picked = np.take_along_axis(logp, targets[key][:, :, None].astype("int64"), axis=2)[:, :, 0]
            add(key + "_nll", -picked[scored].sum(), scored.sum())
            add(key + "_acc", (pred[key].argmax(axis=2) == targets[key])[scored].sum(), scored.sum())

        y = targets["moves"]
        hidden = y >= 0
        prob = 1 / (1 + np.exp(-pred["moves"]))
        bce = -(np.where(y == 1, np.log(prob + 1e-9), np.log(1 - prob + 1e-9))) * hidden
        num_hidden = (y == 1).sum(axis=2)  # hidden moves each Pokemon still has
        scored = num_hidden > 0
        add("moves_nll", bce.sum(axis=2)[scored].sum(), scored.sum())
        # guess the top-k most likely hidden moves, where k is how many are hidden
        order = np.argsort(-np.where(hidden, pred["moves"], -np.inf), axis=2)
        ranked = np.take_along_axis(y, order, axis=2)
        in_top_k = np.arange(num_moves)[None, None, :] < num_hidden[:, :, None]
        add("moves_acc", ((ranked == 1) & in_top_k).sum(), num_hidden.sum())

        # a teammate has already shown a team-limited move: how likely does the model think a second user is?
        for name, m in limited.items():
            shown_by_team = inputs["moves"][:, :, m].sum(axis=1, keepdims=True) - inputs["moves"][:, :, m]
            cases = (shown_by_team > 0) & hidden[:, :, m] & can_learn[inputs["species"], m] & scored
            add("p_second_" + name, prob[:, :, m][cases].sum(), cases.sum())
            add("true_second_" + name, (y[:, :, m] == 1)[cases].sum(), cases.sum())

    return {name: value / max(total[name + "_n"], 1) for name, value in total.items() if not name.endswith("_n")} | \
           {"cases_" + name: total["p_second_" + name + "_n"] for name in limited}


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    max_teams = int(sys.argv[2]) if len(sys.argv) > 2 and int(sys.argv[2]) > 0 else None
    tag = sys.argv[3] if len(sys.argv) > 3 else "v1"
    suffix = "" if tag == "v1" else "_" + tag

    data, vocab = load_data()
    if max_teams:
        data = {key: a[:max_teams] for key, a in data.items()}
    sizes = {key: len(names) for key, names in vocab.items()}
    n = len(data["species"])
    n_test = n_val = min(25000, n // 10)
    train = {key: a[:n - n_val - n_test] for key, a in data.items()}
    val = {key: a[n - n_val - n_test:n - n_test] for key, a in data.items()}
    test = {key: a[n - n_test:] for key, a in data.items()}
    print(f"teams: train {len(train['species']):,}, val {n_val:,}, test {n_test:,}; sizes {sizes}")

    results = {}
    for name, independent in [("independent", True), ("joint", False)]:
        keras.utils.set_random_seed(0)
        model = build_model(sizes)
        start = time.time()
        history = model.fit(MaskedTeams(train, sizes["moves"], independent, seed=1),
                            validation_data=MaskedTeams(val, sizes["moves"], independent, seed=2),
                            epochs=epochs, verbose=2)
        results[name] = evaluate(model, test, vocab, independent)
        results[name]["params"] = model.count_params()
        results[name]["train_minutes"] = (time.time() - start) / 60
        results[name]["val_loss"] = history.history["val_loss"]
        results[name]["history"] = history.history
        os.makedirs("models", exist_ok=True)
        model.save(f"models/belief_{name}{suffix}.keras")

        # written after each model so a finished run is kept even if the next one is stopped
        os.makedirs("../results", exist_ok=True)
        with open(f"../results/belief_{tag}.json", "w") as f:
            json.dump(results, f, indent=1)

    print(f"\n{'metric':28}{'independent':>14}{'joint':>14}")
    for metric in results["joint"]:
        if metric not in ("val_loss", "history"):
            print(f"{metric:28}{results['independent'][metric]:14.4f}{results['joint'][metric]:14.4f}")


if __name__ == "__main__":
    main()
