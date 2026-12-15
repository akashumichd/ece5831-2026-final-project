# Guessing Hidden Teams: A Transformer Belief Model for Pokemon Random Battles

Akash Gupta, ECE 5831 Pattern Recognition and Neural Networks, Fall 2026, University of Michigan-Dearborn

In Pokemon Showdown random battles most of the opponent's team is hidden. A Pokemon is revealed only when it enters the battle, and its moves, item, ability and Tera type stay hidden until they are used. Search bots handle this by guessing complete opponent teams and searching each guess. Foul Play, the strongest open-source bot, guesses each revealed Pokemon's set from a table of counts, one Pokemon at a time.

This project is a belief model that guesses the hidden parts of a team from everything revealed so far, including what teammates have shown. It is a small transformer encoder written in Keras and trained on 500,000 teams from Showdown's own team generator. I put it inside Foul Play's search as the set guesser and tested the result on a local server.

## Links

| | |
|---|---|
| Presentation slides | [Google Drive folder](https://drive.google.com/drive/folders/1OMy-71d5pkQDUhVSHleAbAiDY39o7GhU?usp=sharing), in `presentation/` |
| Final report | [Google Drive folder](https://drive.google.com/drive/folders/1OMy-71d5pkQDUhVSHleAbAiDY39o7GhU?usp=sharing), in `report/` |
| Dataset | [Google Drive folder](https://drive.google.com/drive/folders/1OMy-71d5pkQDUhVSHleAbAiDY39o7GhU?usp=sharing), in `dataset/` |

`final-project.ipynb` shows how to run the project, with all cells executed. Its last section lets you play against the bot in your browser, after the setup under "Playing against the bot" below.

## How it works

![How the bot chooses a move](figures/system.png)

Foul Play tracks the battle, guesses a few complete opponent teams each turn, searches each one with Monte Carlo tree search, and adds up the results. My change is the guessing step. Showdown's team generator has team rules, for example it never puts Stealth Rock on two Pokemon of the same team, so once one opponent has used Stealth Rock the right guess for its teammates changes. A guesser that looks at one Pokemon at a time cannot use that.

![The belief model](figures/model.png)

The model turns each Pokemon into one vector (the sum of the embeddings of its species, shown moves, item, ability and Tera type), passes the team through two transformer encoder layers, and predicts the hidden moves, item, ability and Tera type of every Pokemon it has seen. Training hides part of each team at random. To measure what seeing the team adds, the same network is also trained on one Pokemon at a time ("independent") and compared with the version that sees the whole team ("joint").

## Results

Belief model on 25,000 held-out teams (20 epochs):

| | Independent | Joint |
|---|---|---|
| Hidden moves, top-k accuracy | 82.8% | 83.0% |
| Item accuracy | 87.2% | 87.3% |
| Chance of a second Stealth Rock after a teammate showed it (true rate 0%) | 19.6% | 1.1% |
| Chance of a second Tera Blast after a teammate showed it (true rate 0%) | 16.4% | 0.3% |

Seeing the team barely changes the average accuracy, because most of a Pokemon's set is decided by its species. It matters in the cases where a teammate's revealed move rules something out, and there the joint model is far better.

Set sampler on 3,000 held-out teams, 8 guesses each (the 8-epoch model the bot uses):

| | Exact move set | Impossible guessed team |
|---|---|---|
| Counts (Foul Play) | 67.9% | 1.43% |
| Counts and belief model | 68.5% | 0.10% |

Battles on a local server with 100 ms of search per guessed team:

| Matchup | Wins | Win rate |
|---|---|---|
| Belief bot vs SimpleHeuristics | 45 of 50 | 90.0% |
| Foul Play vs SimpleHeuristics | 45 of 50 | 90.0% |
| Belief bot vs Laplace | 47 of 100 | 47.0% |
| Foul Play vs Laplace | 50 of 100 | 50.0% |
| Belief bot vs Foul Play | 309 of 603 | 51.2% (95% interval 47.3% to 55.2%) |

The better guesses did not turn into a win rate I could tell apart from 50%. The first head-to-head run gave 54.2% over 288 battles and the second, with no other battles running on the laptop, gave 48.6% over 315. I also played the bot twice myself and lost both games. The report has the details and the limitations.

## Running it

Everything except the battles needs only Python and the packages in `requirements.txt`:

```
pip install -r requirements.txt
jupyter notebook final-project.ipynb
```

The notebook loads the encoded dataset from `data/` and the trained models from `belief/models/`. To train from scratch, run these from `belief/`:

```
python train_belief.py 8            # the model the bot uses
python train_belief.py 20 0 v2      # the longer run
python eval_sampler.py 3000 8       # set sampler check
```

To regenerate the raw teams you need a built copy of [pokemon-showdown](https://github.com/smogon/pokemon-showdown) in this folder, then `node sim/gen_teams.js 125000 data/teams_100.jsonl 100` (I used seeds 100, 200, 300 and 400). The raw files are in the dataset link above.

## Playing against the bot (optional, Windows only)

None of this is needed for sections 1 to 5 of the notebook. It is only for playing against the bot yourself or running the bot battles again. I have only run it on Windows 11 and the scripts use Windows paths, so it will not work as written on macOS or Linux.

Install these first:

- Git
- Python 3.11 or newer (I used 3.13)
- Node.js (I used v26), for the Pokemon Showdown server
- Rust, because Foul Play's battle engine (poke-engine) is compiled from source when it is installed. I used rustup with the `stable-x86_64-pc-windows-gnu` toolchain and MinGW-w64 (WinLibs) on the PATH. The default MSVC toolchain with the Visual Studio Build Tools should also work, but I have not tried it.

Then run these in PowerShell from this folder:

```
git clone https://github.com/smogon/pokemon-showdown
cd pokemon-showdown
git checkout 51d66c4
npm install
node build
cd ..

git clone https://github.com/pmariglia/foul-play
cd foul-play
git checkout 8f541f8
git apply --ignore-whitespace ..\foul-play-patch\belief_hook.patch
cd ..

python -m venv fp-venv
fp-venv\Scripts\python.exe -m pip install -r foul-play\requirements.txt tensorflow keras
```

The last command compiles poke-engine and takes several minutes. When it is done the folder has `pokemon-showdown/`, `foul-play/` and `fp-venv/` next to the notebook.

To play, open `final-project.ipynb` and run the first cell in section 6. It starts the local server and the bot and opens `http://localhost:8000` in your browser. Use Chrome, and when it asks whether the page may access other apps and services on this device, allow it, because the page has to connect to the server on your own computer. Then, in the Pokemon Showdown page:

1. In the top right corner of the page click **Choose name**, type any name and press Enter. No password or account is needed on a local server.
2. On the Home tab click the **Find a user** button, type `BeliefBot` and press Enter.
3. In the small window that opens for BeliefBot, click **Challenge**.
4. Check that the format says **[Gen 9] Random Battle** (it is the default) and click **Challenge** again to send it.
5. The bot accepts after a few seconds and the battle opens in a new tab at the top of the page. Both sides get six random Pokemon, so there is no team to build.
6. Each turn, click one of your four moves under **Attack**, or click one of your other Pokemon under **Switch** to change to it. The bot takes a few seconds to answer each turn. The battle ends when one side has no Pokemon left. To stop early, close the battle tab with its x and confirm that you forfeit.

When you are done, run the second cell in section 6. It stops the bot and the server.

The same thing without the notebook: start the server with `node pokemon-showdown start --no-security` from `pokemon-showdown/`, then run `fp-venv\Scripts\python.exe play_vs_belief_bot.py`, open `http://localhost:8000` yourself and follow the same six steps.

To run the bot battles again, with the server running:

```
fp-venv\Scripts\python.exe head_to_head.py run 3 200
python tally_battles.py
```

The first plays the belief bot against unmodified Foul Play in three pairs, and the second collects the results from the logs into `results/battles.json`.

All battles were played on a local server. Nothing in this project connects to the public Showdown ladder.

## Files

| Path | What it is |
|---|---|
| `final-project.ipynb` | Walkthrough of the whole project with results |
| `belief/train_belief.py` | Data encoding, masking, the model, training and evaluation |
| `belief/belief_sampler.py` | Team-aware set sampler used by the bot |
| `belief/eval_sampler.py` | Compares the sampler with count-based guessing on held-out teams |
| `belief/analyze_teams.py` | Checks which parts of a set depend on teammates |
| `belief/models/` | Trained models (`belief_joint.keras` is the one the bot uses) |
| `sim/gen_teams.js` | Generates teams with Showdown's team generator |
| `data/` | Encoded teams and vocabulary |
| `foul-play-patch/belief_hook.patch` | The change to Foul Play that calls the sampler |
| `head_to_head.py`, `tally_battles.py` | Run and count the bot battles |
| `gauntlet.py`, `baseline_opponent.py` | Baseline bots from poke-env |
| `play_vs_belief_bot.py`, `play_vs_bot.py` | Play against a bot in the browser |
| `results/` | Saved results that the notebook and the report read |

## Credits

The bot is built on [Foul Play](https://github.com/pmariglia/foul-play) and [poke-engine](https://github.com/pmariglia/poke-engine) by pmariglia. Foul Play is licensed under GPL-3.0, so the patch in `foul-play-patch/` is under the same license. The simulator, team generator and server are [Pokemon Showdown](https://github.com/smogon/pokemon-showdown) (MIT). The baseline bots come from [poke-env](https://github.com/hsahovic/poke-env) (MIT), and one of the opponents is [Laplace](https://github.com/influxtion/Laplace-Pokemon-Showdown-AI) (MIT). Foul Play's set counts come from [pkmn/randbats](https://github.com/pkmn/randbats).
