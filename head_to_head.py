"""Foul Play with the belief model vs stock Foul Play, on the local server.

Usage: python head_to_head.py run [pairs] [games_per_pair]   start the battles (several pairs side by side)
       python head_to_head.py tally                          count the results so far

Needs the local server running (see README.md). Run with fp-venv's Python.
"""
import glob
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "results", "h2h")
SERVER = "ws://localhost:8000/showdown/websocket"
SEARCH_MS = "100"


def wilson_interval(wins, n, z=1.96):
    """95% confidence interval for a win rate (same formula as gauntlet.py)."""
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def start_bot(name, mode, games, use_belief, run_id, opponent=None):
    command = [sys.executable, "run.py", "--websocket-uri", SERVER, "--ps-username", name,
               "--bot-mode", mode, "--pokemon-format", "gen9randombattle",
               "--search-time-ms", SEARCH_MS, "--run-count", str(games), "--log-level", "INFO"]
    if opponent:
        command += ["--user-to-challenge", opponent]
    # one thread each for TensorFlow so the belief bot does not take CPU from the other battles
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1")
    env.pop("BELIEF_DIR", None)
    if use_belief:
        env["BELIEF_DIR"] = os.path.join(HERE, "belief")
    log = open(os.path.join(LOG_DIR, f"{run_id}_{name}.log"), "w")
    return subprocess.Popen(command, cwd=os.path.join(HERE, "foul-play"), env=env, stdout=log, stderr=log)


def run(pairs, games):
    os.makedirs(LOG_DIR, exist_ok=True)
    run_id = time.strftime("%m%d_%H%M")
    bots = []
    for i in range(1, pairs + 1):
        bots.append(start_bot(f"Stock{run_id[-4:]}x{i}", "accept_challenge", games, False, run_id))
    time.sleep(10)  # let the stock bots log in before they get challenged
    for i in range(1, pairs + 1):
        bots.append(start_bot(f"Belief{run_id[-4:]}x{i}", "challenge_user", games, True, run_id,
                              opponent=f"Stock{run_id[-4:]}x{i}"))
    for bot in bots:
        bot.wait()
    tally()


def tally():
    """Count 'Winner:' lines in the stock bots' logs (each battle is logged once per bot).

    The stock side's log is used so that a battle the belief bot loses by crashing still counts.
    """
    wins = games = 0
    for path in sorted(glob.glob(os.path.join(LOG_DIR, "*_Stock*.log"))):
        with open(path, errors="replace") as f:
            winners = [line.split("Winner:")[1].strip() for line in f if "Winner:" in line]
        wins += sum(name.startswith("Belief") for name in winners)
        games += len(winners)
    if games:
        low, high = wilson_interval(wins, games)
        print(f"Belief Foul Play vs stock Foul Play: {wins}/{games} = {wins / games:.1%} "
              f"(95% CI {low:.1%}-{high:.1%})")
    else:
        print("no finished battles yet")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 3, int(sys.argv[3]) if len(sys.argv) > 3 else 100)
    else:
        tally()
