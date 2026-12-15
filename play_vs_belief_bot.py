"""Put the belief bot (Foul Play's search + my belief model) on the local server for a human to battle.

1. Start the server:  node pokemon-showdown start --no-security   (in pokemon-showdown/)
2. Run this script:   fp-venv\\Scripts\\python.exe play_vs_belief_bot.py [number_of_battles]
3. Open http://localhost:8000 in Chrome, pick any name, find the user "BeliefBot"
   and challenge it to a [Gen 9] Random Battle.

The bot's log (its guessed sets and chosen moves) goes to results/human_vs_belief/.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BOT_NAME = "BeliefBot"
SEARCH_MS = "1000"  # thinking time per guessed team; the head-to-head runs used 100
PARALLEL = "4"      # guessed teams searched at once


def main(n_battles):
    log_dir = os.path.join(HERE, "results", "human_vs_belief")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, time.strftime("%m%d_%H%M") + ".log")
    env = dict(os.environ, BELIEF_DIR=os.path.join(HERE, "belief"), TF_CPP_MIN_LOG_LEVEL="2")
    command = [sys.executable, "run.py", "--websocket-uri", "ws://localhost:8000/showdown/websocket",
               "--ps-username", BOT_NAME, "--bot-mode", "accept_challenge",
               "--pokemon-format", "gen9randombattle", "--search-time-ms", SEARCH_MS,
               "--search-parallelism", PARALLEL, "--run-count", str(n_battles), "--log-level", "INFO"]
    print(f"{BOT_NAME} is online and waiting for {n_battles} challenge(s). Log: {log_path}", flush=True)
    with open(log_path, "w") as log:
        subprocess.run(command, cwd=os.path.join(HERE, "foul-play"), env=env, stdout=log, stderr=log)
    with open(log_path, errors="replace") as log:
        for line in log:
            if "Winner:" in line:
                print(line.strip())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
