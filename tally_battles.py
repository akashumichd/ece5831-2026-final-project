"""Collect the battle results from the Foul Play logs into results/battles.json.

Every finished battle leaves a "Winner: <name>" line in the log, and every search leaves
one "Iterations <i>: <count>" line per guessed team. The logs are large, so the notebook
and the report figures read the small JSON file this script writes.

Usage: python tally_battles.py
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def read_log(path, winner_prefix):
    """Return (1/0 per finished battle: did the bot named winner_prefix* win, iterations of every search)."""
    won, iterations = [], []
    with open(path, errors="replace") as f:
        for line in f:
            if "Winner:" in line:
                won.append(int(line.split("Winner:")[1].strip().startswith(winner_prefix)))
            elif "Iterations " in line:
                iterations.append(int(line.rsplit(":", 1)[1]))
    return won, iterations


def main():
    # belief bot vs stock Foul Play: one log per bot per pair, named <run>_Stock<hhmm>x<pair>.log
    head_to_head = []
    for stock_log in sorted(glob.glob(os.path.join(RESULTS, "h2h", "*_Stock*.log"))):
        run, name = os.path.basename(stock_log)[:-4].split("_Stock")
        belief_log = os.path.join(RESULTS, "h2h", f"{run}_Belief{name}.log")
        # the stock bot's log is used for the winners so a battle the belief bot lost by crashing still counts
        belief_won, stock = read_log(stock_log, "Belief")
        _, belief = read_log(belief_log, "Belief")
        head_to_head.append({"run": run, "pair": int(name.split("x")[1]), "belief_won": belief_won,
                             "belief_iterations": sum(belief) / max(len(belief), 1), "belief_searches": len(belief),
                             "stock_iterations": sum(stock) / max(len(stock), 1), "stock_searches": len(stock)})

    others = []
    for matchup, path, prefix in [
        ("Belief bot vs SimpleHeuristics", "vs_baseline/belief_foulplay.log", "BeliefVsHeur"),
        ("Foul Play vs SimpleHeuristics", "vs_baseline/stock_foulplay.log", "StockVsHeur"),
        ("Belief bot vs Laplace", "vs_laplace/belief_foulplay.log", "BeliefVsLaplace"),
        ("Foul Play vs Laplace", "vs_laplace/stock_foulplay.log", "StockVsLaplace"),
    ]:
        won, _ = read_log(os.path.join(RESULTS, path), prefix)
        others.append({"matchup": matchup, "wins": sum(won), "games": len(won)})

    with open(os.path.join(RESULTS, "battles.json"), "w") as f:
        json.dump({"head_to_head": head_to_head, "others": others}, f)

    for row in others:
        print(f"{row['matchup']:32} {row['wins']}/{row['games']}")
    for row in head_to_head:
        print(f"head-to-head {row['run']} pair {row['pair']}: {sum(row['belief_won'])}/{len(row['belief_won'])}  "
              f"iterations per guessed team: belief {row['belief_iterations']:,.0f}, stock {row['stock_iterations']:,.0f}")
    wins = sum(sum(row["belief_won"]) for row in head_to_head)
    games = sum(len(row["belief_won"]) for row in head_to_head)
    print(f"head-to-head total: {wins}/{games}")


if __name__ == "__main__":
    main()
