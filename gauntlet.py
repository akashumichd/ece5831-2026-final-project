"""Round-robin gauntlet between baseline bots on the local Showdown server.

Start the server first:  node pokemon-showdown start --no-security
Usage: python gauntlet.py [battles_per_pair]
"""
import asyncio
import math
import sys

from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer

BATTLE_FORMAT = "gen9randombattle"


def wilson_interval(wins, n, z=1.96):
    """95% confidence interval for a win rate."""
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


async def main(n_battles):
    players = {
        "Random": RandomPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
        "MaxBasePower": MaxBasePowerPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
        "SimpleHeuristics": SimpleHeuristicsPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
    }
    names = list(players)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            wins_before = players[second].n_won_battles
            await players[second].battle_against(players[first], n_battles=n_battles)
            wins = players[second].n_won_battles - wins_before
            low, high = wilson_interval(wins, n_battles)
            print(f"{second} vs {first}: {wins}/{n_battles} wins "
                  f"({100 * wins / n_battles:.1f}%, 95% CI {100 * low:.1f}-{100 * high:.1f}%)", flush=True)


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 100))
