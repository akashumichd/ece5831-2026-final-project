"""Put a poke-env baseline bot on the local server to accept challenges from Foul Play.

Usage: python baseline_opponent.py <username> <number_of_battles>   (course venv, server running)
"""
import asyncio
import sys

from poke_env import AccountConfiguration
from poke_env.player import SimpleHeuristicsPlayer


async def main(name, n_battles):
    bot = SimpleHeuristicsPlayer(account_configuration=AccountConfiguration(name, None),
                                 battle_format="gen9randombattle")
    await bot.accept_challenges(None, n_battles)
    print(f"{name}: won {bot.n_won_battles} of {bot.n_finished_battles}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
