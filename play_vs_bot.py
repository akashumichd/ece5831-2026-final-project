"""Put a bot on the local Showdown server so a human can battle it in the browser.

1. Start the server:  node pokemon-showdown start --no-security   (in pokemon-showdown/)
2. Run this script:   python play_vs_bot.py [number_of_battles]
3. Open http://localhost:8000 in a browser, pick any name, and challenge
   the user "PracticeBot" to a [Gen 9] Random Battle.

Each finished battle is added to results/human_vs_bot.txt and its replay is
saved in results/replays/.
"""
import asyncio
import sys
from datetime import datetime

from poke_env import AccountConfiguration
from poke_env.player import SimpleHeuristicsPlayer

BOT_NAME = "PracticeBot"


async def main(n_battles):
    bot = SimpleHeuristicsPlayer(
        account_configuration=AccountConfiguration(BOT_NAME, None),
        battle_format="gen9randombattle",
        save_replays="results/replays",
    )
    print(f"{BOT_NAME} is online and waiting for {n_battles} challenge(s)", flush=True)
    recorded = set()
    for _ in range(n_battles):
        await bot.accept_challenges(None, 1)
        for tag, battle in bot.battles.items():
            if tag not in recorded and battle.finished:
                recorded.add(tag)
                line = (f"{datetime.now():%Y-%m-%d %H:%M} {tag}: bot ({type(bot).__name__}) "
                        f"{'won' if battle.won else 'lost'} vs {battle.opponent_username} in {battle.turn} turns")
                print(line, flush=True)
                with open("results/human_vs_bot.txt", "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1))
