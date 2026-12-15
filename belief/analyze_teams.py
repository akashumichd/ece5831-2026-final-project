"""Do teammates' sets depend on each other in generated gen9 random battle teams?

For every move, count how often two or more Pokemon on the same team have it,
and compare with shuffled teams where each slot comes from a different real team.
If the generator picked sets independently, the two numbers would match.

Usage: python analyze_teams.py
"""
import glob
import json
import random
from collections import Counter

random.seed(0)

teams = []
for path in sorted(glob.glob("../data/teams_*.jsonl")):
    with open(path) as f:
        teams.extend(json.loads(line) for line in f)
print(f"teams: {len(teams):,}")

species = Counter(mon["species"] for team in teams for mon in team)
sets = {(m["species"], m["role"], m["item"], m["ability"], m["tera"], tuple(m["moves"]))
        for team in teams for m in team}
print(f"species: {len(species)}, roles: {len({m['role'] for t in teams for m in t})}, "
      f"moves: {len({mv for t in teams for m in t for mv in m['moves']})}, "
      f"items: {len({m['item'] for t in teams for m in t})}, "
      f"abilities: {len({m['ability'] for t in teams for m in t})}, "
      f"distinct full sets: {len(sets):,}")

# shuffled teams: slot i of each fake team comes from a random real team
shuffled = [list(team) for team in teams]
for slot in range(6):
    column = [team[slot] for team in teams]
    random.shuffle(column)
    for fake, mon in zip(shuffled, column):
        fake[slot] = mon


def teams_with_two_or_more(team_list, key):
    counts = Counter()
    for team in team_list:
        seen = Counter()
        for mon in team:
            for value in key(mon):
                seen[value] += 1
        for value, n in seen.items():
            if n >= 2:
                counts[value] += 1
    return counts


def report(title, key, min_expected=500, top=15):
    real = teams_with_two_or_more(teams, key)
    fake = teams_with_two_or_more(shuffled, key)
    rows = [(v, real.get(v, 0), fake[v]) for v in fake if fake[v] >= min_expected]
    rows.sort(key=lambda r: r[1] / r[2])
    print(f"\n{title}: teams with 2+ users (real vs shuffled), lowest ratio first")
    for value, r, f in rows[:top]:
        print(f"  {value:16} real {r:7,}  shuffled {f:7,}  ratio {r / f:.2f}")


report("Moves", lambda mon: mon["moves"])
report("Items", lambda mon: [mon["item"]])
report("Tera types", lambda mon: [mon["tera"]])
report("Roles", lambda mon: [mon["role"]])
