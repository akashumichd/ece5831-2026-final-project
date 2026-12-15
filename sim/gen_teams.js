// Generate gen9 random battle teams with Showdown's own team generator.
// Each output line is one team: a JSON list of 6 sets.
// Usage: node gen_teams.js <count> <output.jsonl> [seed]
const fs = require('fs');
const {Teams} = require('../pokemon-showdown/dist/sim');

const count = Number(process.argv[2] || 1000);
const outPath = process.argv[3] || 'teams.jsonl';
const seed = Number(process.argv[4] || 1);

const generator = Teams.getGenerator('gen9randombattle', [seed, seed + 1, seed + 2, seed + 3]);
const out = fs.createWriteStream(outPath);
const start = Date.now();

for (let i = 0; i < count; i++) {
	const team = generator.getTeam().map(set => ({
		species: set.species,
		level: set.level,
		role: set.role,
		item: set.item,
		ability: set.ability,
		tera: set.teraType,
		moves: [...set.moves].sort(),
	}));
	out.write(JSON.stringify(team) + '\n');
}

out.end(() => {
	const seconds = (Date.now() - start) / 1000;
	console.log(`${count} teams in ${seconds.toFixed(1)} s (${(count / seconds).toFixed(0)} teams/s) -> ${outPath}`);
});
