// How fast does the local Showdown simulator play gen9 random battles?
// Usage: node bench.js [battles] [workers]
const {fork} = require('child_process');
const {BattleStream, getPlayerStreams} = require('../pokemon-showdown/dist/sim');
const {RandomPlayerAI} = require('../pokemon-showdown/dist/sim/tools/random-player-ai');

async function playOne() {
	const streams = getPlayerStreams(new BattleStream());
	void new RandomPlayerAI(streams.p1).start();
	void new RandomPlayerAI(streams.p2).start();
	void streams.omniscient.write(
		'>start {"formatid":"gen9randombattle"}\n>player p1 {"name":"A"}\n>player p2 {"name":"B"}'
	);
	let turns = 0;
	for await (const chunk of streams.omniscient) {
		for (const line of chunk.split('\n')) {
			if (line.startsWith('|turn|')) turns = Number(line.slice(6));
		}
	}
	return turns;
}

async function playMany(battles) {
	let turns = 0;
	for (let i = 0; i < battles; i++) turns += await playOne();
	return turns;
}

async function main() {
	const battles = Number(process.argv[2] || 200);
	const workers = Number(process.argv[3] || 1);
	const start = Date.now();
	let turns = 0;
	if (workers === 1) {
		turns = await playMany(battles);
	} else {
		// one child process per worker, each plays its share of the battles
		const jobs = [];
		for (let w = 0; w < workers; w++) {
			jobs.push(new Promise(resolve => {
				const child = fork(__filename, [String(Math.ceil(battles / workers)), 'child']);
				child.on('message', resolve);
			}));
		}
		turns = (await Promise.all(jobs)).reduce((a, b) => a + b, 0);
	}
	const seconds = (Date.now() - start) / 1000;
	const played = workers === 1 ? battles : Math.ceil(battles / workers) * workers;
	console.log(`${played} battles, ${workers} worker(s): ${seconds.toFixed(1)} s, ` +
		`${(played / seconds).toFixed(1)} battles/s, ${(turns / seconds).toFixed(0)} turns/s, ` +
		`${(turns / played).toFixed(1)} turns/battle`);
}

if (process.argv[3] === 'child') {
	playMany(Number(process.argv[2])).then(turns => { process.send(turns); process.exit(0); });
} else {
	main();
}
