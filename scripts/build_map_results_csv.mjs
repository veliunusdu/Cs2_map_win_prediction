import fs from "node:fs";
import path from "node:path";
import HLTV from "hltv";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (v) => {
  const s = String(v ?? "");
  // basit CSV escape
  if (s.includes(",") || s.includes('"') || s.includes("\n")) return `"${s.replace(/"/g, '""')}"`;
  return s;
};

const START_DATE = process.argv[2] ?? "2024-10-01";
const END_DATE = process.argv[3] ?? "2024-10-31";

fs.mkdirSync("data/raw/hltv/matches", { recursive: true });
fs.mkdirSync("data/processed", { recursive: true });

const results = await HLTV.getResults({
  startDate: START_DATE,
  endDate: END_DATE,
  delayBetweenPageRequests: 1200,
});

console.log(`Fetched results: ${results.length} matches`);

const outPath = "data/processed/map_results_raw.csv";
const header = [
  "match_id",
  "match_date",
  "event_name",
  "best_of",
  "map_name",
  "team_a",
  "team_b",
  "score_a",
  "score_b",
  "team_a_win",
].join(",");

fs.writeFileSync(outPath, header + "\n");

for (const r of results) {
  const matchId = r.id;
  const cacheFile = path.join("data/raw/hltv/matches", `${matchId}.json`);

  let match;
  try {
    if (fs.existsSync(cacheFile)) {
      match = JSON.parse(fs.readFileSync(cacheFile, "utf-8"));
    } else {
      match = await HLTV.getMatch({ id: matchId }); // 1 request :contentReference[oaicite:7]{index=7}
      fs.writeFileSync(cacheFile, JSON.stringify(match, null, 2));
      await sleep(900);
    }
  } catch (e) {
    console.log("skip match (error):", matchId, e?.message ?? e);
    await sleep(2000);
    continue;
  }

  const teamA = match.team1?.name ?? r.team1?.name ?? "";
  const teamB = match.team2?.name ?? r.team2?.name ?? "";
  const eventName = match.event?.name ?? r.event?.name ?? "";
  const matchDate = match.date ?? r.date ?? "";
  const bestOf = match.format ?? match.bestOf ?? r.bestOf ?? "";

  const maps = match.maps ?? [];
  for (const m of maps) {
    // Bu alan isimleri HLTV output’una göre değişebilir; pilot çıktına göre düzeltirsin
    const mapName = m.name ?? m.map ?? "";
    const scoreA = m.result?.team1 ?? m.team1Rounds ?? m.team1 ?? "";
    const scoreB = m.result?.team2 ?? m.team2Rounds ?? m.team2 ?? "";

    // winner: bazen "team1/team2", bazen id, bazen boolean olur → pilot’a göre fixle
    let teamAWin = "";
    if (typeof m.winner === "string") teamAWin = m.winner === "team1" ? 1 : (m.winner === "team2" ? 0 : "");
    if (typeof m.team1Won === "boolean") teamAWin = m.team1Won ? 1 : 0;

    const row = [
      matchId,
      matchDate,
      eventName,
      bestOf,
      mapName,
      teamA,
      teamB,
      scoreA,
      scoreB,
      teamAWin,
    ].map(esc).join(",");

    fs.appendFileSync(outPath, row + "\n");
  }
}

console.log("done ->", outPath);
