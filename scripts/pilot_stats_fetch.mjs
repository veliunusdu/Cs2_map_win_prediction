import * as hltvPkg from "hltv";
const HLTV = hltvPkg.HLTV ?? hltvPkg.default ?? hltvPkg;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  console.log("pilot_stats: started ✅");

  // küçük aralık = az sayfa = az request
  const START_DATE = "2024-10-24";
  const END_DATE   = "2024-10-25";

  const matches = await HLTV.getMatchesStats({
    startDate: START_DATE,
    endDate: END_DATE,
    delayBetweenPageRequests: 1500, // Cloudflare throttling azaltmak için :contentReference[oaicite:1]{index=1}
  });

  console.log("matchesStats count:", matches.length);
  if (!matches.length) {
    console.log("No matches found (or blocked). Try a different date range.");
    return;
  }

  console.log("sample match keys:", Object.keys(matches[0]));
  console.log("sample match:", matches[0]);

  const sample = matches.slice(0, 3);

  for (const m of sample) {
    console.log("\n--- match id:", m.id);
    const ms = await HLTV.getMatchStats({ id: m.id }); // 1 request :contentReference[oaicite:2]{index=2}

    console.log("teams:", ms.team1?.name, "vs", ms.team2?.name);
    console.log("event:", ms.event?.name);
    console.log("date:", ms.date);
    console.log("format/bestOf:", ms.format ?? ms.bestOf);

    // bizim için altın kısım:
    console.log("maps:", ms.maps);

    await sleep(900);
  }
}

main().catch((e) => {
  console.error("pilot_stats: error ❌", e?.message ?? e);
  process.exit(1);
});
