import fs from "node:fs";
import path from "node:path";
import * as hltvPkg from "hltv";
const HLTV = hltvPkg.HLTV ?? hltvPkg.default ?? hltvPkg;

const START_DATE = "2025-11-01";
const END_DATE = "2026-02-04";

try {
  console.log(`Fetching match stats ${START_DATE} -> ${END_DATE} ...`);
  const stats = await HLTV.getMatchesStats({
    startDate: START_DATE,
    endDate: END_DATE,
    delayBetweenPageRequests: 1000,
  });

  const outDir = path.join("data", "raw", "hltv");
  fs.mkdirSync(outDir, { recursive: true });
  const outPath = path.join(
    outDir,
    `matches_stats_${START_DATE.replace(/-/g, "")}_${END_DATE.replace(/-/g, "")}.json`
  );

  fs.writeFileSync(outPath, JSON.stringify(stats, null, 2), "utf-8");
  console.log("Fetched", stats.length, "match stats; written to", outPath);
} catch (err) {
  console.error("Error fetching match stats:", err);
  process.exit(1);
}
