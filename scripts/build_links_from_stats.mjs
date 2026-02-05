import fs from "fs";
import path from "path";

const IN_FILE = path.resolve("data/raw/hltv/matches_stats_20251101_20260204.json");
const OUT_DIR = path.resolve("data/raw/hltv");
const OUT_FILE = path.join(OUT_DIR, "match_links.json");

fs.mkdirSync(OUT_DIR, { recursive: true });

const arr = JSON.parse(fs.readFileSync(IN_FILE, "utf-8"));
console.log("loaded:", Array.isArray(arr), "len=", arr.length);

function pickId(o) {
  return (
    o.match_id ??
    o.matchId ??
    o.id ??
    o.matchID ??
    o.match ??
    null
  );
}

function pickUrl(o, id) {
  return (
    o.url ??
    o.matchUrl ??
    o.link ??
    (id ? `https://www.hltv.org/matches/${id}/-` : null)
  );
}

const out = [];
const seen = new Set();

for (const o of arr) {
  const id = String(pickId(o) ?? "").trim();
  if (!id || !/^\d+$/.test(id)) continue;

  const url = pickUrl(o, id);
  if (!url) continue;

  if (!seen.has(id)) {
    seen.add(id);
    out.push({ id, url });
  }
}

fs.writeFileSync(OUT_FILE, JSON.stringify(out, null, 2), "utf-8");
console.log("✅ wrote", OUT_FILE, "count=", out.length);
