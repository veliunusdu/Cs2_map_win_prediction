import { chromium } from "playwright";
import fs from "fs";
import path from "path";

const LINKS_PATH = path.resolve("data/raw/hltv/match_links.json");
const OUT_DIR = path.resolve("data/raw/hltv/matches");

const LIMIT = Number(process.env.LIMIT || 100);          // test: 100
const CONCURRENCY = Number(process.env.CONCURRENCY || 3);// 2-4 arası iyi
const MIN_DELAY_MS = Number(process.env.MIN_DELAY_MS || 1200);
const MAX_DELAY_MS = Number(process.env.MAX_DELAY_MS || 2800);

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}
function rand(min, max) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}
function ensureDir(p) {
  fs.mkdirSync(p, { recursive: true });
}

function safeFileName(id) {
  return `${id}.json`;
}

async function scrapeMatch(page, match) {
  const outPath = path.join(OUT_DIR, safeFileName(match.id));
  if (fs.existsSync(outPath)) return { id: match.id, status: "skip" };

  await page.goto(match.url, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForTimeout(rand(800, 1600));

  // Ham HTML + innerText kaydet (flatten sırasında lazım olur)
  const payload = await page.evaluate(() => {
    return {
      url: location.href,
      fetchedAt: new Date().toISOString(),
      html: document.documentElement.outerHTML,
      text: document.body?.innerText || "",
    };
  });

  fs.writeFileSync(outPath, JSON.stringify({ id: match.id, ...payload }, null, 2));
  return { id: match.id, status: "ok" };
}

async function worker(browser, jobs, workerId) {
  const page = await browser.newPage({
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36",
  });

  let ok = 0, skip = 0, fail = 0;

  while (true) {
    const match = jobs.shift();
    if (!match) break;

    try {
      const res = await scrapeMatch(page, match);
      if (res.status === "ok") ok++;
      else skip++;

      // rate-limit friendly
      await sleep(rand(MIN_DELAY_MS, MAX_DELAY_MS));
      console.log(`🧵 W${workerId} ${res.status.toUpperCase()} ${match.id}`);
    } catch (e) {
      fail++;
      console.log(`🧵 W${workerId} FAIL ${match.id} :: ${e.message}`);
      await sleep(rand(3000, 7000));
    }
  }

  await page.close();
  return { ok, skip, fail };
}

async function main() {
  ensureDir(OUT_DIR);

  if (!fs.existsSync(LINKS_PATH)) {
    console.error("❌ match_links.json bulunamadı:", LINKS_PATH);
    process.exit(1);
  }

  const links = JSON.parse(fs.readFileSync(LINKS_PATH, "utf-8"))
    .filter(x => x && x.id && x.url);

  const target = links.slice(0, LIMIT);
  const jobs = [...target]; // mutable queue

  console.log(`🚀 Bulk fetch başlıyor | limit=${LIMIT} | concurrency=${CONCURRENCY}`);
  console.log(`📥 Input links: ${links.length} | Target: ${target.length}`);
  console.log(`📦 Output dir: ${OUT_DIR}`);

  const browser = await chromium.launch({ headless: true });

  const workers = [];
  for (let i = 0; i < CONCURRENCY; i++) {
    workers.push(worker(browser, jobs, i + 1));
  }

  const results = await Promise.all(workers);
  await browser.close();

  const summary = results.reduce(
    (acc, r) => ({
      ok: acc.ok + r.ok,
      skip: acc.skip + r.skip,
      fail: acc.fail + r.fail,
    }),
    { ok: 0, skip: 0, fail: 0 }
  );

  console.log("✅ Summary:", summary);
  console.log("🏁 Done.");
}

main();
