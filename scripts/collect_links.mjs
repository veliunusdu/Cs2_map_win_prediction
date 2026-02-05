@'
import { chromium } from "playwright";
import fs from "fs";
import path from "path";

const OUT_DIR = path.resolve("data/raw/hltv");
fs.mkdirSync(OUT_DIR, { recursive: true });

const OUT_FILE = path.join(OUT_DIR, "match_links.json");
const DEBUG_HTML = path.join(OUT_DIR, "results_debug.html");
const DEBUG_TXT  = path.join(OUT_DIR, "results_debug.txt");

console.log("🚀 collecting links...");
console.log("OUT_FILE =", OUT_FILE);

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage();

await page.goto("https://www.hltv.org/results", { waitUntil: "networkidle" });
await page.waitForTimeout(3000);

// DEBUG: sayfada ne var?
const title = await page.title();
const url = page.url();
const html = await page.content();
const text = await page.evaluate(() => document.body?.innerText || "");

fs.writeFileSync(DEBUG_HTML, html, "utf-8");
fs.writeFileSync(DEBUG_TXT, text, "utf-8");

console.log("🧾 title =", title);
console.log("🔗 url   =", url);
console.log("📄 html bytes =", Buffer.byteLength(html, "utf8"));
console.log("📝 text sample =", text.slice(0, 200).replace(/\s+/g, " "));

// Daha geniş selector denemeleri
const links = await page.evaluate(() => {
  const candidates = [
    ...document.querySelectorAll('a[href^="/matches/"]'),
    ...document.querySelectorAll('a[href*="/matches/"]'),
    ...document.querySelectorAll('a.a-reset[href*="/matches/"]'),
    ...document.querySelectorAll('a[href*="hltv.org/matches/"]'),
  ];

  const out = candidates.map(a => {
    const href = a.getAttribute("href") || "";
    const abs = href.startsWith("http") ? href : new URL(href, location.origin).toString();
    const parts = abs.split("/");
    const idx = parts.indexOf("matches");
    const id = idx !== -1 ? parts[idx + 1] : null;
    return { id, url: abs };
  }).filter(x => x.id && x.url);

  const seen = new Set();
  const uniq = [];
  for (const x of out) {
    if (!seen.has(x.id)) { seen.add(x.id); uniq.push(x); }
  }
  return uniq;
});

fs.writeFileSync(OUT_FILE, JSON.stringify(links.slice(0, 1000), null, 2), "utf-8");
console.log("✅ saved =", Math.min(1000, links.length));

await browser.close();
console.log("🧪 debug saved:", DEBUG_HTML, "and", DEBUG_TXT);
'@ | Set-Content -Encoding UTF8 scripts\collect_links.mjs
