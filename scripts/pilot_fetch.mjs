import { chromium } from 'playwright';

console.log("--- SCRIPT BASLATILDI ---");

async function start() {
    console.log("🚀 Tarayici aciliyor, lütfen bekleyin...");
    try {
        const browser = await chromium.launch({ headless: false });
        const page = await browser.newPage();
        
        console.log("🌐 HLTV sayfasina gidiliyor...");
        await page.goto('https://www.hltv.org/results', { timeout: 60000 });
        
        const title = await page.title();
        console.log("✅ Sayfa Basligi:", title);
        
        console.log("👋 Islem tamamlandi, tarayici kapatiliyor.");
        await browser.close();
    } catch (err) {
        console.error("❌ Bir hata olustu:", err.message);
    }
}

// Fonksiyonu acikca cagirmak sart
start().then(() => console.log("--- SCRIPT BITTI ---"));