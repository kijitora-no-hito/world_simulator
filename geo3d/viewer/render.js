// カメラの道筋を、連番の画像にする。ふつうは render.py から呼ぶ(render.py が道筋を計算して、仕事の内容を JSON で渡す)。
//   node render.js job.json
// job.json: { url, width, height, out_dir, settle, timeout_s, frames: [{ index, lon, lat, alt, range, heading, pitch }, ...] }
// 1 枚ごとにカメラを置き、読み込みが終わって絵が落ち着くのを待ってから撮る(実時間では動かさない)。
const fs = require("fs");
const path = require("path");
const puppeteer = require("puppeteer-core");

const CHROME = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome", "/usr/bin/chromium"];

(async () => {
  const job = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const exe = process.env.CHROME_PATH || CHROME.find((p) => fs.existsSync(p));
  if (!exe) throw new Error("Chrome か Edge が見つからない(CHROME_PATH で場所を指定する)");
  fs.mkdirSync(job.out_dir, { recursive: true });
  const browser = await puppeteer.launch({
    executablePath: exe, headless: true, protocolTimeout: 0,
    args: ["--use-angle=d3d11", "--ignore-gpu-blocklist", "--enable-webgl", `--window-size=${job.width},${job.height}`, "--hide-scrollbars"],
  });
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: job.width, height: job.height });
    page.on("pageerror", (e) => console.error("ページのエラー:", e.message));
    await page.goto(job.url, { waitUntil: "domcontentloaded" });
    const wait = { timeout: job.timeout_s * 1000, polling: 50 };
    await page.waitForFunction("typeof window.setView === 'function' || window.__error", wait);
    const t0 = Date.now();
    for (const f of job.frames) {
      await page.evaluate((v) => window.setView(v), f);
      await page.waitForFunction("window.__ready === true || window.__error", wait);
      const err = await page.evaluate("window.__error || ''");
      if (err) throw new Error(err);
      await page.screenshot({ path: path.join(job.out_dir, `frame_${String(f.index).padStart(5, "0")}.png`) });
      console.log(`frame ${f.index}  ${((Date.now() - t0) / 1000).toFixed(1)} s`);
    }
  } finally {
    await browser.close();
  }
})().catch((e) => { console.error(e.message); process.exit(1); });
