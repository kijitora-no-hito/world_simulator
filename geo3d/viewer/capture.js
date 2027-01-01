// 画面を 1 枚の画像にする(読み込みが終わるのを待ってから撮る)。serve.py を起動しておく。
//   node capture.js "http://127.0.0.1:8137/?lon=139.7671&lat=35.6812&range=2500&ui=0" out.png [幅 高さ]
const fs = require("fs");
const puppeteer = require("puppeteer-core");

const CHROME = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome", "/usr/bin/chromium"];

(async () => {
  const [url, out, w = "1920", h = "1080"] = process.argv.slice(2);
  if (!url || !out) throw new Error("使い方: node capture.js <URL> <出力.png> [幅 高さ]");
  const exe = process.env.CHROME_PATH || CHROME.find((p) => fs.existsSync(p));
  if (!exe) throw new Error("Chrome か Edge が見つからない(CHROME_PATH で場所を指定する)");
  const browser = await puppeteer.launch({
    executablePath: exe, headless: true, protocolTimeout: 0,
    args: ["--use-angle=d3d11", "--ignore-gpu-blocklist", "--enable-webgl", `--window-size=${w},${h}`, "--hide-scrollbars"],
  });
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: Number(w), height: Number(h) });
    page.on("pageerror", (e) => console.error("ページのエラー:", e.message));
    const t0 = Date.now();
    await page.goto(url, { waitUntil: "domcontentloaded" });
    await page.waitForFunction("window.__ready === true || window.__error", { timeout: Number(process.env.CAPTURE_TIMEOUT_S || 600) * 1000, polling: 500 });
    const err = await page.evaluate("window.__error || ''");
    if (err) throw new Error(err);
    await page.screenshot({ path: out });
    const gpu = await page.evaluate(() => {
      const gl = document.createElement("canvas").getContext("webgl2");
      const ext = gl && gl.getExtension("WEBGL_debug_renderer_info");
      return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "不明";
    });
    console.log(`${out}  ${((Date.now() - t0) / 1000).toFixed(1)} 秒  描画: ${gpu}`);
  } finally {
    await browser.close();
  }
})().catch((e) => { console.error(e.message); process.exit(1); });
