import { mkdir } from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";

const runtimePlaywrightPackage =
  "C:/Users/Hunter/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/.pnpm/playwright@1.61.0/node_modules/playwright";
const require = createRequire(`${runtimePlaywrightPackage}/`);
const { chromium } = require("playwright");

const outDir = path.resolve("tmp_frontend_screenshots");
const baseUrl = process.argv[2] ?? "http://127.0.0.1:8000";
await mkdir(outDir, { recursive: true });

const browser = await chromium.launch({
  executablePath:
    "C:/Users/Hunter/AppData/Local/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-win64/chrome-headless-shell.exe",
});
const page = await browser.newPage({
  viewport: { width: 1440, height: 1100 },
  deviceScaleFactor: 1,
});

await page.goto(baseUrl, { waitUntil: "networkidle" });

const modules = ["首页", "实时推理", "训练日志", "历史回看", "专家评审", "评分汇总"];
for (const moduleName of modules) {
  await page.getByRole("button", { name: moduleName }).click();
  await page.waitForTimeout(650);
  await page.waitForFunction(() =>
    Array.from(document.images).every((image) => image.complete && image.naturalWidth > 0),
  );
  const file = path.join(outDir, `${moduleName}.png`);
  await page.screenshot({ path: file, fullPage: true });
  console.log(`${moduleName}\t${file}`);
}

await browser.close();
