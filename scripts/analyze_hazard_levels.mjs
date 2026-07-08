import fs from "node:fs";

const summaryPath = process.argv[2];
if (!summaryPath) {
  throw new Error("Usage: node scripts/analyze_hazard_levels.mjs <summary.json>");
}

const loaded = JSON.parse(fs.readFileSync(summaryPath, "utf8"));
const records = Array.isArray(loaded) ? loaded : loaded.records || loaded.items || [];
const riskyPatterns = [/no[_ -]?helmet/i, /no[_ -]?vest/i, /no[_ -]?glove/i, /none/i, /without/i];

function score(classCounts) {
  let total = 0;
  let risky = 0;
  for (const [label, raw] of Object.entries(classCounts || {})) {
    const count = Number(raw) || 0;
    total += count;
    if (riskyPatterns.some((pattern) => pattern.test(label))) risky += count;
  }
  return total <= 0 ? 0 : Math.min(100, Math.round(risky * 28 + total * 4));
}

function level(value) {
  if (value >= 70) return "高危";
  if (value >= 40) return "中危";
  if (value > 0) return "低危";
  return "待评估";
}

const rows = records.map((record, index) => {
  const value = score(record.class_counts);
  return { index: index + 1, value, level: level(value) };
});

console.log(rows.map((row) => `${row.index}:${row.level}(${row.value})`).join(" "));
console.log(
  JSON.stringify(
    rows.reduce((acc, row) => {
      acc[row.level] = (acc[row.level] || 0) + 1;
      return acc;
    }, {}),
    null,
    2,
  ),
);
