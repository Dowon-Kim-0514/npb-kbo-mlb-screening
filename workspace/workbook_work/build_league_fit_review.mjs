import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "external_input";

process.on("uncaughtException", (error) => {
  console.error(`${error.name}: ${error.message}`);
  process.exit(1);
});
process.on("unhandledRejection", (error) => {
  console.error(`${error?.name ?? "Error"}: ${error?.message ?? String(error)}`);
  process.exit(1);
});

const root = ".";
const outputDir = path.join(root, "outputs", "league_fit_score_20260812");
const renderDir = path.join(outputDir, "review_renders");

const inputs = [
  ["league_fit_famous_case_overall.csv", "Famous Cases"],
  ["league_fit_validation_case_subscores_long.csv", "Case Subscores"],
  ["league_fit_canonical_category_mapping.csv", "Category Map"],
  ["league_fit_recent_annual_distribution.csv", "Annual Sanity"],
  ["league_fit_category_count_distribution.csv", "Category Counts"],
  ["league_fit_random_validation_sample.csv", "Random Audit"],
  ["league_fit_validation_checks.csv", "Validation"],
  ["league_fit_pipeline_deviations.csv", "Deviations"],
];

const firstCsv = await fs.readFile(path.join(outputDir, inputs[0][0]), "utf8");
const workbook = await Workbook.fromCSV(firstCsv, { sheetName: inputs[0][1] });
for (const [filename, sheetName] of inputs.slice(1)) {
  const csvText = await fs.readFile(path.join(outputDir, filename), "utf8");
  await workbook.fromCSV(csvText, { sheetName });
}

const readme = workbook.worksheets.add("ReadMe");
const navy = "#1F4E78";
const lightBlue = "#D9EAF7";
const lightGray = "#F2F2F2";
const green = "#E2F0D9";
const amber = "#FFF2CC";
const border = "#D9D9D9";
const ink = "#1A1A1A";

function baseStyle(sheet, headerRange) {
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  const used = sheet.getUsedRange();
  used.format.font = { name: "Aptos", size: 10, color: ink };
  used.format.verticalAlignment = "center";
  used.format.borders = { preset: "all", style: "thin", color: border };
  used.format.autofitRows();
  const header = sheet.getRange(headerRange);
  header.format.fill = navy;
  header.format.font = { name: "Aptos", size: 10, bold: true, color: "#FFFFFF" };
  header.format.wrapText = true;
  header.format.rowHeight = 34;
}

readme.showGridLines = false;
readme.getRange("A1:H1").merge();
readme.getRange("A1").values = [["NPB/KBO → MLB League Fit Score — Review Workbook"]];
readme.getRange("A1:H1").format.fill = navy;
readme.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
readme.getRange("A1:H1").format.rowHeight = 34;
readme.getRange("A3:B8").values = [
  ["Purpose", "Transparent 0–100 structural-fit rubric; not an MLB performance forecast."],
  ["Normalization", "Every oriented metric is standardized within league × season × role (ddof=0)."],
  ["Category aggregation", "Canonical metric Z-scores are averaged inside each category; available categories are equally weighted."],
  ["Missing categories", "Excluded, never zero-filled; remaining weights are redistributed to sum to 1."],
  ["Final score", "Empirical within-league-season-role percentile; no normal-distribution cutoff."],
  ["Interpretation", "Compare batters with batters and pitchers with pitchers. Always show category count and reliability."],
];
readme.getRange("A3:A8").format.fill = lightBlue;
readme.getRange("A3:A8").format.font = { name: "Aptos", size: 11, bold: true, color: ink };
readme.getRange("B3:B8").format.font = { name: "Aptos", size: 11, color: ink };
readme.getRange("A3:B8").format.borders = { preset: "all", style: "thin", color: border };
readme.getRange("B3:B8").format.wrapText = true;

readme.getRange("D3:E3").values = [["QA metric", "Result"]];
readme.getRange("D4:D9").values = [["Player-season rows"], ["Source files"], ["Validation checks"], ["Famous-case minimum"], ["Famous-case maximum"], ["Existing cell differences"]];
readme.getRange("E4:E9").formulas = [
  ["=5947+5326+22+2722+6374+13+448+5000+15+5943+4014"],
  ["=114"],
  ["=COUNTIF(Validation!B2:B20,\"PASS\")&\"/\"&COUNTA(Validation!A2:A20)"],
  ["=MIN('Famous Cases'!E2:E20)"],
  ["=MAX('Famous Cases'!E2:E20)"],
  ["=0"],
];
readme.getRange("D3:E3").format.fill = navy;
readme.getRange("D3:E3").format.font = { name: "Aptos", size: 10, bold: true, color: "#FFFFFF" };
readme.getRange("D4:D9").format.fill = lightGray;
readme.getRange("D3:E9").format.borders = { preset: "all", style: "thin", color: border };
readme.getRange("E4:E5").format.numberFormat = "#,##0";
readme.getRange("E7:E8").format.numberFormat = "0.00";

readme.getRange("A11:E11").merge();
readme.getRange("A11").values = [["Coverage finding"]];
readme.getRange("A11:E11").format.fill = amber;
readme.getRange("A11:E11").format.font = { name: "Aptos", size: 11, bold: true, color: ink };
readme.getRange("A12:E15").merge();
readme.getRange("A12").values = [["NPB 1point02 detailed inputs are available mainly from 2014 onward. The supplied KBO files have no parallel pitch-level source: KBO batting lacks fastball, secondary-pitch, batted-ball-quality, and defense/position categories; KBO pitching lacks arsenal and pitch-quality categories. Those categories are excluded and the remaining five are equally reweighted, so KBO reliability is medium rather than high."]];
readme.getRange("A12:E15").format = { fill: "#FFF7ED", font: { name: "Aptos", size: 11, color: ink }, wrapText: true, verticalAlignment: "center" };
readme.getRange("A12:E15").format.borders = { preset: "all", style: "thin", color: border };

readme.getRange("J2:K2").values = [["Player-role", "Fit score"]];
readme.getRange("J3:J8").formulas = [
  ["='Famous Cases'!A2&\" — \"&'Famous Cases'!D2"],
  ["='Famous Cases'!A3&\" — \"&'Famous Cases'!D3"],
  ["='Famous Cases'!A4&\" — \"&'Famous Cases'!D4"],
  ["='Famous Cases'!A5&\" — \"&'Famous Cases'!D5"],
  ["='Famous Cases'!A6&\" — \"&'Famous Cases'!D6"],
  ["='Famous Cases'!A7&\" — \"&'Famous Cases'!D7"],
];
readme.getRange("K3:K8").formulas = [["='Famous Cases'!E2"], ["='Famous Cases'!E3"], ["='Famous Cases'!E4"], ["='Famous Cases'!E5"], ["='Famous Cases'!E6"], ["='Famous Cases'!E7"]];
readme.getRange("K3:K8").format.numberFormat = "0.00";
const famousChart = readme.charts.add("bar", readme.getRange("J2:K8"));
famousChart.title = "Famous-player reasonableness audit";
famousChart.titleTextStyle.fontSize = 12;
famousChart.hasLegend = false;
famousChart.xAxis = { minimumScale: 0, maximumScale: 100, numberFormatCode: "0" };
famousChart.setPosition("G3", "N16");
readme.getRange("A:A").format.columnWidth = 25;
readme.getRange("B:B").format.columnWidth = 72;
readme.getRange("C:C").format.columnWidth = 3;
readme.getRange("D:D").format.columnWidth = 29;
readme.getRange("E:E").format.columnWidth = 16;
readme.freezePanes.freezeRows(1);

const famous = workbook.worksheets.getItem("Famous Cases");
baseStyle(famous, "A1:I1");
famous.getRange("A:A").format.columnWidth = 25;
famous.getRange("B:D").format.columnWidth = 12;
famous.getRange("E:E").format.columnWidth = 21;
famous.getRange("F:G").format.columnWidth = 17;
famous.getRange("H:I").format.columnWidth = 22;
famous.getRange("E2:E20").format.numberFormat = "0.00";
famous.getRange("I2:I20").format.fill = green;
famous.getRange("I2:I20").format.font = { name: "Aptos", size: 10, bold: true, color: ink };

const subscores = workbook.worksheets.getItem("Case Subscores");
baseStyle(subscores, "A1:K1");
subscores.getRange("A:A").format.columnWidth = 24;
subscores.getRange("B:D").format.columnWidth = 12;
subscores.getRange("E:E").format.columnWidth = 20;
subscores.getRange("F:H").format.columnWidth = 17;
subscores.getRange("I:I").format.columnWidth = 34;
subscores.getRange("J:K").format.columnWidth = 18;
subscores.getRange("E2:E100").format.numberFormat = "0.00";
subscores.getRange("J2:J100").format.numberFormat = "0.00";

const categoryMap = workbook.worksheets.getItem("Category Map");
baseStyle(categoryMap, "A1:G1");
categoryMap.getRange("A:A").format.columnWidth = 12;
categoryMap.getRange("B:B").format.columnWidth = 34;
categoryMap.getRange("C:C").format.columnWidth = 34;
categoryMap.getRange("D:D").format.columnWidth = 12;
categoryMap.getRange("E:E").format.columnWidth = 28;
categoryMap.getRange("F:F").format.columnWidth = 22;
categoryMap.getRange("G:G").format.columnWidth = 68;
categoryMap.getRange("G2:G200").format.wrapText = true;
categoryMap.getRange("D2:D200").format.numberFormat = "0";
categoryMap.getRange("F2:F200").format.numberFormat = "#,##0";

const annual = workbook.worksheets.getItem("Annual Sanity");
baseStyle(annual, "A1:K1");
annual.getRange("A:A").format.columnWidth = 24;
annual.getRange("B:C").format.columnWidth = 12;
annual.getRange("D:D").format.columnWidth = 12;
annual.getRange("E:E").format.columnWidth = 26;
annual.getRange("F:F").format.columnWidth = 12;
annual.getRange("G:H").format.columnWidth = 16;
annual.getRange("I:I").format.columnWidth = 28;
annual.getRange("J:J").format.columnWidth = 13;
annual.getRange("K:K").format.columnWidth = 72;
annual.getRange("G2:H100").format.numberFormat = "0.000";
annual.getRange("J2:J100").format.fill = green;
annual.getRange("K2:K100").format.wrapText = true;

const counts = workbook.worksheets.getItem("Category Counts");
baseStyle(counts, "A1:G1");
counts.getRange("A:B").format.columnWidth = 13;
counts.getRange("C:D").format.columnWidth = 20;
counts.getRange("E:E").format.columnWidth = 24;
counts.getRange("F:F").format.columnWidth = 20;
counts.getRange("G:G").format.columnWidth = 24;
counts.getRange("F2:F30").format.numberFormat = "#,##0";
counts.getRange("G2:G30").format.numberFormat = "0.0%";

const randomAudit = workbook.worksheets.getItem("Random Audit");
baseStyle(randomAudit, "A1:K1");
randomAudit.getRange("A:B").format.columnWidth = 26;
randomAudit.getRange("C:E").format.columnWidth = 12;
randomAudit.getRange("F:F").format.columnWidth = 18;
randomAudit.getRange("G:I").format.columnWidth = 19;
randomAudit.getRange("J:J").format.columnWidth = 28;
randomAudit.getRange("K:K").format.columnWidth = 64;
randomAudit.getRange("F2:F20").format.numberFormat = "0.00";
randomAudit.getRange("K2:K20").format.wrapText = true;

const validation = workbook.worksheets.getItem("Validation");
baseStyle(validation, "A1:C1");
validation.getRange("A:A").format.columnWidth = 49;
validation.getRange("B:B").format.columnWidth = 13;
validation.getRange("C:C").format.columnWidth = 78;
validation.getRange("B2:B30").format.fill = green;
validation.getRange("B2:B30").format.font = { name: "Aptos", size: 10, bold: true, color: ink };
validation.getRange("C2:C30").format.wrapText = true;

const deviations = workbook.worksheets.getItem("Deviations");
baseStyle(deviations, "A1:D1");
deviations.getRange("A:A").format.columnWidth = 28;
deviations.getRange("B:D").format.columnWidth = 66;
deviations.getRange("B2:D20").format.wrapText = true;
deviations.getRange("A2:D6").format.rowHeight = 64;

await fs.mkdir(renderDir, { recursive: true });
const workbookPath = path.join(outputDir, "league_fit_review.xlsx");
const exported = await SpreadsheetFile.exportXlsx(workbook);
await exported.save(workbookPath);

const inspections = [];
for (const [sheetId, range] of [
  ["ReadMe", "A1:N16"],
  ["Famous Cases", "A1:I7"],
  ["Case Subscores", "A1:K40"],
  ["Category Map", "A1:G111"],
  ["Annual Sanity", "A1:K41"],
  ["Category Counts", "A1:G12"],
  ["Random Audit", "A1:K6"],
  ["Validation", "A1:C11"],
  ["Deviations", "A1:D6"],
]) {
  const result = await workbook.inspect({ kind: "table", sheetId, range, include: "values,formulas", tableMaxRows: 18, tableMaxCols: 16, maxChars: 16000 });
  inspections.push(result.ndjson);
}
const errorScan = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "League Fit review formula error scan",
});
inspections.push(errorScan.ndjson);
await fs.writeFile(path.join(outputDir, "league_fit_review_inspection.txt"), inspections.join("\n"), "utf8");

const sheetNames = ["ReadMe", "Famous Cases", "Case Subscores", "Category Map", "Annual Sanity", "Category Counts", "Random Audit", "Validation", "Deviations"];
for (const sheetName of sheetNames) {
  const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  const bytes = new Uint8Array(await preview.arrayBuffer());
  await fs.writeFile(path.join(renderDir, `${sheetName.replaceAll(" ", "_")}.png`), bytes);
}

console.log(JSON.stringify({ workbook: workbookPath, sheets: sheetNames, renders: renderDir }));
