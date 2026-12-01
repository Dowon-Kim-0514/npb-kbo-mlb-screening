import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "external_input";

const root = ".";
const out = path.join(root, "outputs", "Model_4(acquisition_opportunity_v4)");
const renderDir = path.join(out, "review_renders");
const imports = [
  ["top30_verification_v4.csv", "Top 30"],
  ["ranking_before_after_v4.csv", "Before After"],
  ["validation_checks_v4.csv", "Pipeline Checks"],
  ["independent_validation_v4.csv", "Independent Checks"],
  ["model_coefficients_v4.csv", "Model Coefficients"],
  ["league_adjustment_sensitivity_v4.csv", "League Sensitivity"],
];
const first = await fs.readFile(path.join(out, imports[0][0]), "utf8");
const workbook = await Workbook.fromCSV(first, { sheetName: imports[0][1] });
for (const [file, name] of imports.slice(1)) {
  await workbook.fromCSV(await fs.readFile(path.join(out, file), "utf8"), { sheetName: name });
}

const overview = workbook.worksheets.add("Overview");
overview.getRange("A1:F1").merge();
overview.getRange("A1").values = [["Acquisition Opportunity Model v4 — Review & Audit"]];
overview.getRange("A3:B15").values = [
  ["Release status", "PASS"],
  ["Candidate universe", 707],
  ["Ranking objective", "MLB acquisition opportunity, not domestic-player quality"],
  ["Opportunity score", "50% translated impact + 30% readiness + 20% conditional contract value"],
  ["Board gate", "Reliable first-team evidence + elite trait or top-decile historical move profile"],
  ["League strength", "NPB 1.00 reference; KBO 0.90 with sensitivity audit"],
  ["Contract display", "P35–P65 decision band; P10–P90 retained as model-risk context"],
  ["Contract scope", "Conditional-on-signing, 3-year-equivalent guarantee, 2025 USD; posting fee excluded"],
  ["FA context", "Experience-year proxy only; registered service not yet verified"],
  ["Farm conclusion", "No farm statistics mixed into first-team inputs; farm usage is a reliability flag"],
  ["Impact training", "22 hitters + 46 pitchers; trait component weight limited to 20% by OOF validation"],
  ["Contract training", "63 observed deals; OOF MAE $10.43M vs $12.18M prior comp method"],
  ["Key result", "Sato #1, Okamoto #2, Murakami #3; Shuto and Tatsumi on Watchlist"],
];
overview.getRange("D3:E7").values = [
  ["Calculated audit item", "Value"],
  ["Pipeline checks passed", null],
  ["Independent checks passed", null],
  ["Top-30 farm-primary rows", null],
  ["Top-30 decision-band average width", null],
];
overview.getRange("E4").formulas = [["=COUNTIF('Pipeline Checks'!B:B,\"PASS\")"]];
overview.getRange("E5").formulas = [["=COUNTIF('Independent Checks'!B:B,\"PASS\")"]];
overview.getRange("E6").formulas = [["=COUNTIF('Top 30'!K:K,TRUE)"]];
overview.getRange("E7").formulas = [["=AVERAGE('Top 30'!S2:S31)-AVERAGE('Top 30'!Q2:Q31)"]];

const navy = "#17243B", amber = "#D7A83E", pale = "#F5F1E6", green = "#DCEAD9", line = "#D6D8DC";
function styleSheet(sheet, widths = {}) {
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  const used = sheet.getUsedRange();
  used.format.font = { name: "Aptos", size: 9, color: "#20242A" };
  used.format.borders = { preset: "all", style: "thin", color: line };
  used.format.verticalAlignment = "center";
  used.format.autofitRows();
  const lastCol = used.getColumnCount();
  const header = sheet.getRangeByIndexes(0, 0, 1, lastCol);
  header.format.fill = navy;
  header.format.font = { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" };
  header.format.wrapText = true;
  header.format.rowHeight = 34;
  for (const [col, width] of Object.entries(widths)) sheet.getRange(`${col}:${col}`).format.columnWidth = width;
}
styleSheet(workbook.worksheets.getItem("Top 30"), { A: 10, B: 23, F: 22, M: 18, O: 16, Y: 38, Z: 42, AA: 42 });
styleSheet(workbook.worksheets.getItem("Before After"), { A: 18, B: 23, O: 18, R: 14, S: 38 });
styleSheet(workbook.worksheets.getItem("Pipeline Checks"), { A: 42, B: 12, C: 86 });
styleSheet(workbook.worksheets.getItem("Independent Checks"), { A: 42, B: 12, C: 86 });
styleSheet(workbook.worksheets.getItem("Model Coefficients"), { A: 24, B: 12, C: 32, D: 20, E: 20 });
styleSheet(workbook.worksheets.getItem("League Sensitivity"), { A: 14, B: 14, C: 22, D: 20 });
for (const name of ["Pipeline Checks", "Independent Checks"]) {
  const s = workbook.worksheets.getItem(name);
  s.getRange("B2:B100").format.fill = green;
  s.getRange("C2:C100").format.wrapText = true;
}
const top = workbook.worksheets.getItem("Top 30");
top.getRange("Q2:U40").format.numberFormat = "$#,##0";
top.getRange("L2:P40").format.numberFormat = "0.00";
const before = workbook.worksheets.getItem("Before After");
before.getRange("J2:N800").format.numberFormat = "$#,##0";
before.getRange("F2:I800").format.numberFormat = "0.00";

overview.showGridLines = false;
overview.getRange("A1:F1").format.fill = navy;
overview.getRange("A1:F1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
overview.getRange("A1:F1").format.rowHeight = 34;
overview.getRange("A3:A15").format.fill = pale;
overview.getRange("A3:A15").format.font = { name: "Aptos", size: 10, bold: true, color: navy };
overview.getRange("A3:B15").format.borders = { preset: "all", style: "thin", color: line };
overview.getRange("A:A").format.columnWidth = 25;
overview.getRange("B:B").format.columnWidth = 86;
overview.getRange("B3:B15").format.wrapText = true;
overview.getRange("D3:E3").format.fill = amber;
overview.getRange("D3:E7").format.borders = { preset: "all", style: "thin", color: line };
overview.getRange("D:D").format.columnWidth = 35;
overview.getRange("E:E").format.columnWidth = 20;

await workbook.recalculate();
await fs.mkdir(renderDir, { recursive: true });
const xlsx = path.join(out, "acquisition_model_v4_review.xlsx");
await (await SpreadsheetFile.exportXlsx(workbook)).save(xlsx);
const inspection = await workbook.inspect({ kind: "sheet,region", maxChars: 18000, tableMaxRows: 8, tableMaxCols: 14, tableMaxCellChars: 120 });
await fs.writeFile(path.join(out, "acquisition_model_v4_review_inspection.txt"), inspection.ndjson ?? String(inspection), "utf8");
const formulaAudit = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A", options: { useRegex: true, maxResults: 100 }, summary: "final formula error scan" });
await fs.writeFile(path.join(out, "acquisition_model_v4_formula_audit.txt"), formulaAudit.ndjson ?? String(formulaAudit), "utf8");
for (const name of ["Overview", ...imports.map(x => x[1])]) {
  const preview = await workbook.render({ sheetName: name, autoCrop: "all", scale: 1, format: "png" });
  await fs.writeFile(path.join(renderDir, `${name.replaceAll(" ", "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
}
console.log(JSON.stringify({ workbook: xlsx, sheets: ["Overview", ...imports.map(x => x[1])], renderDir }));
