import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

process.on("uncaughtException", (error) => {
  console.error(`${error.name}: ${error.message}`);
  process.exit(1);
});
process.on("unhandledRejection", (error) => {
  console.error(`${error?.name ?? "Error"}: ${error?.message ?? String(error)}`);
  process.exit(1);
});

const root = ".";
const inputDir = process.env.SCREENING_TRANSLATION_REVIEW_INPUTS ||
  path.join(root, "reference_inputs", "translation_v3_review");
const outputDir = path.join(root, "outputs", "Model_1(translation_v3_full_age)");
const renderDir = path.join(outputDir, "review_renders");

const comparisonCsv = await fs.readFile(path.join(inputDir, "comparison.csv"), "utf8");
const workbook = await Workbook.fromCSV(comparisonCsv, { sheetName: "Comparison" });
for (const [filename, sheetName] of [
  ["cases.csv", "Contract Cases"],
  ["validation.csv", "Validation"],
  ["ages.csv", "Age Audit"],
]) {
  const csvText = await fs.readFile(path.join(inputDir, filename), "utf8");
  await workbook.fromCSV(csvText, { sheetName });
}
console.log("checkpoint:csv-imports");

const readme = workbook.worksheets.add("ReadMe");
readme.getRange("A1:F1").merge();
readme.getRange("A1").values = [["Translation Model v3 — Full Actual-Age Review"]];
readme.getRange("A3:B8").values = [
  ["Purpose", "Quality-control workbook for the v2/v3 comparison and preliminary contract pipeline."],
  ["Age coverage", "76 / 76 source-season actual ages"],
  ["Observed age range", "22–39 years"],
  ["New targets beating baseline", "None under the LOOCV + 1-SE rule"],
  ["v2 preservation", "34 / 34 files byte-for-byte unchanged"],
  ["Contract disclaimer", "예비 결과 — 정확도 예측이 아니라 파이프라인 검증 목적."],
];

const navy = "#1F4E78";
const lightBlue = "#D9EAF7";
const lightGray = "#F2F2F2";
const green = "#E2F0D9";
const border = "#D9D9D9";

function baseStyle(sheet, headerRange) {
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  const used = sheet.getUsedRange();
  used.format.font = { name: "Aptos", size: 10, color: "#1A1A1A" };
  used.format.borders = { preset: "all", style: "thin", color: border };
  used.format.verticalAlignment = "center";
  used.format.autofitRows();
  const header = sheet.getRange(headerRange);
  header.format.fill = navy;
  header.format.font = { name: "Aptos", size: 10, bold: true, color: "#FFFFFF" };
  header.format.wrapText = true;
  header.format.rowHeight = 36;
}

readme.showGridLines = false;
readme.getRange("A1:F1").format.fill = navy;
readme.getRange("A1:F1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
readme.getRange("A1:F1").format.rowHeight = 34;
readme.getRange("A3:A8").format.fill = lightBlue;
readme.getRange("A3:A8").format.font = { name: "Aptos", size: 11, bold: true, color: "#1A1A1A" };
readme.getRange("B3:B8").format.font = { name: "Aptos", size: 11, color: "#1A1A1A" };
readme.getRange("A3:B8").format.borders = { preset: "all", style: "thin", color: border };
readme.getRange("A3:A8").format.columnWidth = 24;
readme.getRange("B3:B8").format.columnWidth = 82;
readme.getRange("B3:B8").format.wrapText = true;
readme.getRange("A3:B8").format.autofitRows();

const comparison = workbook.worksheets.getItem("Comparison");
baseStyle(comparison, "A1:L1");
comparison.getRange("A:A").format.columnWidth = 16;
comparison.getRange("B:K").format.columnWidth = 15;
comparison.getRange("L:L").format.columnWidth = 31;
comparison.getRange("B2:K20").format.numberFormat = "0.000";
comparison.getRange("A2:L5").format.fill = lightGray;

const cases = workbook.worksheets.getItem("Contract Cases");
baseStyle(cases, "A1:J1");
cases.getRange("A:A").format.columnWidth = 24;
cases.getRange("B:B").format.columnWidth = 12;
cases.getRange("C:C").format.columnWidth = 12;
cases.getRange("D:D").format.columnWidth = 24;
cases.getRange("E:F").format.columnWidth = 16;
cases.getRange("G:I").format.columnWidth = 20;
cases.getRange("J:J").format.columnWidth = 48;
cases.getRange("C2:C10").format.numberFormat = "0";
cases.getRange("E2:F10").format.numberFormat = "0.000";
cases.getRange("G2:I10").format.numberFormat = "$#,##0";
cases.getRange("J2:J10").format.wrapText = true;

const validation = workbook.worksheets.getItem("Validation");
baseStyle(validation, "A1:C1");
validation.getRange("A:A").format.columnWidth = 48;
validation.getRange("B:B").format.columnWidth = 12;
validation.getRange("C:C").format.columnWidth = 72;
validation.getRange("B2:B20").format.fill = green;
validation.getRange("B2:B20").format.font = { name: "Aptos", size: 10, bold: true, color: "#1A1A1A" };
validation.getRange("C2:C20").format.wrapText = true;

const ages = workbook.worksheets.getItem("Age Audit");
baseStyle(ages, "A1:I1");
ages.getRange("A:B").format.columnWidth = 24;
ages.getRange("C:D").format.columnWidth = 14;
ages.getRange("E:F").format.columnWidth = 14;
ages.getRange("G:G").format.columnWidth = 26;
ages.getRange("H:I").format.columnWidth = 22;
ages.getRange("E2:F100").format.numberFormat = "0";
console.log("checkpoint:formatting");

await fs.mkdir(outputDir, { recursive: true });
await fs.mkdir(renderDir, { recursive: true });
const exported = await SpreadsheetFile.exportXlsx(workbook);
console.log("checkpoint:exported");
await exported.save(path.join(outputDir, "v3_results_review.xlsx"));

const inspection = await workbook.inspect({
  kind: "sheet,region",
  maxChars: 12000,
  tableMaxRows: 8,
  tableMaxCols: 12,
  tableMaxCellChars: 100,
});
await fs.writeFile(path.join(outputDir, "v3_results_review_inspection.txt"), inspection.ndjson ?? String(inspection), "utf8");

for (const sheetName of ["ReadMe", "Comparison", "Contract Cases", "Validation", "Age Audit"]) {
  const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  const bytes = new Uint8Array(await preview.arrayBuffer());
  await fs.writeFile(path.join(renderDir, `${sheetName.replaceAll(" ", "_")}.png`), bytes);
}

console.log(JSON.stringify({
  workbook: path.join(outputDir, "v3_results_review.xlsx"),
  sheets: ["ReadMe", "Comparison", "Contract Cases", "Validation", "Age Audit"],
  renders: renderDir,
}));
