import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const project = ".";
const outputDir = path.join(project, "outputs", "signing_status_feasibility_20260821");
const payload = JSON.parse(
  await fs.readFile(path.join(outputDir, "workbook_payload.json"), "utf8"),
);

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const classification = workbook.worksheets.add("Classification");
const age = workbook.worksheets.add("Age Distribution");
const methodology = workbook.worksheets.add("Methodology");
const validation = workbook.worksheets.add("Validation");
workbook.comments.setSelf({ displayName: "Dowon Kim" });

const dark = "#17324D";
const teal = "#0F766E";
const lightBlue = "#EAF2F8";
const gold = "#F8E6A0";
const lightGray = "#F2F4F5";
const orange = "#FCE8D5";
const green = "#DDF3E4";
const red = "#F9D9D7";
const border = "#D5DADF";

function colName(n) {
  let s = "";
  let x = n;
  while (x > 0) {
    x -= 1;
    s = String.fromCharCode(65 + (x % 26)) + s;
    x = Math.floor(x / 26);
  }
  return s;
}

function writeTable(sheet, startRow, startCol, records, tableName) {
  if (!records.length) return null;
  const headers = Object.keys(records[0]);
  const rows = records.map((record) => headers.map((header) => record[header] ?? null));
  const range = sheet.getRangeByIndexes(startRow, startCol, rows.length + 1, headers.length);
  range.values = [headers, ...rows];
  const end = `${colName(startCol + headers.length)}${startRow + rows.length + 1}`;
  const start = `${colName(startCol + 1)}${startRow + 1}`;
  const table = sheet.tables.add(`${start}:${end}`, true, tableName);
  table.style = "TableStyleMedium2";
  table.showBandedRows = true;
  return { headers, rows, range, table };
}

for (const sheet of [summary, classification, age, methodology, validation]) {
  sheet.showGridLines = false;
}

// Summary dashboard
summary.getRange("A1:Q2").merge();
summary.getRange("A1").values = [["Signing-status discontinuity feasibility review"]];
summary.getRange("A1:Q2").format = {
  fill: dark,
  font: { bold: true, color: "#FFFFFF", size: 18 },
  verticalAlignment: "center",
  horizontalAlignment: "left",
};
summary.getRange("A3:Q3").merge();
summary.getRange("A3").values = [[
  "Decision: do not run translation v4 — only 3/118 confirmed and 2/76 training players are international-amateur signings.",
]];
summary.getRange("A3:Q3").format = {
  fill: orange,
  font: { bold: true, color: "#1A1A1A", size: 11 },
  wrapText: true,
};

const kpiLabels = [
  ["A5:C5", "Confirmed players", "A6:C8", "=COUNTA('Classification'!$A$2:$A$119)", "0"],
  ["E5:G5", "Foreign professional", "E6:G8", '=COUNTIF(\'Classification\'!$O$2:$O$119,"foreign_professional")', "0"],
  ["I5:K5", "International amateur", "I6:K8", '=COUNTIF(\'Classification\'!$O$2:$O$119,"international_amateur")', "0"],
  ["M5:O5", "Unknown", "M6:O8", '=COUNTIF(\'Classification\'!$O$2:$O$119,"unknown")', "0"],
];
for (const [labelRange, label, valueRange, formula, numberFormat] of kpiLabels) {
  summary.getRange(labelRange).merge();
  summary.getRange(labelRange).values = [[label]];
  summary.getRange(labelRange).format = {
    fill: lightBlue,
    font: { bold: true, color: dark, size: 10 },
    horizontalAlignment: "center",
    borders: { preset: "outside", style: "thin", color: border },
  };
  summary.getRange(valueRange).merge();
  summary.getRange(valueRange).formulas = [[formula]];
  summary.getRange(valueRange).format = {
    fill: "#FFFFFF",
    font: { bold: true, color: "#1A1A1A", size: 20 },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    numberFormat,
    borders: { preset: "outside", style: "thin", color: border },
  };
}

summary.getRange("A10:G10").merge();
summary.getRange("A10").values = [["Feasibility gate"]];
summary.getRange("A10:G10").format = { fill: teal, font: { bold: true, color: "#FFFFFF" } };
summary.getRange("A11:D14").values = [
  ["Metric", "Observed", "Required", "Result"],
  ["Amateur cases in confirmed 118", null, 5, null],
  ["Amateur cases in training 76", null, 5, null],
  ["Run v4 candidates 6/7", null, null, "NO"],
];
summary.getRange("B12").formulas = [['=COUNTIF(\'Classification\'!$O$2:$O$119,"international_amateur")']];
summary.getRange("B13").formulas = [['=SUMPRODUCT((\'Classification\'!$E$2:$E$119=TRUE)*(\'Classification\'!$O$2:$O$119="international_amateur"))']];
summary.getRange("D12").formulas = [["=IF(B12<C12,\"INSUFFICIENT\",\"PASS\")"]];
summary.getRange("D13").formulas = [["=IF(B13<C13,\"INSUFFICIENT\",\"PASS\")"]];
summary.getRange("A11:D11").format = { fill: lightGray, font: { bold: true, color: dark } };
summary.getRange("A11:D14").format.borders = { preset: "all", style: "thin", color: border };
summary.getRange("D12:D14").format = { fill: orange, font: { bold: true, color: "#7A2F00" } };

summary.getRange("F11:Q15").merge();
summary.getRange("F11").values = [[
  "Interpretation\nThe contract-rule discontinuity is real, but it is not estimable as a separate age curve here. Ohtani and Roki Sasaki were posted NPB professionals yet still received pool-limited amateur treatment. Oscar Colás is the third observed case. All three were age 23; the regulatory reference is age 25 plus six professional seasons, not a fitted performance cutoff.",
]];
summary.getRange("F11:Q15").format = {
  fill: gold,
  font: { color: "#1A1A1A", size: 10 },
  wrapText: true,
  verticalAlignment: "top",
  borders: { preset: "outside", style: "thin", color: "#D8B75C" },
};

summary.getRange("A17:B21").values = [
  ["Signing status", "Players"],
  ["foreign_professional", null],
  ["international_amateur", null],
  ["unknown", null],
  ["Total", null],
];
summary.getRange("B18").formulas = [['=COUNTIF(\'Classification\'!$O$2:$O$119,A18)']];
summary.getRange("B18:B20").fillDown();
summary.getRange("B21").formulas = [["=SUM(B18:B20)"]];
summary.getRange("A17:B17").format = { fill: dark, font: { bold: true, color: "#FFFFFF" } };
summary.getRange("A17:B21").format.borders = { preset: "all", style: "thin", color: border };

const statusChart = summary.charts.add("bar", summary.getRange("A17:B20"));
statusChart.title = "Confirmed-player signing status (n=118)";
statusChart.hasLegend = false;
statusChart.yAxis = { numberFormatCode: "0" };
statusChart.setPosition("D17", "J31");

const ageChart = summary.charts.add("line", {
  chartType: "line",
  title: "Age at Asia→MLB signing (observed or labeled proxy)",
  hasLegend: true,
});
const professionalSeries = ageChart.series.add("Foreign professional");
professionalSeries.categoryFormula = "'Age Distribution'!$A$2:$A$29";
professionalSeries.formula = "'Age Distribution'!$B$2:$B$29";
professionalSeries.fill = "#1F6D8C";
const amateurSeries = ageChart.series.add("International amateur");
amateurSeries.categoryFormula = "'Age Distribution'!$A$2:$A$29";
amateurSeries.formula = "'Age Distribution'!$C$2:$C$29";
amateurSeries.fill = "#F28E2B";
ageChart.title = "Age at Asia→MLB signing (observed or labeled proxy)";
ageChart.hasLegend = true;
ageChart.xAxis = { axisType: "textAxis", title: { text: "Age" } };
ageChart.yAxis = { numberFormatCode: "0", title: { text: "Players" } };
ageChart.setPosition("K17", "Q31");

summary.getRange("A33:Q35").merge();
summary.getRange("A33").values = [[
  "Source note: classification uses the existing 118-player confirmed mapping and 91-player contract table, with official MLB/club sources for Ohtani, Roki Sasaki, Oscar Colás, and the 25/6 rule. Age coverage is 105/118; unverified ages remain blank. Existing translation v3 files were hash-checked before and after.",
]];
summary.getRange("A33:Q35").format = {
  fill: lightGray,
  font: { color: "#444444", size: 9 },
  wrapText: true,
  verticalAlignment: "top",
};
summary.freezePanes.freezeRows(3);
summary.getRange("A1:Q35").format.rowHeight = 20;
summary.getRange("A:Q").format.columnWidth = 11;
summary.getRange("A:A").format.columnWidth = 30;
summary.getRange("F:Q").format.columnWidth = 12;

// Full classification table
const classTable = writeTable(classification, 0, 0, payload.classification, "ClassificationTable");
classification.freezePanes.freezeRows(1);
classification.freezePanes.freezeColumns(1);
classification.getRange("A1:W119").format.font = { size: 9, color: "#1A1A1A" };
classification.getRange("A1:W1").format = {
  fill: dark,
  font: { bold: true, color: "#FFFFFF", size: 9 },
  wrapText: true,
};
classification.getRange("O2:O119").conditionalFormats.add("containsText", {
  text: "international_amateur",
  format: { fill: gold, font: { bold: true, color: "#1A1A1A" } },
});
classification.getRange("O2:O119").conditionalFormats.add("containsText", {
  text: "unknown",
  format: { fill: orange, font: { bold: true, color: "#7A2F00" } },
});
classification.getRange("I2:K119").format.numberFormat = "0";
classification.getRange("A:A").format.columnWidth = 20;
classification.getRange("B:B").format.columnWidth = 20;
classification.getRange("C:E").format.columnWidth = 16;
classification.getRange("F:Q").format.columnWidth = 15;
classification.getRange("R:W").format.columnWidth = 34;
classification.getRange("A1:W119").format.wrapText = false;
classification.getRange("Q:W").format.wrapText = true;

// Formula-backed age distribution
age.getRange("A1:C29").values = [["Age", "foreign_professional", "international_amateur"], ...Array.from({ length: 28 }, (_, idx) => [18 + idx, null, null])];
age.getRange("B2").formulas = [['=COUNTIFS(\'Classification\'!$O$2:$O$119,B$1,\'Classification\'!$K$2:$K$119,$A2)']];
age.getRange("B2:B29").fillDown();
age.getRange("C2").formulas = [['=COUNTIFS(\'Classification\'!$O$2:$O$119,C$1,\'Classification\'!$K$2:$K$119,$A2)']];
age.getRange("C2:C29").fillDown();
age.getRange("E1:F6").values = [
  ["Metric", "Value"],
  ["Age available", null],
  ["Age missing", null],
  ["Observed amateur minimum", null],
  ["Observed amateur maximum", null],
  ["Regulatory age reference", 25],
];
age.getRange("F2").formulas = [["=COUNT('Classification'!$K$2:$K$119)"]];
age.getRange("F3").formulas = [["=COUNTA('Classification'!$A$2:$A$119)-F2"]];
age.getRange("F4").formulas = [['=MINIFS(\'Classification\'!$K$2:$K$119,\'Classification\'!$O$2:$O$119,"international_amateur")']];
age.getRange("F5").formulas = [['=MAXIFS(\'Classification\'!$K$2:$K$119,\'Classification\'!$O$2:$O$119,"international_amateur")']];
age.getRange("A1:C1").format = { fill: dark, font: { bold: true, color: "#FFFFFF" } };
age.getRange("E1:F1").format = { fill: teal, font: { bold: true, color: "#FFFFFF" } };
age.getRange("A1:C29").format.borders = { preset: "all", style: "thin", color: border };
age.getRange("E1:F6").format.borders = { preset: "all", style: "thin", color: border };
age.getRange("A:F").format.columnWidth = 22;
age.freezePanes.freezeRows(1);

// Methodology and validation
writeTable(methodology, 0, 0, payload.deviations, "MethodologyTable");
methodology.getRange("A1:F4").format.font = { size: 9, color: "#1A1A1A" };
methodology.getRange("A1:F1").format = { fill: dark, font: { bold: true, color: "#FFFFFF" }, wrapText: true };
methodology.getRange("A:F").format.columnWidth = 30;
methodology.getRange("A1:F4").format.wrapText = true;
methodology.getRange("A2:F4").format.rowHeight = 58;
methodology.freezePanes.freezeRows(1);

writeTable(validation, 0, 0, payload.validation, "ValidationTable");
validation.getRange("A1:D11").format.font = { size: 9, color: "#1A1A1A" };
validation.getRange("A1:D1").format = { fill: dark, font: { bold: true, color: "#FFFFFF" } };
validation.getRange("B2:B11").conditionalFormats.add("cellIs", {
  operator: "equal",
  formula: "TRUE",
  format: { fill: green, font: { bold: true, color: "#145A32" } },
});
validation.getRange("B2:B11").conditionalFormats.add("cellIs", {
  operator: "equal",
  formula: "FALSE",
  format: { fill: red, font: { bold: true, color: "#922B21" } },
});
validation.getRange("A:A").format.columnWidth = 46;
validation.getRange("B:B").format.columnWidth = 12;
validation.getRange("C:D").format.columnWidth = 58;
validation.getRange("A1:D11").format.wrapText = true;
validation.getRange("A2:D11").format.rowHeight = 28;
validation.freezePanes.freezeRows(1);

await fs.mkdir(path.join(outputDir, "review_renders"), { recursive: true });
const renderSpecs = [
  ["Summary", "A1:Q35"],
  ["Classification", "A1:O22"],
  ["Age Distribution", "A1:F29"],
  ["Methodology", "A1:F4"],
  ["Validation", "A1:D11"],
];
for (const [sheetName, range] of renderSpecs) {
  const preview = await workbook.render({ sheetName, range, scale: 1.2, format: "png" });
  const bytes = new Uint8Array(await preview.arrayBuffer());
  await fs.writeFile(path.join(outputDir, "review_renders", `${sheetName}.png`), bytes);
  if (sheetName === "Summary") {
    await fs.writeFile(path.join(outputDir, "signing_age_distribution.png"), bytes);
  }
}

const inspectSummary = await workbook.inspect({
  kind: "table",
  range: "Summary!A1:Q35",
  include: "values,formulas",
  tableMaxRows: 35,
  tableMaxCols: 17,
  maxChars: 14000,
});
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
await fs.writeFile(
  path.join(outputDir, "signing_status_review_inspection.txt"),
  `${inspectSummary.ndjson}\n\nFORMULA ERRORS\n${errors.ndjson}\n`,
  "utf8",
);

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outputDir, "signing_status_review.xlsx"));
console.log(JSON.stringify({ output: path.join(outputDir, "signing_status_review.xlsx"), formulaErrors: errors.ndjson }, null, 2));
