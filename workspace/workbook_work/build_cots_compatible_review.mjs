import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const outputDir = `${root}/outputs/npb_kbo_to_mlb_contracts_cots_20260810`;
const csvPath = `${outputDir}/npb_kbo_to_mlb_contracts_formatted.csv`;
const validationPath = `${outputDir}/concat_validation.json`;
const missingnessPath = `${outputDir}/concat_missingness_by_source.csv`;
const xlsxPath = `${outputDir}/npb_kbo_to_mlb_contracts_formatted_review.xlsx`;
const previewDir = `${root}/workbook_work/previews/cots_compatible`;

const csvText = (await fs.readFile(csvPath, "utf8")).replace(/^\uFEFF/, "");
const missingnessText = (await fs.readFile(missingnessPath, "utf8")).replace(/^\uFEFF/, "");
const validation = JSON.parse(await fs.readFile(validationPath, "utf8"));
const workbook = await Workbook.fromCSV(csvText, { sheetName: "Cot's Compatible" });
await workbook.fromCSV(missingnessText, { sheetName: "Missingness" });
const data = workbook.worksheets.getItem("Cot's Compatible");
const summary = workbook.worksheets.add("Summary");
const missingness = workbook.worksheets.getItem("Missingness");

for (const sheet of [data, summary, missingness]) {
  sheet.showGridLines = false;
}

const lastRow = 92;
const lastColumn = "AY";
data.getRange(`A1:${lastColumn}${lastRow}`).format.font = { name: "Aptos", size: 9, color: "#1F2937" };
data.tables.add(`A1:${lastColumn}${lastRow}`, true, "CotsCompatibleContractsTable").style = "TableStyleMedium2";
data.getRange("A1:P1").format = {
  fill: "#17365D",
  font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
  rowHeight: 40,
  verticalAlignment: "center",
  wrapText: true,
};
data.getRange(`Q1:${lastColumn}1`).format = {
  fill: "#245B63",
  font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
  rowHeight: 40,
  verticalAlignment: "center",
  wrapText: true,
};
data.freezePanes.freezeRows(1);
data.freezePanes.freezeColumns(6);

const widths = {
  A: 20, B: 10, C: 12, D: 12, E: 25, F: 23, G: 9, H: 17,
  I: 12, J: 11, K: 11, L: 16, M: 18, N: 20, O: 31, P: 65,
  Q: 17, R: 15, S: 18, T: 18, U: 17, V: 29, W: 27, X: 21,
  Y: 42, Z: 14, AA: 16, AB: 24, AC: 19, AD: 15, AE: 14, AF: 14,
  AG: 18, AH: 19, AI: 21, AJ: 18, AK: 13, AL: 15, AM: 25, AN: 24,
  AO: 17, AP: 20, AQ: 17, AR: 14, AS: 17, AT: 17, AU: 52, AV: 48,
  AW: 52, AX: 11, AY: 72,
};
for (const [column, width] of Object.entries(widths)) {
  data.getRange(`${column}:${column}`).format.columnWidth = width;
}
data.getRange(`A2:${lastColumn}${lastRow}`).format.verticalAlignment = "top";
data.getRange(`P2:P${lastRow}`).format.wrapText = true;
data.getRange(`AY2:AY${lastRow}`).format.wrapText = true;
data.getRange(`Q2:R${lastRow}`).format.numberFormat = "$#,##0.00";
data.getRange(`S2:U${lastRow}`).format.numberFormat = "0";
data.getRange(`AE2:AG${lastRow}`).format.numberFormat = "0";
data.getRange(`AQ2:AQ${lastRow}`).format.numberFormat = "$#,##0.00";

for (const column of ["AU", "AV", "AW"]) {
  data.getRange(`${column}2:${column}${lastRow}`).format = {
    font: { color: "#0563C1", underline: true },
    wrapText: true,
    verticalAlignment: "top",
  };
}
data.getRange(`H2:H${lastRow}`).conditionalFormats.add("containsBlanks", {
  format: { fill: "#FFF7ED", font: { italic: true, color: "#9A3412" } },
});
data.getRange(`I2:I${lastRow}`).conditionalFormats.add("containsBlanks", {
  format: { fill: "#F3F4F6", font: { italic: true, color: "#6B7280" } },
});
data.getRange(`AK2:AK${lastRow}`).conditionalFormats.add("containsText", {
  text: "posting",
  format: { fill: "#DBEAFE", font: { bold: true, color: "#1E40AF" } },
});
data.getRange(`AK2:AK${lastRow}`).conditionalFormats.add("containsText", {
  text: "domestic_fa",
  format: { fill: "#DCFCE7", font: { color: "#166534" } },
});
data.getRange(`AX2:AX${lastRow}`).conditionalFormats.add("containsText", {
  text: "high",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});

const missingnessLastRow = 103;
missingness.getRange(`A1:H${missingnessLastRow}`).format.font = { name: "Aptos", size: 9, color: "#1F2937" };
missingness.tables.add(`A1:H${missingnessLastRow}`, true, "ConcatMissingnessTable").style = "TableStyleMedium2";
missingness.getRange("A1:H1").format = {
  fill: "#17365D",
  font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
  rowHeight: 36,
  verticalAlignment: "center",
  wrapText: true,
};
missingness.freezePanes.freezeRows(1);
missingness.freezePanes.freezeColumns(2);
const missingWidths = { A: 23, B: 34, C: 20, D: 15, E: 12, F: 14, G: 23, H: 17 };
for (const [column, width] of Object.entries(missingWidths)) {
  missingness.getRange(`${column}:${column}`).format.columnWidth = width;
}
missingness.getRange(`F2:F${missingnessLastRow}`).format.numberFormat = "0.0%";
missingness.getRange(`H2:H${missingnessLastRow}`).conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});
missingness.getRange(`G2:G${missingnessLastRow}`).conditionalFormats.add("containsText", {
  text: "expected_all_missing",
  format: { fill: "#DBEAFE", font: { color: "#1E40AF" } },
});

summary.getRange("A1:H1").merge();
summary.getRange("A1").values = [["Cot's Free Agency Compatibility Review"]];
summary.getRange("A1:H1").format = {
  fill: "#17365D",
  font: { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" },
  rowHeight: 38,
  verticalAlignment: "center",
};
summary.getRange("A3:B3").values = [["Generated file", "Result"]];
summary.getRange("A4:A9").values = [
  ["Player rows"],
  ["Cot's core columns"],
  ["Old Club populated"],
  ["Position populated"],
  ["Term populated"],
  ["Guarantee populated"],
];
summary.getRange("B4").formulas = [[`=COUNTA('Cot''s Compatible'!$A$2:$A$${lastRow})`]];
summary.getRange("B5").values = [[validation.common_column_count]];
summary.getRange("B6:B9").values = [[
  validation.old_club_populated,
], [
  validation.position_populated,
], [
  validation.term_populated,
], [
  validation.guarantee_populated,
]];

summary.getRange("D3:E3").values = [["pandas concat smoke test", "Result"]];
summary.getRange("D4:D10").values = [
  ["Status"],
  ["Cot's 2024 rows"],
  ["Generated rows"],
  ["Combined rows"],
  ["Cot's columns"],
  ["Generated columns"],
  ["Combined columns"],
];
summary.getRange("E4:E10").values = [[
  validation.concat_success ? "SUCCESS" : "FAILED",
], [
  validation.cots_rows,
], [
  validation.generated_rows,
], [
  validation.combined_rows,
], [
  validation.cots_columns,
], [
  validation.generated_columns,
], [
  validation.combined_columns,
]];

summary.getRange("G3:H3").values = [["Header / missingness validation", "Result"]];
summary.getRange("G4:G9").values = [
  ["Common columns before normalization"],
  ["Common columns after normalization"],
  ["Whitespace-normalized headers"],
  ["Expected missingness patterns"],
  ["Cot's rows: project metadata NaN"],
  ["Our rows: unavailable Cot's fields NaN"],
];
summary.getRange("H4:H9").values = [[
  validation.raw_common_column_count_before_normalization,
], [
  validation.common_column_count,
], [
  Object.keys(validation.whitespace_changed_headers).length,
], [
  validation.missingness_validation.all_expected_patterns_pass ? "PASS" : "FAIL",
], [
  validation.missingness_validation.cots_rows_project_metadata_missing_rate,
], [
  Math.min(...Object.values(validation.missingness_validation.generated_rows_intentionally_blank_cots_fields_missing_rates)),
]];

for (const range of ["A3:B3", "D3:E3", "G3:H3"]) {
  summary.getRange(range).format = {
    fill: "#D9EAF7",
    font: { bold: true, color: "#17365D" },
  };
}
summary.getRange("E4").format = {
  fill: validation.concat_success ? "#DCFCE7" : "#FEE2E2",
  font: { bold: true, color: validation.concat_success ? "#166534" : "#991B1B" },
};
summary.getRange("H7").format = {
  fill: validation.missingness_validation.all_expected_patterns_pass ? "#DCFCE7" : "#FEE2E2",
  font: { bold: true, color: validation.missingness_validation.all_expected_patterns_pass ? "#166534" : "#991B1B" },
};
summary.getRange("A1:H14").format.font = { name: "Aptos", size: 11, color: "#1F2937" };
summary.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
summary.getRange("A:A").format.columnWidth = 28;
summary.getRange("B:B").format.columnWidth = 14;
summary.getRange("D:D").format.columnWidth = 27;
summary.getRange("E:E").format.columnWidth = 15;
summary.getRange("G:G").format.columnWidth = 38;
summary.getRange("H:H").format.columnWidth = 17;
summary.getRange("B4:B9").format.numberFormat = "0";
summary.getRange("E5:E10").format.numberFormat = "0";
summary.getRange("H4:H6").format.numberFormat = "0";
summary.getRange("H8:H9").format.numberFormat = "0.0%";
summary.getRange("A12:H14").merge();
summary.getRange("A12").values = [["Cot's columns occupy the first 16 positions. Project-specific numeric, posting, source, confidence, and model-eligibility fields are preserved to the right. Empty Cot's-only fields are intentionally blank rather than estimated."]];
summary.getRange("A12:H14").format = {
  fill: "#FFF7ED",
  font: { italic: true, color: "#7C2D12" },
  wrapText: true,
  verticalAlignment: "center",
};

const inspectSummary = await workbook.inspect({
  kind: "table",
  sheetId: "Summary",
  range: "A1:H14",
  include: "values,formulas",
  tableMaxRows: 14,
  tableMaxCols: 8,
  maxChars: 9000,
});
const inspectData = await workbook.inspect({
  kind: "table",
  sheetId: "Cot's Compatible",
  range: "A1:P10",
  include: "values,formulas",
  tableMaxRows: 10,
  tableMaxCols: 16,
  maxChars: 12000,
});
const inspectMissingness = await workbook.inspect({
  kind: "table",
  sheetId: "Missingness",
  range: "A1:H14",
  include: "values,formulas",
  tableMaxRows: 14,
  tableMaxCols: 8,
  maxChars: 12000,
});
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 200 },
  summary: "final formula error scan",
});

await fs.mkdir(previewDir, { recursive: true });
for (const [fileName, sheetName, range] of [
  ["summary.png", "Summary", "A1:H14"],
  ["cots_core.png", "Cot's Compatible", "A1:P16"],
  ["project_metadata.png", "Cot's Compatible", "Q1:AY16"],
  ["missingness.png", "Missingness", "A1:H20"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.2, format: "png" });
  await fs.writeFile(`${previewDir}/${fileName}`, new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(xlsxPath);

console.log(inspectSummary.ndjson);
console.log(inspectData.ndjson);
console.log(inspectMissingness.ndjson);
console.log(errors.ndjson);
console.log(xlsxPath);
