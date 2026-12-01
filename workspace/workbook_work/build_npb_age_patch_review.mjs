import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const outputDir = `${root}/outputs/npb_age_patch_20260812`;
const previewDir = `${root}/workbook_work/previews/npb_age_patch_20260812`;
const outputPath = `${outputDir}/npb_age_patch_review.xlsx`;

const readCsv = async (name) => (await fs.readFile(`${outputDir}/${name}`, "utf8")).replace(/^\uFEFF/, "");
const countCsvRows = (text) => Math.max(0, text.split(/\r?\n/).filter((line) => line.length).length);
const imports = [
  ["Root Cause", "age_bug_root_cause_report.csv"],
  ["Recovery by Year", "age_recovery_by_year.csv"],
  ["Validation Samples", "age_patch_validation_samples.csv"],
  ["Full Diff", "age_patch_diff_report.csv"],
];

const workbook = await Workbook.fromCSV(await readCsv(imports[0][1]), { sheetName: imports[0][0] });
for (const [sheetName, file] of imports.slice(1)) await workbook.fromCSV(await readCsv(file), { sheetName });
const summary = workbook.worksheets.add("Summary");
const sheets = Object.fromEntries(imports.map(([name]) => [name, workbook.worksheets.getItem(name)]));
for (const sheet of [summary, ...Object.values(sheets)]) sheet.showGridLines = false;

const styleImported = (sheet, range, widths, freezeColumns = 2) => {
  sheet.getRange(range).format.font = { name: "Aptos", size: 9, color: "#1F2937" };
  const table = sheet.tables.add(range, true, `${sheet.name.replace(/[^A-Za-z0-9]/g, "")}Table`);
  table.style = "TableStyleMedium2";
  const lastColumn = range.split(":")[1].replace(/\d+/g, "");
  sheet.getRange(`A1:${lastColumn}1`).format = {
    fill: "#17365D",
    font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
    rowHeight: 42,
    wrapText: true,
    verticalAlignment: "center",
  };
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(freezeColumns);
  for (const [column, width] of Object.entries(widths)) sheet.getRange(`${column}:${column}`).format.columnWidth = width;
};

styleImported(sheets["Root Cause"], "A1:N23", { A: 24, B: 42, C: 13, D: 14, E: 14, F: 14, G: 24, H: 18, I: 18, J: 50, K: 78, L: 42, M: 14, N: 55 }, 3);
styleImported(sheets["Recovery by Year"], "A1:J15", { A: 14, B: 12, C: 12, D: 19, E: 19, F: 19, G: 19, H: 18, I: 19, J: 12 }, 2);
styleImported(sheets["Validation Samples"], "A1:G6", { A: 14, B: 12, C: 28, D: 16, E: 10, F: 20, G: 42 }, 3);
styleImported(sheets["Full Diff"], "A1:T199", { A: 30, B: 13, C: 12, D: 62, E: 62, F: 13, G: 13, H: 15, I: 15, J: 18, K: 22, L: 18, M: 18, N: 20, O: 20, P: 18, Q: 22, R: 24, S: 24, T: 12 }, 4);

sheets["Root Cause"].getRange("I2:I23").format.numberFormat = "0.0%";
sheets["Recovery by Year"].getRange("F2:G15").format.numberFormat = "0.0%";
for (const [sheet, range] of [[sheets["Root Cause"], "M2:M23"], [sheets["Recovery by Year"], "J2:J15"], [sheets["Full Diff"], "T2:T199"]]) {
  sheet.getRange(range).conditionalFormats.add("containsText", { text: "PASS", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });
  sheet.getRange(range).conditionalFormats.add("containsText", { text: "FAIL", format: { fill: "#FEE2E2", font: { color: "#991B1B", bold: true } } });
}
sheets["Validation Samples"].getRange("F2:F6").conditionalFormats.add("containsText", { text: "True", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });
sheets["Full Diff"].getRange("N2:O199").format.numberFormat = "0.0%";

summary.getRange("A1:H1").merge();
summary.getRange("A1").values = [["NPB Age Patch — Root Cause & Validation"]];
summary.getRange("A1:H1").format = { fill: "#17365D", font: { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" }, rowHeight: 42, verticalAlignment: "center" };
summary.getRange("A3:H5").merge();
summary.getRange("A3").values = [["Outcome: the raw npb_intl Age field is complete, but the integration helper removed Age before name matching because it was classified as an identity column. A targeted code fix now carries Age explicitly; no full reintegration or model rerun was performed."]];
summary.getRange("A3:H5").format = { fill: "#E8F1F8", font: { name: "Aptos", size: 11, bold: true, color: "#17365D" }, wrapText: true, verticalAlignment: "center", borders: { preset: "outside", style: "medium", color: "#7AA6C2" } };
summary.getRange("A7:B7").values = [["Patch KPI", "Result"]];
summary.getRange("A8:A15").values = [["Integration rows"], ["Age nonmissing before"], ["Age recovered"], ["2019-2025 rows"], ["2019-2025 missing rate after"], ["1993-2018 ages retained as NA"], ["Non-age cell differences"], ["Failed file checks"]];
summary.getRange("B8:B15").values = [[24551], [0], [5586], [5706], [0.02103049421661407], [0], [0], [0]];
summary.getRange("B12").format.numberFormat = "0.0%";
summary.getRange("D7:H7").values = [["Role", "2019-2025 rows", "Recovered", "Remaining NA", "Missing rate"]];
summary.getRange("D8:H9").values = [["Batting", 3272, 3195, 77, 0.023532], ["Pitching", 2434, 2391, 43, 0.017666]];
summary.getRange("H8:H9").format.numberFormat = "0.0%";
summary.getRange("D11:H11").values = [["Validation", "Files", "Rows", "Non-age diffs", "Status"]];
summary.getRange("D12:H14").values = [["Integration patch", 66, 24551, 0, "PASS"], ["Tiering propagation", 66, 24551, 0, "PASS"], ["With-fee propagation", 66, 24551, 0, "PASS"]];
for (const range of ["A7:B7", "D7:H7", "D11:H11"]) summary.getRange(range).format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" }, borders: { preset: "bottom", style: "thin", color: "#7AA6C2" } };
summary.getRange("H12:H14").format = { fill: "#DCFCE7", font: { color: "#166534", bold: true } };
summary.getRange("A17:H20").merge();
summary.getRange("A17").values = [["Storage and scope: the original Desktop datasets were not overwritten. A separate patch tree preserves the same NPB filenames and three stage directories. Only the age column changed. Translation and contract-value models were intentionally left untouched; a later model update can prefer recovered source age for matched 2019-2025 NPB seasons."]];
summary.getRange("A17:H20").format = { fill: "#FFF7ED", font: { italic: true, color: "#9A3412" }, wrapText: true, verticalAlignment: "center", borders: { preset: "outside", style: "thin", color: "#F59E0B" } };
for (const [column, width] of Object.entries({ A: 32, B: 22, C: 3, D: 30, E: 18, F: 18, G: 18, H: 18 })) summary.getRange(`${column}:${column}`).format.columnWidth = width;
summary.getRange("A1:H20").format.font = { name: "Aptos", size: 11, color: "#1F2937" };
summary.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
summary.showGridLines = false;

const inspections = [];
for (const [sheet, range] of [["Summary", "A1:H20"], ["Root Cause", "A1:N23"], ["Recovery by Year", "A1:J15"], ["Validation Samples", "A1:G6"], ["Full Diff", "A1:T12"]]) {
  const result = await workbook.inspect({ kind: "table", sheetId: sheet, range, include: "values,formulas", tableMaxRows: 24, tableMaxCols: 20 });
  inspections.push(result.ndjson);
}
const errorScan = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A", options: { useRegex: true, maxResults: 300 }, summary: "final formula error scan" });
inspections.push(errorScan.ndjson);

await fs.mkdir(previewDir, { recursive: true });
for (const [file, sheetName, range] of [["summary.png", "Summary", "A1:H20"], ["root_cause.png", "Root Cause", "A1:N23"], ["recovery.png", "Recovery by Year", "A1:J15"], ["samples.png", "Validation Samples", "A1:G6"], ["full_diff.png", "Full Diff", "A1:T18"]]) {
  const blob = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(`${previewDir}/${file}`, new Uint8Array(await blob.arrayBuffer()));
}

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
await fs.writeFile(`${outputPath}.inspect.ndjson`, inspections.join("\n") + "\n", "utf8");
for (const item of inspections) console.log(item);
console.log(outputPath);
