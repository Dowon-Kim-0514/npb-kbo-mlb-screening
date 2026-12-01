import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const outputDir = `${root}/outputs/Model_1(translation_v2_full_search)`;
const previewDir = `${root}/workbook_work/previews/translation_v2`;
const outputPath = `${outputDir}/translation_v2_full_search_review.xlsx`;
const readCsv = async (name) => (await fs.readFile(`${outputDir}/${name}`, "utf8")).replace(/^\uFEFF/, "");

const sources = [
  ["Final Selection", "final_model_selection_v2.csv"],
  ["Age Curves", "age_adjustment_candidates_comparison.csv"],
  ["Missing Age", "missing_age_strategy_comparison.csv"],
  ["Full Search", "translation_model_v2_full_comparison.csv"],
  ["Foreign Test", "foreign_import_similarity_test.csv"],
  ["Foreign Expansion", "foreign_import_expanded_model_comparison.csv"],
  ["Novel Approaches", "codex_novel_approaches_results.csv"],
  ["Prediction Intervals", "prediction_intervals_v2.csv"],
  ["Contract Cases", "contract_value_v2_case_studies.csv"],
  ["Deviations", "pipeline_deviations_v2.csv"],
  ["Validation", "validation_checks_v2.csv"],
];

const workbook = await Workbook.fromCSV(await readCsv(sources[0][1]), { sheetName: sources[0][0] });
for (const [sheetName, fileName] of sources.slice(1)) {
  await workbook.fromCSV(await readCsv(fileName), { sheetName });
}
const summary = workbook.worksheets.add("Summary");
await workbook.fromCSV(await readCsv("age_adjustment_curves.csv"), { sheetName: "Age Curves Data" });
for (const [sheetName] of sources) workbook.worksheets.getItem(sheetName).showGridLines = false;
summary.showGridLines = false;
workbook.worksheets.getItem("Age Curves Data").showGridLines = false;

const styleCsvSheet = (sheetName, tableName, widths, freezeCols = 2, wrapCols = []) => {
  const sheet = workbook.worksheets.getItem(sheetName);
  const used = sheet.getUsedRange();
  used.format.font = { name: "Aptos", size: 9, color: "#1F2937" };
  const rangeAddress = used.address.split("!").at(-1);
  sheet.tables.add(rangeAddress, true, tableName).style = "TableStyleMedium2";
  const match = rangeAddress.match(/:([A-Z]+)[0-9]+$/);
  const lastCol = match ? match[1] : "A";
  sheet.getRange(`A1:${lastCol}1`).format = {
    fill: "#17365D", font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
    rowHeight: 38, wrapText: true, verticalAlignment: "center",
  };
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(freezeCols);
  for (const [col, width] of Object.entries(widths)) sheet.getRange(`${col}:${col}`).format.columnWidth = width;
  for (const col of wrapCols) sheet.getRange(`${col}:${col}`).format.wrapText = true;
  return sheet;
};

const finalSelection = styleCsvSheet("Final Selection", "FinalSelectionTable", {
  A: 27, B: 16, C: 24, D: 11, E: 29, F: 38, G: 12, H: 10, I: 7, J: 12, K: 66,
  L: 13, M: 13, N: 11, O: 13, P: 13, Q: 13, R: 11, S: 13, T: 12, U: 17, V: 19,
  W: 17, X: 13, Y: 26, Z: 16, AA: 15, AB: 66, AC: 15, AD: 31, AE: 16, AF: 17, AG: 18, AH: 70,
}, 5, ["K", "AB", "AH"]);
finalSelection.getRange("L2:W5").format.numberFormat = "0.000";
finalSelection.getRange("W2:W5").format.numberFormat = "0.0%";
for (const col of ["X", "AC", "AG"]) {
  finalSelection.getRange(`${col}2:${col}5`).conditionalFormats.add("containsText", { text: "True", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });
  finalSelection.getRange(`${col}2:${col}5`).conditionalFormats.add("containsText", { text: "False", format: { fill: "#FEE2E2", font: { color: "#991B1B", bold: true } } });
}

const curves = styleCsvSheet("Age Curves", "AgeCurvesTable", {
  A: 28, B: 11, C: 12, D: 15, E: 15, F: 15, G: 15, H: 15, I: 20, J: 18, K: 15, L: 18, M: 29, N: 18, O: 21, P: 15, Q: 45,
}, 3, ["Q"]);
curves.getRange("D2:J11").format.numberFormat = "0.000";
curves.getRange("O2:O11").format.numberFormat = "0.0%";
curves.getRange("P2:P11").conditionalFormats.add("containsText", { text: "True", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });
curves.getRange("P2:P11").conditionalFormats.add("containsText", { text: "False", format: { fill: "#FFF7ED", font: { color: "#9A3412", bold: true } } });

const missing = styleCsvSheet("Missing Age", "MissingAgeTable", {
  A: 27, B: 70, C: 43, D: 70, E: 16, F: 20, G: 11, H: 28, I: 31, J: 16, K: 21, L: 20,
}, 2, ["B", "C", "D"]);
missing.getRange("J2:J6").format.numberFormat = "0.000";
missing.getRange("K2:K6").format.numberFormat = "0.0%";

const full = styleCsvSheet("Full Search", "FullSearchTable", {
  A: 29, B: 19, C: 26, D: 11, E: 29, F: 39, G: 13, H: 10, I: 7, J: 12, K: 75,
  L: 13, M: 13, N: 11, O: 13, P: 13, Q: 13, R: 11, S: 13, T: 13, U: 18, V: 21, W: 18, X: 13,
}, 6, ["K"]);
full.getRange("L2:W353").format.numberFormat = "0.000";
full.getRange("W2:W353").format.numberFormat = "0.0%";
full.getRange("X2:X353").conditionalFormats.add("containsText", { text: "True", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });

const foreign = styleCsvSheet("Foreign Test", "ForeignTestTable", {
  A: 11, B: 29, C: 12, D: 11, E: 21, F: 21, G: 23, H: 18, I: 19, J: 18, K: 12, L: 58, M: 18, N: 21, O: 41, P: 22, Q: 21, R: 18, S: 19,
}, 2, ["L", "O"]);
foreign.getRange("E2:J5").format.numberFormat = "0.000";
foreign.getRange("M2:M5").format.numberFormat = "0.000";

const expansion = styleCsvSheet("Foreign Expansion", "ForeignExpansionTable", {
  A: 11, B: 29, C: 12, D: 11, E: 29, F: 13, G: 10, H: 19, I: 19, J: 21, K: 19, L: 18, M: 18, N: 75,
}, 2, ["N"]);
expansion.getRange("H2:K5").format.numberFormat = "0.000";

const novel = styleCsvSheet("Novel Approaches", "NovelApproachesTable", {
  A: 39, B: 11, C: 29, D: 7, E: 13, F: 13, G: 11, H: 17, I: 19, J: 18, K: 16, L: 83, M: 12, N: 75,
}, 3, ["L", "N"]);
novel.getRange("E2:K23").format.numberFormat = "0.000";

const intervals = styleCsvSheet("Prediction Intervals", "PredictionIntervalsTable", {
  A: 11, B: 29, C: 14, D: 17, E: 21, F: 24, G: 18, H: 80, I: 85,
}, 2, ["H", "I"]);
intervals.getRange("D2:G5").format.numberFormat = "0.000";

const cases = styleCsvSheet("Contract Cases", "ContractCasesTable", {
  A: 27, B: 11, C: 15, D: 14, E: 13, F: 35, G: 16, H: 16, I: 20, J: 22, K: 22, L: 19, M: 21, N: 32, O: 84, P: 18, Q: 19, R: 36, S: 88,
}, 4, ["O", "S"]);
cases.getRange("G2:H6").format.numberFormat = "0.000";
for (const col of ["I", "J", "K", "L", "M"]) cases.getRange(`${col}2:${col}6`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';

const deviations = styleCsvSheet("Deviations", "DeviationsTable", { A: 34, B: 64, C: 90, D: 90, E: 18, F: 16 }, 1, ["B", "C", "D"]);
deviations.getRange("A2:F12").format.rowHeight = 52;
const validation = styleCsvSheet("Validation", "ValidationTable", { A: 48, B: 13, C: 42 }, 1);
validation.getRange("B2:B10").conditionalFormats.add("containsText", { text: "PASS", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });
validation.getRange("B2:B10").conditionalFormats.add("containsText", { text: "FAIL", format: { fill: "#FEE2E2", font: { color: "#991B1B", bold: true } } });

summary.getRange("A1:H1").merge();
summary.getRange("A1").values = [["Translation Model V2 — Full Search Review"]];
summary.getRange("A1:H1").format = { fill: "#17365D", font: { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" }, rowHeight: 42, verticalAlignment: "center" };
summary.getRange("A3:B3").values = [["Search scope", "Result"]];
summary.getRange("A4:A11").values = [["Domestic training players"], ["Actual source-age rows"], ["NPB player-seasons in curves"], ["Consecutive-season pairs"], ["Age curve candidates"], ["Curve × missing combinations"], ["Core model rows"], ["Validation checks"]];
summary.getRange("B4:B11").values = [[76], [23], [3083], [1786], [5], [11], [352], ["9/9 PASS"]];
summary.getRange("D3:H3").values = [["Role / target", "Selected approach", "LOOCV MAE", "Baseline MAE", "Decision"]];
summary.getRange("D4:D7").formulas = [["='Final Selection'!D2&\" / \"&'Final Selection'!E2"], ["='Final Selection'!D3&\" / \"&'Final Selection'!E3"], ["='Final Selection'!D4&\" / \"&'Final Selection'!E4"], ["='Final Selection'!D5&\" / \"&'Final Selection'!E5"]];
summary.getRange("E4:E7").formulas = [["='Final Selection'!A2&\" | \"&'Final Selection'!G2&\" | \"&'Final Selection'!H2"], ["='Final Selection'!A3&\" | \"&'Final Selection'!G3&\" | \"&'Final Selection'!H3"], ["='Final Selection'!A4&\" | \"&'Final Selection'!G4&\" | \"&'Final Selection'!H4"], ["='Final Selection'!A5&\" | \"&'Final Selection'!G5&\" | \"&'Final Selection'!H5"]];
summary.getRange("F4:F7").formulas = [["='Final Selection'!P2"], ["='Final Selection'!P3"], ["='Final Selection'!P4"], ["='Final Selection'!P5"]];
summary.getRange("G4:G7").formulas = [["='Final Selection'!U2"], ["='Final Selection'!U3"], ["='Final Selection'!U4"], ["='Final Selection'!U5"]];
summary.getRange("H4:H7").formulas = [["=IF('Final Selection'!AC2=\"True\",\"Baseline retained\",\"V2 age model\")"], ["=IF('Final Selection'!AC3=\"True\",\"Baseline retained\",\"V2 age model\")"], ["=IF('Final Selection'!AC4=\"True\",\"Baseline retained\",\"V2 age model\")"], ["=IF('Final Selection'!AC5=\"True\",\"Baseline retained\",\"V2 age model\")"]];
for (const range of ["A3:B3", "D3:H3"]) summary.getRange(range).format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" } };
summary.getRange("F4:G7").format.numberFormat = "0.000";
summary.getRange("A13:H17").merge();
summary.getRange("A13").values = [["Decision: three of four targets retain the original baseline under the one-SE simplicity rule. Batter cumulative 3-year WAR adopts quadratic age adjustment with observed/back-calculated-age flags (LOOCV MAE 3.059 → 2.424). This gain is useful but provisional because actual age and historical cohort are partially confounded. Foreign imports did not show a statistically detectable origin effect, yet expanded training did not improve domestic holdouts enough to adopt. All contract values remain preliminary pipeline checks, not accuracy claims."]];
summary.getRange("A13:H17").format = { fill: "#FFF7ED", font: { italic: true, color: "#7C2D12" }, wrapText: true, verticalAlignment: "center" };
summary.getRange("A1:H18").format.font = { name: "Aptos", size: 11, color: "#1F2937" };
summary.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
for (const [col, width] of Object.entries({ A: 32, B: 18, C: 3, D: 39, E: 48, F: 15, G: 15, H: 21 })) summary.getRange(`${col}:${col}`).format.columnWidth = width;
summary.freezePanes.freezeRows(1);

// Formula-backed curve chart: one compact panel for batters and one for pitchers.
summary.getRange("J2:O2").values = [["Age", "Linear", "Quadratic", "Piecewise", "KNN comp", "Bayesian partial pooling"]];
summary.getRange("Q2:V2").values = [["Age", "Linear", "Quadratic", "Piecewise", "KNN comp", "Bayesian partial pooling"]];
for (let age = 18; age <= 45; age++) {
  const row = age - 15;
  summary.getRange(`J${row}`).values = [[age]];
  summary.getRange(`Q${row}`).values = [[age]];
  const index = age - 17;
  for (let method = 0; method < 5; method++) {
    const batterStarts = [2, 30, 58, 86, 226];
    const pitcherStarts = [114, 142, 170, 198, 254];
    const sourceRowBatter = batterStarts[method] + (index - 1);
    const sourceRowPitcher = pitcherStarts[method] + (index - 1);
    const bCol = String.fromCharCode("K".charCodeAt(0) + method);
    const pCol = String.fromCharCode("R".charCodeAt(0) + method);
    summary.getRange(`${bCol}${row}`).formulas = [[`='Age Curves Data'!$D$${sourceRowBatter}`]];
    summary.getRange(`${pCol}${row}`).formulas = [[`='Age Curves Data'!$D$${sourceRowPitcher}`]];
  }
}

// Hidden curve-level source sheet is created from the full 280-row file because
// the user requested the actual shape, not only the age-20/25/30/35/40 summary.
const curveData = workbook.worksheets.getItem("Age Curves Data");
curveData.showGridLines = false;
curveData.getUsedRange().format.font = { name: "Aptos", size: 9 };
curveData.tables.add(curveData.getUsedRange().address.split("!").at(-1), true, "AgeCurvesDataTable").style = "TableStyleMedium2";
curveData.getRange("A1:I1").format = { fill: "#17365D", font: { bold: true, color: "#FFFFFF" }, rowHeight: 34, wrapText: true };
curveData.freezePanes.freezeRows(1);
for (const [col, width] of Object.entries({ A: 11, B: 29, C: 10, D: 18, E: 17, F: 20, G: 20, H: 16, I: 18 })) curveData.getRange(`${col}:${col}`).format.columnWidth = width;
curveData.getRange("D2:F281").format.numberFormat = "0.000";

const batterChart = summary.charts.add("line", summary.getRange("J2:O30"));
batterChart.title = "Batter age curves — NPB actual ages";
batterChart.titleTextStyle.fontSize = 12;
batterChart.hasLegend = true;
batterChart.yAxis = { minimumScale: 0.6, maximumScale: 1.02, numberFormatCode: "0.00" };
batterChart.xAxis = { axisType: "textAxis" };
batterChart.setPosition("J1", "P18");
const pitcherChart = summary.charts.add("line", summary.getRange("Q2:V30"));
pitcherChart.title = "Pitcher age curves — NPB actual ages";
pitcherChart.titleTextStyle.fontSize = 12;
pitcherChart.hasLegend = true;
pitcherChart.yAxis = { minimumScale: 0.6, maximumScale: 1.02, numberFormatCode: "0.00" };
pitcherChart.xAxis = { axisType: "textAxis" };
pitcherChart.setPosition("Q1", "W18");

const inspections = [];
for (const [sheetId, range] of [
  ["Summary", "A1:H17"], ["Final Selection", "A1:AH5"], ["Age Curves", "A1:Q11"],
  ["Missing Age", "A1:L6"], ["Full Search", "A1:X18"], ["Foreign Test", "A1:S5"],
  ["Foreign Expansion", "A1:N5"], ["Novel Approaches", "A1:N23"], ["Prediction Intervals", "A1:I5"],
  ["Contract Cases", "A1:S6"], ["Deviations", "A1:F12"], ["Validation", "A1:C10"], ["Age Curves Data", "A1:I18"],
]) {
  const result = await workbook.inspect({ kind: "table", sheetId, range, include: "values,formulas", tableMaxRows: 25, tableMaxCols: 40, maxChars: 16000 });
  inspections.push(result.ndjson);
}
const errorScan = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A", options: { useRegex: true, maxResults: 300 }, summary: "final formula error scan" });
inspections.push(errorScan.ndjson);

await fs.mkdir(previewDir, { recursive: true });
for (const [file, sheetName, range] of [
  ["summary_left.png", "Summary", "A1:H17"], ["summary_curves.png", "Summary", "J1:W18"],
  ["final_selection_left.png", "Final Selection", "A1:Q5"], ["final_selection_right.png", "Final Selection", "R1:AH5"],
  ["age_curves.png", "Age Curves", "A1:Q11"], ["missing_age.png", "Missing Age", "A1:L6"],
  ["full_search_left.png", "Full Search", "A1:L18"], ["full_search_right.png", "Full Search", "M1:X18"],
  ["foreign.png", "Foreign Test", "A1:S5"], ["foreign_expansion.png", "Foreign Expansion", "A1:N5"],
  ["novel.png", "Novel Approaches", "A1:N23"], ["intervals.png", "Prediction Intervals", "A1:I5"],
  ["contract_cases.png", "Contract Cases", "A1:S6"], ["deviations.png", "Deviations", "A1:F12"],
  ["validation.png", "Validation", "A1:C10"], ["curve_data.png", "Age Curves Data", "A1:I18"],
]) {
  const blob = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(`${previewDir}/${file}`, new Uint8Array(await blob.arrayBuffer()));
}

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
await fs.writeFile(`${outputPath}.inspect.ndjson`, inspections.join("\n") + "\n", "utf8");
for (const item of inspections) console.log(item);
console.log(outputPath);
