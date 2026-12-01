import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const outputDir = `${root}/outputs/translation_model_20260810`;
const previewDir = `${root}/workbook_work/previews/translation_model`;
const outputPath = `${outputDir}/translation_model_review.xlsx`;
const readCsv = async (name) => (await fs.readFile(`${outputDir}/${name}`, "utf8")).replace(/^\uFEFF/, "");
const summaryJson = JSON.parse(await fs.readFile(`${outputDir}/modeling_summary.json`, "utf8"));

const workbook = await Workbook.fromCSV(await readCsv("model_performance_comparison.csv"), {
  sheetName: "Performance",
});
await workbook.fromCSV(await readCsv("layer_performance_summary.csv"), { sheetName: "Layer Summary" });
await workbook.fromCSV(await readCsv("pitcher_fip_vs_components_comparison.csv"), { sheetName: "FIP vs Components" });
await workbook.fromCSV(await readCsv("actual_vs_predicted_final_models.csv"), { sheetName: "Actual vs Predicted" });
await workbook.fromCSV(await readCsv("validation_case_studies.csv"), { sheetName: "Case Studies" });
await workbook.fromCSV(await readCsv("outlier_players.csv"), { sheetName: "Outliers" });
await workbook.fromCSV(await readCsv("shap_feature_importance.csv"), { sheetName: "SHAP" });
await workbook.fromCSV(await readCsv("model_validation_checks.csv"), { sheetName: "Validation" });
await workbook.fromCSV(await readCsv("methodological_deviations.csv"), { sheetName: "Deviations" });
const summary = workbook.worksheets.add("Summary");

const sheets = {
  performance: workbook.worksheets.getItem("Performance"),
  layers: workbook.worksheets.getItem("Layer Summary"),
  families: workbook.worksheets.getItem("FIP vs Components"),
  actual: workbook.worksheets.getItem("Actual vs Predicted"),
  cases: workbook.worksheets.getItem("Case Studies"),
  outliers: workbook.worksheets.getItem("Outliers"),
  shap: workbook.worksheets.getItem("SHAP"),
  validation: workbook.worksheets.getItem("Validation"),
  deviations: workbook.worksheets.getItem("Deviations"),
  summary,
};
for (const sheet of Object.values(sheets)) sheet.showGridLines = false;

const styleTable = ({ sheet, range, tableName, widths, freeze = 2 }) => {
  const lastColumn = range.match(/:([A-Z]+)[0-9]+$/)[1];
  sheet.getRange(range).format.font = { name: "Aptos", size: 9, color: "#1F2937" };
  sheet.tables.add(range, true, tableName).style = "TableStyleMedium2";
  sheet.getRange(`A1:${lastColumn}1`).format = {
    fill: "#17365D",
    font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
    rowHeight: 38,
    verticalAlignment: "center",
    wrapText: true,
  };
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(freeze);
  for (const [column, width] of Object.entries(widths)) {
    sheet.getRange(`${column}:${column}`).format.columnWidth = width;
  }
};

styleTable({
  sheet: sheets.performance,
  range: "A1:AE199",
  tableName: "PerformanceTable",
  freeze: 6,
  widths: {
    A: 11, B: 30, C: 38, D: 24, E: 13, F: 19, G: 9, H: 13, I: 52,
    J: 13, K: 13, L: 12, M: 13, N: 17, O: 17, P: 13, Q: 13, R: 12,
    S: 13, T: 17, U: 17, V: 14, W: 55, X: 55, Y: 17, Z: 17,
    AA: 23, AB: 23, AC: 22, AD: 18, AE: 55,
  },
});
sheets.performance.getRange("J2:V199").format.numberFormat = "0.000";
sheets.performance.getRange("AC2:AC199").format.numberFormat = "0.0%";
sheets.performance.getRange("AD2:AD199").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});
sheets.performance.getRange("I2:I199").format.wrapText = true;

styleTable({
  sheet: sheets.layers,
  range: "A1:J25",
  tableName: "LayerSummaryTable",
  freeze: 4,
  widths: { A: 11, B: 30, C: 24, D: 13, E: 20, F: 14, G: 14, H: 14, I: 13, J: 23 },
});
sheets.layers.getRange("F2:J25").format.numberFormat = "0.000";

styleTable({
  sheet: sheets.families,
  range: "A1:H5",
  tableName: "FamilyComparisonTable",
  freeze: 2,
  widths: { A: 30, B: 25, C: 16, D: 21, E: 18, F: 19, G: 16, H: 21 },
});
sheets.families.getRange("E2:G5").format.numberFormat = "0.000";
sheets.families.getRange("H2:H5").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } },
});

styleTable({
  sheet: sheets.actual,
  range: "A1:W229",
  tableName: "ActualPredictedTable",
  freeze: 5,
  widths: {
    A: 25, B: 11, C: 14, D: 12, E: 30, F: 39, G: 13, H: 13, I: 17,
    J: 15, K: 19, L: 15, M: 24, N: 15, O: 15, P: 24, Q: 15, R: 20,
    S: 19, T: 13, U: 15, V: 17, W: 56,
  },
});
sheets.actual.getRange("J2:O229").format.numberFormat = "0.000";
sheets.actual.getRange("W2:W229").format.wrapText = true;

styleTable({
  sheet: sheets.cases,
  range: "A1:K6",
  tableName: "CaseStudiesTable",
  freeze: 3,
  widths: { A: 25, B: 11, C: 29, D: 17, E: 15, F: 20, G: 21, H: 20, I: 16, J: 29, K: 55 },
});
sheets.cases.getRange("D2:F6").format.numberFormat = "0.000";
sheets.cases.getRange("I2:I6").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } },
});
sheets.cases.getRange("I2:I6").conditionalFormats.add("containsText", {
  text: "False",
  format: { fill: "#FEE2E2", font: { color: "#991B1B", bold: true } },
});
sheets.cases.getRange("K2:K6").format.wrapText = true;

styleTable({
  sheet: sheets.outliers,
  range: "A1:X11",
  tableName: "OutliersTable",
  freeze: 5,
  widths: {
    A: 25, B: 11, C: 14, D: 12, E: 29, F: 39, G: 13, H: 13, I: 17,
    J: 15, K: 18, L: 15, M: 22, N: 15, O: 15, P: 22, Q: 15, R: 20,
    S: 18, T: 13, U: 15, V: 17, W: 56, X: 58,
  },
});
sheets.outliers.getRange("J2:O11").format.numberFormat = "0.000";
sheets.outliers.getRange("W2:X11").format.wrapText = true;
sheets.outliers.getRange("O2:O11").conditionalFormats.add("dataBar", { color: "#D97706" });

styleTable({
  sheet: sheets.shap,
  range: "A1:I3",
  tableName: "ShapImportanceTable",
  freeze: 3,
  widths: { A: 11, B: 29, C: 26, D: 17, E: 14, F: 26, G: 48, H: 64, I: 16 },
});
sheets.shap.getRange("D2:F3").format.numberFormat = "0.000";
sheets.shap.getRange("G2:H3").format.wrapText = true;
// Formula-backed helper ranges keep the workbook-native charts auditable.
sheets.shap.getRange("K1:L1").values = [["Feature", "Mean |SHAP|"]];
sheets.shap.getRange("K2:L2").formulas = [["=C2", "=D2"]];
sheets.shap.getRange("N1:O1").values = [["Feature", "Mean |SHAP|"]];
sheets.shap.getRange("N2:O2").formulas = [["=C3", "=D3"]];
sheets.shap.getRange("K1:O2").format.font = { name: "Aptos", size: 9 };
sheets.shap.getRange("L2:L2").format.numberFormat = "0.000";
sheets.shap.getRange("O2:O2").format.numberFormat = "0.000";

const batterShapChart = sheets.shap.charts.add("bar", sheets.shap.getRange("K1:L2"));
batterShapChart.title = "Batter final model: mean absolute SHAP (wRC+ points)";
batterShapChart.titleTextStyle.fontSize = 12;
batterShapChart.hasLegend = false;
batterShapChart.xAxis = { axisType: "textAxis", textStyle: { fontSize: 10 } };
batterShapChart.yAxis = { numberFormatCode: "0.0" };
batterShapChart.setPosition("A5", "H14");

const pitcherShapChart = sheets.shap.charts.add("bar", sheets.shap.getRange("N1:O2"));
pitcherShapChart.title = "Pitcher final model: mean absolute SHAP (FIP runs)";
pitcherShapChart.titleTextStyle.fontSize = 12;
pitcherShapChart.hasLegend = false;
pitcherShapChart.xAxis = { axisType: "textAxis", textStyle: { fontSize: 10 } };
pitcherShapChart.yAxis = { numberFormatCode: "0.0" };
pitcherShapChart.setPosition("J5", "Q14");

styleTable({
  sheet: sheets.validation,
  range: "A1:D12",
  tableName: "ValidationTable",
  freeze: 1,
  widths: { A: 58, B: 12, C: 35, D: 35 },
});
sheets.validation.getRange("B2:B12").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } },
});
sheets.validation.getRange("B2:B12").conditionalFormats.add("containsText", {
  text: "False",
  format: { fill: "#FEE2E2", font: { color: "#991B1B", bold: true } },
});

styleTable({
  sheet: sheets.deviations,
  range: "A1:D8",
  tableName: "DeviationsTable",
  freeze: 1,
  widths: { A: 29, B: 48, C: 70, D: 82 },
});
sheets.deviations.getRange("B2:D8").format.wrapText = true;
sheets.deviations.getRange("A2:D8").format.rowHeight = 52;

summary.getRange("A1:H1").merge();
summary.getRange("A1").values = [["NPB/KBO → MLB Translation Model Review"]];
summary.getRange("A1:H1").format = {
  fill: "#17365D",
  font: { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" },
  rowHeight: 40,
  verticalAlignment: "center",
};
summary.getRange("A3:B3").values = [["Data / validation", "Result"]];
summary.getRange("A4:A10").values = [
  ["Mapped players"], ["Complete 3-year windows"], ["Right-censored windows"],
  ["Direct configurations"], ["Validation checks"], ["Named direction matches"],
  ["2025 prediction rows"],
];
summary.getRange("B4:B10").values = [
  [summaryJson.training_pairs], [summaryJson.complete_windows], [summaryJson.right_censored_windows],
  [summaryJson.direct_model_configurations],
  [`${summaryJson.validation_checks_passed}/${summaryJson.validation_checks_total}`],
  [`${summaryJson.case_study_direction_matches}/${summaryJson.case_study_rows}`],
  [summaryJson.current_2025_predictions],
];

summary.getRange("D3:H3").values = [["Primary model", "Target", "n", "5-fold MAE", "LOOCV MAE"]];
summary.getRange("D4:H5").values = summaryJson.primary_models.map((item) => [
  `${item.role}: ${item.family} | ${item.layer} | ${item.model}`,
  item.target,
  item.n,
  item.mae_5fold,
  item.mae_loocv,
]);
summary.getRange("D7:H7").values = [["Primary model", "LOOCV RMSE", "LOOCV R²", "Normalized MAE", "Decision"]];
summary.getRange("D8:H9").values = summaryJson.primary_models.map((item) => [
  item.role,
  item.rmse_loocv,
  item.r2_loocv,
  item.normalized_loocv_mae,
  "Retain baseline; richer layers were not stable across both CV schemes",
]);

for (const range of ["A3:B3", "D3:H3", "D7:H7"]) {
  summary.getRange(range).format = {
    fill: "#D9EAF7",
    font: { bold: true, color: "#17365D" },
  };
}
summary.getRange("F4:F5").format.numberFormat = "0";
summary.getRange("G4:H5").format.numberFormat = "0.000";
summary.getRange("E8:G9").format.numberFormat = "0.000";
summary.getRange("H8:H9").format.wrapText = true;
summary.getRange("D8:H9").format.rowHeight = 30;
summary.getRange("A12:H16").merge();
summary.getRange("A12").values = [[
  "Decision: the validated final models are deliberately simple. Batter wRC+ uses the final Asia league-wide tier score; pitcher FIP uses directly calculated formula FIP. The richer Process, Adjusted, Combined, tree, forest, boosting, and neural candidates did not improve both 5-fold and LOOCV consistently. These are research-screening predictions, not contract valuations.",
]];
summary.getRange("A12:H16").format = {
  fill: "#FFF7ED",
  font: { italic: true, color: "#7C2D12" },
  wrapText: true,
  verticalAlignment: "center",
};
summary.getRange("A1:H18").format.font = { name: "Aptos", size: 11, color: "#1F2937" };
summary.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
for (const [column, width] of Object.entries({ A: 31, B: 18, C: 3, D: 43, E: 30, F: 12, G: 16, H: 52 })) {
  summary.getRange(`${column}:${column}`).format.columnWidth = width;
}

const inspections = [];
for (const [sheetId, range] of [
  ["Summary", "A1:H16"],
  ["Performance", "A1:O18"],
  ["Layer Summary", "A1:J18"],
  ["FIP vs Components", "A1:H5"],
  ["Actual vs Predicted", "A1:M18"],
  ["Case Studies", "A1:K6"],
  ["Outliers", "A1:L11"],
  ["SHAP", "A1:I3"],
  ["Validation", "A1:D12"],
  ["Deviations", "A1:D8"],
]) {
  inspections.push(await workbook.inspect({
    kind: "table",
    sheetId,
    range,
    include: "values,formulas",
    tableMaxRows: 20,
    tableMaxCols: 16,
    maxChars: 12000,
  }));
}
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});

await fs.mkdir(previewDir, { recursive: true });
for (const [fileName, sheetName, range] of [
  ["summary.png", "Summary", "A1:H16"],
  ["performance_left.png", "Performance", "A1:O20"],
  ["performance_right.png", "Performance", "P1:AE20"],
  ["layers.png", "Layer Summary", "A1:J20"],
  ["families.png", "FIP vs Components", "A1:H5"],
  ["actual_left.png", "Actual vs Predicted", "A1:L20"],
  ["actual_right.png", "Actual vs Predicted", "M1:W20"],
  ["cases.png", "Case Studies", "A1:K6"],
  ["outliers_left.png", "Outliers", "A1:L11"],
  ["outliers_right.png", "Outliers", "M1:X11"],
  ["shap_table.png", "SHAP", "A1:I3"],
  ["shap_images.png", "SHAP", "A5:Q16"],
  ["validation.png", "Validation", "A1:D12"],
  ["deviations.png", "Deviations", "A1:D8"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.05, format: "png" });
  await fs.writeFile(`${previewDir}/${fileName}`, new Uint8Array(await preview.arrayBuffer()));
}

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);
for (const inspection of inspections) console.log(inspection.ndjson);
console.log(errors.ndjson);
console.log(outputPath);
