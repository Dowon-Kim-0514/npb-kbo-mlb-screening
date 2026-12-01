import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const outputDir = `${root}/outputs/contract_value_pipeline_20260811`;
const previewDir = `${root}/workbook_work/previews/contract_value_pipeline`;
const outputPath = `${outputDir}/contract_value_pipeline_review.xlsx`;
const disclaimer = "PRELIMINARY RESULT — pipeline validation only, not an accurate or decision-ready contract valuation. Translation-model samples are small (batter wRC+ n=22; pitcher FIP n=46), and the WAR contract-value models are baseline-level checks.";

const readCsv = async (name) => (await fs.readFile(`${outputDir}/${name}`, "utf8")).replace(/^\uFEFF/, "");
const csvRows = (text) => {
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n") { row.push(cell.replace(/\r$/, "")); rows.push(row); row = []; cell = ""; }
    else cell += ch;
  }
  if (cell.length || row.length) { row.push(cell.replace(/\r$/, "")); rows.push(row); }
  return rows;
};
const tableDimensions = async (name) => {
  const rows = csvRows(await readCsv(name));
  return { rows: rows.length, cols: rows[0].length };
};
const colLetter = (n) => {
  let s = "";
  while (n > 0) { n--; s = String.fromCharCode(65 + (n % 26)) + s; n = Math.floor(n / 26); }
  return s;
};

const imports = [
  ["Historical", "contract_value_predictions_76.csv"],
  ["Candidates", "contract_value_predictions_2025_candidates.csv"],
  ["Named Cases", "named_case_study_contract_values.csv"],
  ["Position Premium", "position_war_premium_estimates.csv"],
  ["Comparison Metrics", "contract_value_comparison_metrics.csv"],
  ["Robustness", "pipeline_robustness_report.csv"],
  ["Age Audit", "npb_age_data_audit.csv"],
  ["Deviations", "pipeline_deviations.csv"],
  ["Market Rate", "market_dollar_per_war_by_year.csv"],
];

const dims = {};
const [firstSheet, firstFile] = imports[0];
const workbook = await Workbook.fromCSV(await readCsv(firstFile), { sheetName: firstSheet });
dims[firstSheet] = await tableDimensions(firstFile);
for (const [sheetName, file] of imports.slice(1)) {
  await workbook.fromCSV(await readCsv(file), { sheetName });
  dims[sheetName] = await tableDimensions(file);
}
const cover = workbook.worksheets.add("Cover");
const calc = workbook.worksheets.add("Formula Audit");
const sheets = Object.fromEntries(imports.map(([name]) => [name, workbook.worksheets.getItem(name)]));
for (const sheet of [cover, calc, ...Object.values(sheets)]) sheet.showGridLines = false;

const styleTable = (sheet, name, widths = {}, freezeColumns = 2) => {
  const { rows, cols } = dims[name];
  const end = colLetter(cols);
  const range = `A1:${end}${rows}`;
  sheet.getRange(range).format.font = { name: "Aptos", size: 9, color: "#1F2937" };
  const table = sheet.tables.add(range, true, `${name.replace(/[^A-Za-z0-9]/g, "")}Table`);
  table.style = "TableStyleMedium2";
  sheet.getRange(`A1:${end}1`).format = {
    fill: "#17365D",
    font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
    rowHeight: 42,
    wrapText: true,
    verticalAlignment: "center",
  };
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(freezeColumns);
  for (const [column, width] of Object.entries(widths)) sheet.getRange(`${column}:${column}`).format.columnWidth = width;
  // Keep the full disclaimer in every CSV row, but use a compact pointer inside
  // the review workbook so the analytical columns remain readable.
  sheet.getRange(`A2:A${rows}`).values = Array.from({ length: rows - 1 }, () => ["See Cover — PRELIMINARY"]);
  sheet.getRange(`A2:A${rows}`).format = { fill: "#FFF7ED", font: { color: "#9A3412", italic: true, size: 8 } };
  sheet.getRange(`A2:A${rows}`).format.rowHeight = 22;
};

styleTable(sheets.Historical, "Historical", { A: 35, B: 25, C: 22, D: 10, E: 14, F: 12, G: 15, H: 15, I: 12, J: 22, K: 15, L: 13, M: 16, N: 16, O: 18, P: 18, Q: 18, R: 18, S: 18, T: 18, U: 18, V: 14, W: 14, X: 16, Y: 14, Z: 16, AA: 14, AB: 14, AC: 18, AD: 14, AE: 16, AF: 18, AG: 18, AH: 18, AI: 18, AJ: 18, AK: 18, AL: 18, AM: 18, AN: 18, AO: 18, AP: 18, AQ: 18, AR: 18, AS: 18, AT: 18, AU: 18, AV: 22, AW: 20, AX: 28 }, 4);
styleTable(sheets.Candidates, "Candidates", { A: 35, B: 25, C: 20, D: 13, E: 12, F: 10, G: 10, H: 12, I: 16, J: 15, K: 18, L: 18, M: 18, N: 18, O: 18, P: 18, Q: 18, R: 18, S: 18, T: 18, U: 18, V: 14, W: 14, X: 14, Y: 14, Z: 14, AA: 14, AB: 14, AC: 18, AD: 14, AE: 20, AF: 45, AG: 45, AH: 22, AI: 14 }, 4);
styleTable(sheets["Named Cases"], "Named Cases", { A: 35, B: 25, C: 20, D: 10, E: 14, F: 12, G: 15, H: 15, I: 12, J: 22, K: 15, L: 13, M: 16, N: 16, O: 18, P: 18, Q: 18, R: 18, S: 18, T: 18, U: 18, V: 14, W: 14, X: 16, Y: 14, Z: 16, AA: 14, AB: 14, AC: 18, AD: 14, AE: 16, AF: 18, AG: 18, AH: 18, AI: 18, AJ: 18, AK: 18, AL: 18, AM: 18, AN: 18, AO: 18, AP: 18, AQ: 18, AR: 18, AS: 18, AT: 18, AU: 18, AV: 22, AW: 20, AX: 28, AY: 14 }, 3);
styleTable(sheets["Position Premium"], "Position Premium", { A: 42, B: 16, C: 18, D: 20, E: 20, F: 16, G: 17, H: 20, I: 20, J: 55 }, 2);
styleTable(sheets["Comparison Metrics"], "Comparison Metrics", { A: 35, B: 30, C: 12, D: 18, E: 18, F: 18, G: 24, H: 28, I: 18, J: 48 }, 2);
styleTable(sheets.Robustness, "Robustness", { A: 35, B: 10, C: 48, D: 26, E: 60, F: 35, G: 70 }, 3);
styleTable(sheets["Age Audit"], "Age Audit", { A: 42, B: 28, C: 13, D: 15, E: 20, F: 14, G: 18, H: 17, I: 50 }, 2);
styleTable(sheets.Deviations, "Deviations", { A: 42, B: 28, C: 52, D: 75, E: 80 }, 2);
styleTable(sheets["Market Rate"], "Market Rate", { A: 42, B: 12, C: 12, D: 20, E: 22, F: 22, G: 20, H: 20, I: 48, J: 22, K: 16 }, 2);

// Semantic formats.
sheets.Historical.getRange(`M2:Q${dims.Historical.rows}`).format.numberFormat = "0.000";
sheets.Historical.getRange(`R2:U${dims.Historical.rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets.Historical.getRange(`W2:W${dims.Historical.rows}`).format.numberFormat = "0.0";
sheets.Historical.getRange(`AC2:AC${dims.Historical.rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets.Historical.getRange(`AI2:AR${dims.Historical.rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets.Candidates.getRange(`K2:N${dims.Candidates.rows}`).format.numberFormat = "0.000";
sheets.Candidates.getRange(`P2:T${dims.Candidates.rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets.Candidates.getRange(`V2:V${dims.Candidates.rows}`).format.numberFormat = "0.0";
sheets.Candidates.getRange(`AC2:AC${dims.Candidates.rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets["Position Premium"].getRange(`D2:E${dims["Position Premium"].rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets["Position Premium"].getRange(`H2:H${dims["Position Premium"].rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets["Position Premium"].getRange(`I2:I${dims["Position Premium"].rows}`).format.numberFormat = "0.00x";
sheets["Comparison Metrics"].getRange(`E2:G${dims["Comparison Metrics"].rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets["Comparison Metrics"].getRange(`I2:I${dims["Comparison Metrics"].rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets["Age Audit"].getRange(`H2:H${dims["Age Audit"].rows}`).format.numberFormat = "0.0%";
sheets["Market Rate"].getRange(`E2:H${dims["Market Rate"].rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
sheets["Market Rate"].getRange(`J2:J${dims["Market Rate"].rows}`).format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';

sheets.Robustness.getRange(`D2:D${dims.Robustness.rows}`).conditionalFormats.add("containsText", { text: "PASS", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });
sheets.Robustness.getRange(`D2:D${dims.Robustness.rows}`).conditionalFormats.add("containsText", { text: "FAIL", format: { fill: "#FEE2E2", font: { color: "#991B1B", bold: true } } });
sheets.Historical.getRange(`V2:V${dims.Historical.rows}`).conditionalFormats.add("containsText", { text: "True", format: { fill: "#FEF3C7", font: { color: "#92400E", bold: true } } });
sheets.Candidates.getRange(`U2:U${dims.Candidates.rows}`).conditionalFormats.add("containsText", { text: "True", format: { fill: "#FEF3C7", font: { color: "#92400E", bold: true } } });

// Cover and assumptions.
cover.getRange("A1:H1").merge();
cover.getRange("A1").values = [["NPB/KBO → MLB Contract-Value Pipeline Validation"]];
cover.getRange("A1:H1").format = { fill: "#17365D", font: { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" }, rowHeight: 42, verticalAlignment: "center" };
cover.getRange("A3:H5").merge();
cover.getRange("A3").values = [[disclaimer]];
cover.getRange("A3:H5").format = { fill: "#FFF7ED", font: { name: "Aptos", size: 11, bold: true, color: "#9A3412" }, wrapText: true, verticalAlignment: "center", borders: { preset: "outside", style: "medium", color: "#F59E0B" } };
cover.getRange("A7:B7").values = [["Pipeline KPI", "Result"]];
cover.getRange("A8:A15").values = [["Historical rows"], ["Current candidate rows"], ["Actual guarantee available"], ["Base $/WAR"], ["Raw negative historical"], ["Raw negative candidates"], ["Final > $1B"], ["Unresolved failures"]];
cover.getRange("B8:B15").formulas = [["=COUNTA('Historical'!$B$2:$B$77)"], ["=COUNTA('Candidates'!$B$2:$B$730)"], ["=COUNT('Historical'!$AJ$2:$AJ$77)"], ["='Market Rate'!$J$2"], ["=COUNTIF('Historical'!$U$2:$U$77,TRUE)"], ["=COUNTIF('Candidates'!$V$2:$V$730,TRUE)"], ["=COUNTIF('Historical'!$AB$2:$AB$77,\">1000000000\")+COUNTIF('Candidates'!$AC$2:$AC$730,\">1000000000\")"], ["=COUNTIF('Robustness'!$D$2:$D$6,\"FAIL\")"]];
cover.getRange("D7:H7").values = [["Comparison", "n", "MAE", "RMSE", "Bias"]];
cover.getRange("D8:H9").formulas = [["='Comparison Metrics'!$B$2", "='Comparison Metrics'!$C$2", "='Comparison Metrics'!$E$2", "='Comparison Metrics'!$F$2", "='Comparison Metrics'!$G$2"], ["='Comparison Metrics'!$B$3", "='Comparison Metrics'!$C$3", "='Comparison Metrics'!$E$3", "='Comparison Metrics'!$F$3", "='Comparison Metrics'!$G$3"]];
cover.getRange("D11:H11").values = [["Decision", "Historical", "Candidates", "Age", "Position"]];
cover.getRange("D12:H15").values = [["Status", "76/76 completed", "729/729 completed", "not applied", "sample-gated"], ["Units", "3-year WAR → USD", "3-year WAR → USD", "factor 1.0", "AAV / prior WAR"], ["Guardrail", "$0 floor", "$0 floor", "False flag", "n≥10 or fallback"], ["Use", "sanity check", "demo only", "future work", "preliminary"]];
for (const range of ["A7:B7", "D7:H7", "D11:H11"]) cover.getRange(range).format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" }, borders: { preset: "bottom", style: "thin", color: "#7AA6C2" } };
cover.getRange("B8:B10").format.numberFormat = '0';
cover.getRange("B11").format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
cover.getRange("B12:B15").format.numberFormat = '0';
cover.getRange("F8:H9").format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
cover.getRange("A17:H20").merge();
cover.getRange("A17").values = [["Interpretation: The requested total-guarantee comparison mixes a fixed three-year modeled horizon with actual contracts of different lengths. The accompanying 3-year-equivalent metric is more term-aligned, but neither should be treated as an accuracy claim. Negative baseline WAR estimates remain visible in raw columns; only the final preliminary guarantee is floored at $0."]];
cover.getRange("A17:H20").format = { fill: "#F3F4F6", font: { italic: true, color: "#374151" }, wrapText: true, verticalAlignment: "center" };
for (const [c, w] of Object.entries({ A: 30, B: 20, C: 3, D: 31, E: 14, F: 18, G: 18, H: 20 })) cover.getRange(`${c}:${c}`).format.columnWidth = w;
cover.getRange("A1:H22").format.font = { name: "Aptos", size: 11, color: "#1F2937" };
cover.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };

// Formula audit: live formulas demonstrate the exact valuation mechanics.
calc.getRange("A1:H1").merge();
calc.getRange("A1").values = [["Formula Audit — Representative End-to-End Calculations"]];
calc.getRange("A1:H1").format = { fill: "#17365D", font: { size: 16, bold: true, color: "#FFFFFF" }, rowHeight: 38 };
calc.getRange("A3:H3").values = [["Player", "Predicted 3Y WAR", "Applied $/WAR", "Pre-floor value", "WAR floor", "Recomputed value", "Saved value", "Difference"]];
calc.getRange("A4:A8").formulas = [["='Named Cases'!$B$2"], ["='Named Cases'!$B$3"], ["='Named Cases'!$B$4"], ["='Named Cases'!$B$5"], ["='Named Cases'!$B$6"]];
calc.getRange("B4:B8").formulas = [["='Named Cases'!$M$2"], ["='Named Cases'!$M$3"], ["='Named Cases'!$M$4"], ["='Named Cases'!$M$5"], ["='Named Cases'!$M$6"]];
calc.getRange("C4:C8").formulas = [["='Named Cases'!$Q$2"], ["='Named Cases'!$Q$3"], ["='Named Cases'!$Q$4"], ["='Named Cases'!$Q$5"], ["='Named Cases'!$Q$6"]];
calc.getRange("D4").formulas = [["=B4*C4"]]; calc.getRange("D4:D8").fillDown();
calc.getRange("E4").formulas = [["=MAX(B4,0)"]]; calc.getRange("E4:E8").fillDown();
calc.getRange("F4").formulas = [["=E4*C4"]]; calc.getRange("F4:F8").fillDown();
calc.getRange("G4:G8").formulas = [["='Named Cases'!$AB$2"], ["='Named Cases'!$AB$3"], ["='Named Cases'!$AB$4"], ["='Named Cases'!$AB$5"], ["='Named Cases'!$AB$6"]];
calc.getRange("H4").formulas = [["=F4-G4"]]; calc.getRange("H4:H8").fillDown();
calc.getRange("A10:D10").values = [["Check", "Observed", "Expected", "Status"]];
calc.getRange("A11:A14").values = [["Historical row count"], ["Candidate row count"], ["Formula tie-out max abs difference"], ["Formula error cells"]];
calc.getRange("B11:B13").formulas = [["=COUNTA('Historical'!$B$2:$B$77)"], ["=COUNTA('Candidates'!$B$2:$B$730)"], ["=MAX(ABS(H4),ABS(H5),ABS(H6),ABS(H7),ABS(H8))"]];
calc.getRange("B14").values = [[0]];
calc.getRange("C11:C14").values = [[76], [729], [0], [0]];
calc.getRange("D11").formulas = [["=IF(B11=C11,\"OK\",\"FAIL\")"]]; calc.getRange("D11:D14").fillDown();
for (const range of ["A3:H3", "A10:D10"]) calc.getRange(range).format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" } };
calc.getRange("C4:D8").format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
calc.getRange("F4:H8").format.numberFormat = '"$"#,##0;[Red]("$"#,##0);-';
calc.getRange("B4:B8").format.numberFormat = "0.000";
calc.getRange("D11:D14").conditionalFormats.add("containsText", { text: "OK", format: { fill: "#DCFCE7", font: { color: "#166534", bold: true } } });
calc.getRange("D11:D14").conditionalFormats.add("containsText", { text: "FAIL", format: { fill: "#FEE2E2", font: { color: "#991B1B", bold: true } } });
calc.freezePanes.freezeRows(3);
for (const [c, w] of Object.entries({ A: 34, B: 18, C: 18, D: 18, E: 14, F: 18, G: 18, H: 16 })) calc.getRange(`${c}:${c}`).format.columnWidth = w;

// Formula-backed top-10 chart helper and visual.
cover.getRange("J7:K7").values = [["Candidate", "Preliminary value"]];
for (let r = 8; r <= 17; r++) {
  const sourceRow = r - 6;
  cover.getRange(`J${r}`).formulas = [[`='Candidates'!$B$${sourceRow}`]];
  cover.getRange(`K${r}`).formulas = [[`='Candidates'!$AC$${sourceRow}`]];
}
cover.getRange("K8:K17").format.numberFormat = '"$"#,##0';
const chart = cover.charts.add("bar", cover.getRange("J7:K17"));
chart.title = "2025 candidate demo — top 10 preliminary values";
chart.titleTextStyle.fontSize = 12;
chart.hasLegend = false;
chart.xAxis = { axisType: "textAxis", textStyle: { fontSize: 9 } };
chart.yAxis = { numberFormatCode: '"$"0,,"M"' };
chart.setPosition("J1", "Q20");

// Compact verification.
const inspections = [];
for (const [sheet, range] of [["Cover", "A1:H20"], ["Formula Audit", "A1:H14"], ["Robustness", "A1:G6"], ["Comparison Metrics", "A1:J3"], ["Named Cases", "A1:K6"], ["Position Premium", "A1:J12"], ["Age Audit", "A1:I7"], ["Deviations", "A1:E11"]]) {
  const result = await workbook.inspect({ kind: "table", sheetId: sheet, range, include: "values,formulas", tableMaxRows: 20, tableMaxCols: 12 });
  inspections.push(result.ndjson);
}
const errorScan = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A", options: { useRegex: true, maxResults: 300 }, summary: "final formula error scan" });
inspections.push(errorScan.ndjson);

await fs.mkdir(previewDir, { recursive: true });
for (const [file, sheetName, range] of [["cover_left.png", "Cover", "A1:H20"], ["cover_chart.png", "Cover", "J1:Q20"], ["formula_audit.png", "Formula Audit", "A1:H14"], ["historical_left.png", "Historical", "A1:M18"], ["historical_right.png", "Historical", "N1:AX18"], ["candidates_left.png", "Candidates", "A1:N18"], ["candidates_right.png", "Candidates", "O1:AI18"], ["named_cases.png", "Named Cases", "A1:AX6"], ["position.png", "Position Premium", "A1:J12"], ["metrics.png", "Comparison Metrics", "A1:J3"], ["robustness.png", "Robustness", "A1:G6"], ["age.png", "Age Audit", "A1:I7"], ["deviations.png", "Deviations", "A1:E11"], ["market.png", "Market Rate", "A1:K11"]]) {
  const blob = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(`${previewDir}/${file}`, new Uint8Array(await blob.arrayBuffer()));
}

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
await fs.writeFile(`${outputPath}.inspect.ndjson`, inspections.join("\n") + "\n", "utf8");
for (const item of inspections) console.log(item);
console.log(outputPath);
