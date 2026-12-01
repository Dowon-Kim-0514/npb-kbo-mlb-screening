import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const project = ".";
const outputDir = path.join(project, "outputs", "Model_2(contract_value_comp_based)");
const payload = JSON.parse(await fs.readFile(path.join(outputDir, "workbook_payload.json"), "utf8"));
const renderDir = path.join(outputDir, "review_renders");
await fs.mkdir(renderDir, { recursive: true });

const workbook = Workbook.create();
const navy = "#17324D";
const teal = "#0F766E";
const paleBlue = "#EAF2F8";
const paleGreen = "#E8F5E9";
const paleRed = "#FDECEC";
const lightGray = "#F3F4F6";
const dark = "#1A1A1A";
const border = "#D1D5DB";
const currencyFormat = '"$"#,##0;[Red]("$"#,##0);-';
const percentFormat = "0.0%";

function colLetter(index) {
  let n = index + 1;
  let out = "";
  while (n > 0) {
    const rem = (n - 1) % 26;
    out = String.fromCharCode(65 + rem) + out;
    n = Math.floor((n - 1) / 26);
  }
  return out;
}

function matrix(records) {
  if (!records || records.length === 0) return { headers: ["No data"], values: [["No data"]] };
  const headers = Object.keys(records[0]);
  const values = records.map((record) => headers.map((header) => record[header] ?? null));
  return { headers, values };
}

function styleTableSheet(sheet, headers, values, tableName, options = {}) {
  sheet.showGridLines = false;
  const rowCount = values.length + 1;
  const colCount = headers.length;
  const endCol = colLetter(colCount - 1);
  sheet.getRange(`A1:${endCol}${rowCount}`).values = [headers, ...values];
  sheet.getRange(`A1:${endCol}1`).format = {
    fill: navy,
    font: { bold: true, color: "#FFFFFF", size: 10 },
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "outside", style: "thin", color: border },
  };
  sheet.getRange(`A2:${endCol}${rowCount}`).format = {
    font: { color: dark, size: 10 },
    verticalAlignment: "center",
    borders: { insideHorizontal: { style: "thin", color: "#E5E7EB" } },
  };
  const table = sheet.tables.add(`A1:${endCol}${rowCount}`, true, tableName);
  table.style = "TableStyleMedium2";
  table.showBandedRows = true;
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(options.freezeColumns ?? 1);
  const used = sheet.getRange(`A1:${endCol}${Math.min(rowCount, 250)}`);
  used.format.autofitColumns();
  used.format.autofitRows();
  headers.forEach((header, index) => {
    const letter = colLetter(index);
    const lower = header.toLowerCase();
    let width = 16;
    if (lower.includes("player") || lower.includes("method") || lower.includes("fallback")) width = 22;
    if (lower === "check") width = 34;
    if (lower === "status" || lower === "unchanged") width = 12;
    if (lower === "path") width = 60;
    if (lower.includes("sha256")) width = 45;
    if (lower.includes("reason") || lower.includes("detail") || lower.includes("quantitative") || lower.includes("alternatives") || lower.includes("source")) width = 42;
    if (lower.includes("names")) width = 48;
    if (lower.includes("disclaimer") || lower.includes("json")) width = 45;
    sheet.getRange(`${letter}:${letter}`).format.columnWidth = width;
    if (lower.includes("usd") || lower.includes("guarantee")) {
      sheet.getRange(`${letter}2:${letter}${rowCount}`).format.numberFormat = currencyFormat;
    } else if (lower.includes("coverage") || lower.includes("rate")) {
      sheet.getRange(`${letter}2:${letter}${rowCount}`).format.numberFormat = percentFormat;
    } else if (lower.includes("correlation") || lower.includes("distance") || lower.includes("war") || lower.includes("score")) {
      sheet.getRange(`${letter}2:${letter}${rowCount}`).format.numberFormat = "0.000";
    }
    if (width >= 38 && !lower.includes("names") && !lower.includes("sha256")) {
      sheet.getRange(`${letter}2:${letter}${rowCount}`).format.wrapText = true;
    }
  });
  sheet.getRange(`A1:${endCol}${Math.min(rowCount, 80)}`).format.autofitRows();
  return { rowCount, colCount, endCol };
}

const summary = workbook.worksheets.add("Summary");
const overall = workbook.worksheets.add("Overall Comparison");
const sizeScreen = workbook.worksheets.add("Size Screen");
const methodScreen = workbook.worksheets.add("Method Screen");
const historical = workbook.worksheets.add("Historical 76");
const ranking = workbook.worksheets.add("2025 Ranking");
const cases = workbook.worksheets.add("Case Studies");
const compPool = workbook.worksheets.add("Comp Pool");
const deviations = workbook.worksheets.add("Deviations");
const checks = workbook.worksheets.add("Checks");
const sources = workbook.worksheets.add("Sources Audit");
const chartData = workbook.worksheets.add("Chart Data");

const overallData = matrix(payload.overall_comparison);
styleTableSheet(overall, overallData.headers, overallData.values, "OverallComparisonTable");
const sizeData = matrix(payload.size_comparison);
styleTableSheet(sizeScreen, sizeData.headers, sizeData.values, "SizeScreenTable");
const methodData = matrix(payload.distance_comparison);
styleTableSheet(methodScreen, methodData.headers, methodData.values, "MethodScreenTable");
const histData = matrix(payload.historical_76);
styleTableSheet(historical, histData.headers, histData.values, "Historical76Table", { freezeColumns: 3 });
const rankingData = matrix(payload.ranking_2025);
styleTableSheet(ranking, rankingData.headers, rankingData.values, "Ranking2025Table", { freezeColumns: 3 });
const caseData = matrix(payload.case_studies);
styleTableSheet(cases, caseData.headers, caseData.values, "CaseStudiesTable", { freezeColumns: 3 });
const poolData = matrix(payload.candidate_pool);
styleTableSheet(compPool, poolData.headers, poolData.values, "CompPoolTable", { freezeColumns: 2 });
const devData = matrix(payload.deviations);
styleTableSheet(deviations, devData.headers, devData.values, "DeviationsTable");
const checksData = matrix(payload.checks);
styleTableSheet(checks, checksData.headers, checksData.values, "ChecksTable");
const sourcesData = matrix(payload.preservation);
styleTableSheet(sources, sourcesData.headers, sourcesData.values, "SourcesAuditTable");

// Status formatting is formula-responsive and keeps black text on light backgrounds.
const checkStatusCol = checksData.headers.indexOf("status");
if (checkStatusCol >= 0) {
  const letter = colLetter(checkStatusCol);
  const statusRange = checks.getRange(`${letter}2:${letter}${checksData.values.length + 1}`);
  statusRange.conditionalFormats.add("containsText", { text: "PASS", format: { fill: paleGreen, font: { bold: true, color: dark } } });
  statusRange.conditionalFormats.add("containsText", { text: "FAIL", format: { fill: paleRed, font: { bold: true, color: dark } } });
}

summary.showGridLines = false;
summary.mergeCells("A1:P2");
summary.getRange("A1").values = [[payload.title]];
summary.getRange("A1:P2").format = {
  fill: navy,
  font: { bold: true, color: "#FFFFFF", size: 20 },
  verticalAlignment: "center",
  horizontalAlignment: "left",
};
summary.mergeCells("A3:P4");
summary.getRange("A3").values = [[payload.disclaimer]];
summary.getRange("A3:P4").format = {
  fill: "#FFF4CC",
  font: { color: dark, size: 10, italic: true },
  wrapText: true,
  verticalAlignment: "center",
};

summary.mergeCells("A6:H6");
summary.getRange("A6").values = [["Selected methodology"]];
summary.getRange("A6:H6").format = { fill: teal, font: { bold: true, color: "#FFFFFF", size: 12 } };
const configRows = Object.entries(payload.selected_config).map(([key, value]) => [key, value]);
summary.getRange(`A7:B${6 + configRows.length}`).values = configRows;
summary.getRange(`A7:A${6 + configRows.length}`).format = { fill: lightGray, font: { bold: true, color: dark } };
summary.getRange(`B7:B${6 + configRows.length}`).format = { font: { color: "#0000FF" } };
summary.getRange("A:B").format.columnWidth = 24;

const overallHeaders = overallData.headers;
const methodCol = colLetter(overallHeaders.indexOf("method"));
const widthCol = colLetter(overallHeaders.indexOf("median_interval_width_usd"));
const coverageCol = colLetter(overallHeaders.indexOf("coverage_rate"));
const corrCol = colLetter(overallHeaders.indexOf("spearman_rank_correlation"));
summary.getRange("J6:M6").values = [["Method", "Median width ($M)", "Coverage", "Spearman"]];
summary.getRange("J6:M6").format = { fill: teal, font: { bold: true, color: "#FFFFFF" } };
summary.getRange("J7:M7").formulas = [[
  `='Overall Comparison'!${methodCol}2`,
  `='Overall Comparison'!${widthCol}2/1000000`,
  `='Overall Comparison'!${coverageCol}2`,
  `='Overall Comparison'!${corrCol}2`,
]];
summary.getRange("J8:M8").formulas = [[
  `='Overall Comparison'!${methodCol}3`,
  `='Overall Comparison'!${widthCol}3/1000000`,
  `='Overall Comparison'!${coverageCol}3`,
  `='Overall Comparison'!${corrCol}3`,
]];
summary.getRange("J7:M8").format.font = { color: "#008000" };
summary.getRange("K7:K8").format.numberFormat = '"$"0.0';
summary.getRange("L7:M8").format.numberFormat = "0.0%";
summary.getRange("J:J").format.columnWidth = 35;
summary.getRange("K:M").format.columnWidth = 18;

chartData.showGridLines = false;
chartData.getRange("A1:D1").values = [["Method", "Median width ($M)", "Coverage", "Spearman"]];
chartData.getRange("A2:D3").formulas = [
  ["='Summary'!J7", "='Summary'!K7", "='Summary'!L7", "='Summary'!M7"],
  ["='Summary'!J8", "='Summary'!K8", "='Summary'!L8", "='Summary'!M8"],
];
chartData.getRange("F1:H1").values = [["Method", "Coverage", "Spearman"]];
chartData.getRange("F2:H3").formulas = [
  ["=A2", "=C2", "=D2"],
  ["=A3", "=C3", "=D3"],
];
chartData.getRange("A1:D1").format = { fill: navy, font: { bold: true, color: "#FFFFFF" } };
chartData.getRange("F1:H1").format = { fill: navy, font: { bold: true, color: "#FFFFFF" } };
chartData.getRange("A2:D3").format = { font: { color: "#008000" } };
chartData.getRange("F2:H3").format = { font: { color: "#008000" } };
chartData.getRange("B2:B3").format.numberFormat = '"$"0.0';
chartData.getRange("C2:D3").format.numberFormat = "0.0%";
chartData.getRange("G2:H3").format.numberFormat = "0.0%";
chartData.getRange("A:A").format.columnWidth = 38;
chartData.getRange("B:D").format.columnWidth = 20;
chartData.getRange("F:F").format.columnWidth = 38;
chartData.getRange("G:H").format.columnWidth = 20;
chartData.freezePanes.freezeRows(1);

const widthChart = summary.charts.add("bar", chartData.getRange("A1:B3"));
widthChart.title = "Median interval width fell materially ($M)";
widthChart.hasLegend = false;
widthChart.yAxis = { numberFormatCode: '"$"0.0' };
widthChart.setPosition("A15", "H31");
const qualityChart = summary.charts.add("bar", chartData.getRange("F1:H3"));
qualityChart.title = "Coverage and rank correlation";
qualityChart.hasLegend = true;
qualityChart.yAxis = { numberFormatCode: "0%", min: 0, max: 1 };
qualityChart.setPosition("I15", "P31");
summary.freezePanes.freezeRows(4);
summary.getRange("A1:P31").format.borders = { preset: "outside", style: "thin", color: border };

// Add a readable note above the largest tables without disturbing the source records.
ranking.getRange("A1:N1").format.font = { bold: true, color: "#FFFFFF", size: 10 };
historical.getRange("A1:M1").format.font = { bold: true, color: "#FFFFFF", size: 10 };

const overview = await workbook.inspect({
  kind: "workbook,sheet,table,drawing",
  maxChars: 12000,
  tableMaxRows: 4,
  tableMaxCols: 8,
});
await fs.writeFile(path.join(outputDir, "comp_based_review_inspection.ndjson"), overview.ndjson, "utf8");
const summaryInspect = await workbook.inspect({
  kind: "table",
  range: "Summary!A1:P31",
  include: "values,formulas",
  tableMaxRows: 31,
  tableMaxCols: 16,
  maxChars: 16000,
});
await fs.writeFile(path.join(outputDir, "comp_based_review_summary_inspect.ndjson"), summaryInspect.ndjson, "utf8");
const errorScan = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
await fs.writeFile(path.join(outputDir, "comp_based_review_formula_errors.ndjson"), errorScan.ndjson, "utf8");

const renderSpecs = [
  ["Summary", "A1:P31"],
  ["Overall Comparison", "A1:H5"],
  ["Size Screen", "A1:R10"],
  ["Method Screen", "A1:R8"],
  ["Historical 76", "A1:M25"],
  ["2025 Ranking", "A1:N25"],
  ["Case Studies", "A1:Q28"],
  ["Comp Pool", "A1:J25"],
  ["Deviations", "A1:F12"],
  ["Checks", "A1:C12"],
  ["Sources Audit", "A1:D20"],
  ["Chart Data", "A1:H5"],
];
for (const [sheetName, range] of renderSpecs) {
  const rendered = await workbook.render({ sheetName, range, scale: 1.2, format: "png" });
  const safeName = sheetName.replaceAll(" ", "_");
  await fs.writeFile(path.join(renderDir, `${safeName}.png`), new Uint8Array(await rendered.arrayBuffer()));
}

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outputDir, "comp_based_contract_value_review.xlsx"));
console.log(JSON.stringify({
  workbook: path.join(outputDir, "comp_based_contract_value_review.xlsx"),
  sheets: renderSpecs.map(([name]) => name),
  formulaErrorScan: errorScan.ndjson,
}, null, 2));
