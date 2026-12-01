import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";


const project = ".";
const outputDir = path.join(project, "outputs", "Model_2(contract_value_final)");
const payload = JSON.parse(
  await fs.readFile(path.join(outputDir, "workbook_payload.json"), "utf8"),
);

const workbook = Workbook.create();
const sheets = [
  "Overview",
  "Method Comparison",
  "Historical 76",
  "Ranking",
  "Case Studies",
  "Tier & Position",
  "Validation",
  "Deviations",
  "Sources",
];
for (const name of sheets) workbook.worksheets.add(name);

const colors = {
  navy: "#17365D",
  blue: "#2F75B5",
  lightBlue: "#D9EAF7",
  teal: "#0F6B78",
  green: "#E2F0D9",
  red: "#FCE4D6",
  amber: "#FFF2CC",
  gray: "#E7E6E6",
  lightGray: "#F5F7FA",
  white: "#FFFFFF",
  ink: "#1A1A1A",
  line: "#D0D7DE",
};

const disclaimer =
  "PRELIMINARY RESULT — pipeline validation and range ranking only; not a decision-ready contract offer.";

function colLetter(n) {
  let s = "";
  while (n > 0) {
    n -= 1;
    s = String.fromCharCode(65 + (n % 26)) + s;
    n = Math.floor(n / 26);
  }
  return s;
}

function recordsToMatrix(records, headers) {
  return records.map((record) => headers.map((header) => record[header] ?? null));
}

function addTitle(sheet, title, subtitle, endColumn) {
  sheet.showGridLines = false;
  sheet.getRange(`A1:${endColumn}1`).merge();
  sheet.getRange("A1").values = [[title]];
  sheet.getRange(`A1:${endColumn}1`).format = {
    fill: colors.navy,
    font: { bold: true, color: colors.white, size: 16 },
    verticalAlignment: "center",
  };
  sheet.getRange(`A1:${endColumn}1`).format.rowHeight = 28;
  sheet.getRange(`A2:${endColumn}2`).merge();
  sheet.getRange("A2").values = [[subtitle]];
  sheet.getRange(`A2:${endColumn}2`).format = {
    fill: colors.lightBlue,
    font: { color: colors.ink, italic: true, size: 10 },
    wrapText: true,
    verticalAlignment: "center",
  };
  sheet.getRange(`A2:${endColumn}2`).format.rowHeight = 34;
}

function styleHeader(sheet, range) {
  sheet.getRange(range).format = {
    fill: colors.blue,
    font: { bold: true, color: colors.white, size: 10 },
    wrapText: true,
    verticalAlignment: "center",
    horizontalAlignment: "center",
    borders: { preset: "all", style: "thin", color: colors.line },
  };
  sheet.getRange(range).format.rowHeight = 32;
}

function styleBody(sheet, range) {
  sheet.getRange(range).format = {
    font: { color: colors.ink, size: 10 },
    verticalAlignment: "center",
    borders: { preset: "all", style: "thin", color: colors.line },
  };
}

function addTierFormatting(range) {
  const styles = {
    S: { fill: "#FFE699", font: { bold: true, color: colors.ink } },
    A: { fill: "#BDD7EE", font: { bold: true, color: colors.ink } },
    B: { fill: "#E7E6E6", font: { bold: true, color: colors.ink } },
    C: { fill: "#FCE4D6", font: { bold: true, color: colors.ink } },
    D: { fill: "#F8CBAD", font: { bold: true, color: colors.ink } },
  };
  for (const [tier, format] of Object.entries(styles)) {
    range.conditionalFormats.add("cellIs", {
      operator: "equal",
      formula: `"${tier}"`,
      format,
    });
  }
}

function applyTierCellColors(sheet, column, startRow, tiers) {
  const styles = {
    S: { fill: "#FFE699", font: { bold: true, color: colors.ink } },
    A: { fill: "#BDD7EE", font: { bold: true, color: colors.ink } },
    B: { fill: "#E7E6E6", font: { bold: true, color: colors.ink } },
    C: { fill: "#FCE4D6", font: { bold: true, color: colors.ink } },
    D: { fill: "#F8CBAD", font: { bold: true, color: colors.ink } },
  };
  let runStart = 0;
  while (runStart < tiers.length) {
    let runEnd = runStart;
    while (runEnd + 1 < tiers.length && tiers[runEnd + 1] === tiers[runStart]) runEnd += 1;
    const first = startRow + runStart;
    const last = startRow + runEnd;
    sheet.getRange(`${column}${first}:${column}${last}`).format = styles[tiers[runStart]];
    runStart = runEnd + 1;
  }
}

function setWidths(sheet, widths) {
  for (let i = 0; i < widths.length; i += 1) {
    sheet.getRange(`${colLetter(i + 1)}:${colLetter(i + 1)}`).format.columnWidth = widths[i];
  }
}

// Overview
{
  const sheet = workbook.worksheets.getItem("Overview");
  addTitle(
    sheet,
    "Contract Value Final — Decision Review",
    `${disclaimer} Method A is retained; League Fit remains a separate decision signal.`,
    "O",
  );
  sheet.getRange("A4:B4").values = [["KPI", "Result"]];
  styleHeader(sheet, "A4:B4");
  sheet.getRange("A5:A10").values = [
    ["Historical model cohort"],
    ["Observed numeric guarantees"],
    ["2025 domestic ranking rows"],
    ["Foreign-roster matches excluded"],
    ["Selected method"],
    ["Failed validation checks"],
  ];
  sheet.getRange("B5").formulas = [["=COUNTA('Historical 76'!A6:A81)"]];
  sheet.getRange("B6").formulas = [["=COUNT('Historical 76'!Q6:Q81)"]];
  sheet.getRange("B7").formulas = [["=COUNTA(Ranking!A6:A712)"]];
  sheet.getRange("B8").values = [[payload.run_summary.foreign_roster_matches_removed]];
  sheet.getRange("B9").values = [[`Method ${payload.run_summary.selected_method}`]];
  sheet.getRange("B10").formulas = [["=COUNTIF(Validation!B5:B30,\"FAIL\")"]];
  styleBody(sheet, "A5:B10");
  sheet.getRange("A12:F12").merge();
  sheet.getRange("A12").values = [["Interpretation"]];
  sheet.getRange("A12:F12").format = {
    fill: colors.teal,
    font: { bold: true, color: colors.white, size: 11 },
  };
  sheet.getRange("A13:F16").merge();
  sheet.getRange("A13").values = [[
    "The final range converts v3 three-year cumulative WAR and its 90% jackknife interval using the existing position-specific $/WAR table. Negative WAR values are floored at $0 only at the dollar-conversion step. The range midpoint can therefore differ from the point estimate. Method B was tested but not selected because it increased horizon-aligned MAE despite a small coverage gain.",
  ]];
  sheet.getRange("A13:F16").format = {
    fill: colors.lightGray,
    font: { color: colors.ink, size: 10 },
    wrapText: true,
    verticalAlignment: "top",
    borders: { preset: "outside", style: "thin", color: colors.line },
  };
  sheet.getRange("A18:F18").values = [["Range component", "WAR input", "Dollar rule", "League Fit", "Reliability", "Use"]];
  styleHeader(sheet, "A18:F18");
  sheet.getRange("A19:F22").values = [
    ["Low", "90% lower", "max(WAR,0) × position $/WAR", "separate", "1.25× half-width if low", "downside"],
    ["Midpoint", "(low $ + high $)/2", "empirical ranking input", "separate", "inherits range", "rank/tier"],
    ["Point", "v3 point", "max(WAR,0) × position $/WAR", "separate", "unchanged", "central estimate"],
    ["High", "90% upper", "max(WAR,0) × position $/WAR", "separate", "1.25× half-width if low", "upside"],
  ];
  styleBody(sheet, "A19:F22");

  sheet.getRange("H25:I25").values = [["2025 player", "Range midpoint ($M)"]];
  for (let i = 0; i < 15; i += 1) {
    const row = 26 + i;
    const rankingRow = 6 + i;
    sheet.getRange(`H${row}:I${row}`).formulas = [[`=Ranking!B${rankingRow}`, `=Ranking!N${rankingRow}/1000000`]];
  }
  const chart = sheet.charts.add("bar", sheet.getRange("H25:I40"));
  chart.title = "Top 15 — Range Midpoint ($M)";
  chart.hasLegend = false;
  chart.setPosition("H4", "O22");
  chart.xAxis = { numberFormatCode: "$0.0" };

  setWidths(sheet, [25, 18, 20, 22, 20, 22, 3, 25, 18, 12, 12, 12, 12, 12, 12]);
  sheet.freezePanes.freezeRows(2);
}

// Method comparison
{
  const sheet = workbook.worksheets.getItem("Method Comparison");
  addTitle(sheet, "Method A vs Method B", `${disclaimer} Selection uses the horizon-aligned three-year-equivalent sanity check.`, "M");
  const headers = [...payload.metric_headers, "MAE delta vs same-metric Method A"];
  const displayHeaders = [
    "Method", "Actual contract metric", "n", "Within range n", "Within range rate", "MAE", "Median abs. error",
    "RMSE", "Spearman rank corr.", "Mean interval width", "Selected", "Selection reason", "MAE delta vs Method A",
  ];
  sheet.getRange(`A4:${colLetter(headers.length)}4`).values = [displayHeaders];
  styleHeader(sheet, `A4:${colLetter(headers.length)}4`);
  const matrix = recordsToMatrix(payload.metrics, payload.metric_headers);
  sheet.getRange(`A5:L${4 + matrix.length}`).values = matrix;
  for (let i = 0; i < matrix.length; i += 1) {
    const row = 5 + i;
    const baseRow = i % 2 === 0 ? row : row - 1;
    sheet.getRange(`M${row}`).formulas = [[`=F${row}-F${baseRow}`]];
  }
  styleBody(sheet, `A5:M${4 + matrix.length}`);
  sheet.getRange(`L5:L${4 + matrix.length}`).format.wrapText = true;
  sheet.getRange(`A5:M${4 + matrix.length}`).format.rowHeight = 44;
  sheet.getRange(`E5:E${4 + matrix.length}`).format.numberFormat = "0.0%";
  sheet.getRange(`F5:H${4 + matrix.length}`).format.numberFormat = "$#,##0";
  sheet.getRange(`I5:I${4 + matrix.length}`).format.numberFormat = "0.000";
  sheet.getRange(`J5:J${4 + matrix.length}`).format.numberFormat = "$#,##0";
  sheet.getRange(`M5:M${4 + matrix.length}`).format.numberFormat = "$#,##0;[Red]-$#,##0";
  sheet.getRange("A10:M12").merge();
  sheet.getRange("A10").values = [[payload.run_summary.selection_reason]];
  sheet.getRange("A10:M12").format = {
    fill: colors.amber,
    font: { bold: true, color: colors.ink, size: 10 },
    wrapText: true,
    verticalAlignment: "top",
  };
  setWidths(sheet, [14, 29, 8, 14, 15, 15, 17, 15, 15, 18, 12, 55, 19]);
  sheet.freezePanes.freezeRows(4);
}

// Historical 76
{
  const sheet = workbook.worksheets.getItem("Historical 76");
  addTitle(sheet, "Historical Translation Cohort — 76", `${disclaimer} Actual amounts are missing for 13 players and remain blank.`, "T");
  const displayHeaders = [
    "Player", "Role", "Asia league", "Last Asia season", "League Fit", "Fit reliability",
    "WAR low", "WAR point", "WAR high", "Position group", "$ / WAR", "Value low", "Range midpoint",
    "Value point", "Value high", "Tier", "Actual total guarantee", "Actual 3-year equivalent", "Cohort rank",
    "Actual 3-year within range?",
  ];
  sheet.getRange("A5:T5").values = [displayHeaders];
  styleHeader(sheet, "A5:T5");
  const matrix = recordsToMatrix(payload.historical, payload.historical_headers);
  sheet.getRange(`A6:S${5 + matrix.length}`).values = matrix;
  sheet.getRange("T6").formulas = [["=IF(ISNUMBER(R6),IF(AND(R6>=L6,R6<=O6),\"YES\",\"NO\"),\"NA\")"]];
  sheet.getRange(`T6:T${5 + matrix.length}`).fillDown();
  styleBody(sheet, `A6:T${5 + matrix.length}`);
  sheet.getRange(`E6:E${5 + matrix.length}`).format.numberFormat = "0.0";
  sheet.getRange(`G6:I${5 + matrix.length}`).format.numberFormat = "0.00";
  sheet.getRange(`K6:O${5 + matrix.length}`).format.numberFormat = "$#,##0";
  sheet.getRange(`Q6:R${5 + matrix.length}`).format.numberFormat = "$#,##0";
  addTierFormatting(sheet.getRange(`P6:P${5 + matrix.length}`));
  applyTierCellColors(sheet, "P", 6, payload.historical.map((r) => r.contract_value_tier));
  setWidths(sheet, [23, 11, 11, 13, 12, 14, 11, 11, 11, 14, 14, 15, 16, 15, 15, 8, 18, 18, 11, 16]);
  sheet.freezePanes.freezeRows(5);
  sheet.freezePanes.freezeColumns(1);
}

// Ranking
{
  const sheet = workbook.worksheets.getItem("Ranking");
  addTitle(sheet, "2025 NPB/KBO Domestic-Developed Ranking", `${disclaimer} Ranking includes only v3 forecast-eligible candidates and excludes positive 2025 foreign-roster matches.`, "R");
  const displayHeaders = [
    "Rank", "Player", "League", "Role", "League Fit", "Fit reliability", "Categories used",
    "WAR low", "WAR point", "WAR high", "Position group", "$ / WAR", "Value low", "Range midpoint",
    "Value point", "Value high", "Tier", "Origin confidence",
  ];
  sheet.getRange("A5:R5").values = [displayHeaders];
  styleHeader(sheet, "A5:R5");
  const matrix = recordsToMatrix(payload.ranking, payload.ranking_headers);
  sheet.getRange(`A6:R${5 + matrix.length}`).values = matrix;
  styleBody(sheet, `A6:R${5 + matrix.length}`);
  sheet.getRange(`E6:E${5 + matrix.length}`).format.numberFormat = "0.0";
  sheet.getRange(`H6:J${5 + matrix.length}`).format.numberFormat = "0.00";
  sheet.getRange(`L6:P${5 + matrix.length}`).format.numberFormat = "$#,##0";
  addTierFormatting(sheet.getRange(`Q6:Q${5 + matrix.length}`));
  applyTierCellColors(sheet, "Q", 6, payload.ranking.map((r) => r.contract_value_tier));
  setWidths(sheet, [8, 24, 10, 11, 12, 14, 12, 11, 11, 11, 14, 14, 15, 16, 15, 15, 8, 15]);
  sheet.freezePanes.freezeRows(5);
  sheet.freezePanes.freezeColumns(2);
}

// Case Studies
{
  const sheet = workbook.worksheets.getItem("Case Studies");
  addTitle(sheet, "Five Named Case Studies", `${disclaimer} Ohtani is pitcher-side only; total and horizon-aligned actual contracts are both shown.`, "P");
  const displayHeaders = [
    "Player", "Role", "Asia season", "WAR point", "League Fit", "Fit reliability", "A low", "A midpoint", "A high",
    "B factor", "B low", "B midpoint", "B high", "Actual total", "Actual 3-year eq.", "Interpretation note",
  ];
  sheet.getRange("A5:P5").values = [displayHeaders];
  styleHeader(sheet, "A5:P5");
  const matrix = recordsToMatrix(payload.cases, payload.case_headers);
  sheet.getRange(`A6:P${5 + matrix.length}`).values = matrix;
  styleBody(sheet, `A6:P${5 + matrix.length}`);
  sheet.getRange(`G6:I${5 + matrix.length}`).format.numberFormat = "$#,##0";
  sheet.getRange(`D6:E${5 + matrix.length}`).format.numberFormat = "0.00";
  sheet.getRange(`J6:J${5 + matrix.length}`).format.numberFormat = "0.000";
  sheet.getRange(`K6:O${5 + matrix.length}`).format.numberFormat = "$#,##0";
  sheet.getRange(`P6:P${5 + matrix.length}`).format.wrapText = true;
  sheet.getRange(`P6:P${5 + matrix.length}`).format.rowHeight = 54;
  setWidths(sheet, [22, 10, 12, 11, 12, 14, 14, 15, 14, 11, 14, 15, 14, 16, 16, 46]);
  sheet.freezePanes.freezeRows(5);
}

// Tier distribution and position rates
{
  const sheet = workbook.worksheets.getItem("Tier & Position");
  addTitle(sheet, "Tier Distribution & Position $/WAR", `${disclaimer} Tiers use empirical rank shares (10/20/40/20/10), never normal-distribution cutoffs.`, "G");
  const tierHeaders = ["Tier", "Count", "Cohort", "Observed share", "Target share"];
  sheet.getRange("A5:E5").values = [tierHeaders];
  styleHeader(sheet, "A5:E5");
  const tierRows = payload.tier_distribution.map((r) => [r.contract_value_tier, r.player_count, r.cohort, r.player_share, r.target_share]);
  sheet.getRange(`A6:E${5 + tierRows.length}`).values = tierRows;
  styleBody(sheet, `A6:E${5 + tierRows.length}`);
  sheet.getRange(`D6:E${5 + tierRows.length}`).format.numberFormat = "0.0%";
  addTierFormatting(sheet.getRange(`A6:A${5 + tierRows.length}`));
  applyTierCellColors(sheet, "A", 6, payload.tier_distribution.map((r) => r.contract_value_tier));

  const start = 8 + tierRows.length;
  sheet.getRange(`A${start}:F${start}`).values = [["Position group", "Sample n", "Sample sufficient", "Applied $/WAR", "Premium factor", "Application method"]];
  styleHeader(sheet, `A${start}:F${start}`);
  const positionRows = payload.position_rates.map((r) => [
    r.position_group,
    r.eligible_contract_sample_n,
    r.sample_sufficient,
    r.applied_dollar_per_war_usd,
    r.position_premium_factor_vs_league_value,
    r.application_method,
  ]);
  sheet.getRange(`A${start + 1}:F${start + positionRows.length}`).values = positionRows;
  styleBody(sheet, `A${start + 1}:F${start + positionRows.length}`);
  sheet.getRange(`D${start + 1}:D${start + positionRows.length}`).format.numberFormat = "$#,##0";
  sheet.getRange(`E${start + 1}:E${start + positionRows.length}`).format.numberFormat = "0.00x";
  sheet.getRange(`F${start + 1}:F${start + positionRows.length}`).format.wrapText = true;
  setWidths(sheet, [17, 12, 17, 16, 14, 52, 3]);
  sheet.freezePanes.freezeRows(5);
}

// Validation
{
  const sheet = workbook.worksheets.getItem("Validation");
  addTitle(sheet, "Validation Checks", `${disclaimer} PASS means the specified pipeline check executed as intended, not that contract predictions are accurate.`, "E");
  const headers = ["Check", "Status", "Observed", "Expected", "Detail"];
  sheet.getRange("A4:E4").values = [headers];
  styleHeader(sheet, "A4:E4");
  const rows = payload.validation.map((r) => [r.check, r.status, r.observed, r.expected, r.detail]);
  sheet.getRange(`A5:E${4 + rows.length}`).values = rows;
  styleBody(sheet, `A5:E${4 + rows.length}`);
  sheet.getRange(`A5:E${4 + rows.length}`).format.wrapText = true;
  sheet.getRange(`B5:B${4 + rows.length}`).conditionalFormats.add("cellIs", {
    operator: "equal",
    formula: '"PASS"',
    format: { fill: colors.green, font: { bold: true, color: colors.ink } },
  });
  sheet.getRange(`B5:B${4 + rows.length}`).conditionalFormats.add("cellIs", {
    operator: "equal",
    formula: '"FAIL"',
    format: { fill: colors.red, font: { bold: true, color: "#9C0006" } },
  });
  sheet.getRange(`B5:B${4 + rows.length}`).format = {
    fill: colors.green,
    font: { bold: true, color: colors.ink, size: 10 },
    verticalAlignment: "center",
    borders: { preset: "all", style: "thin", color: colors.line },
  };
  sheet.getRange(`A5:E${4 + rows.length}`).format.rowHeight = 52;
  setWidths(sheet, [34, 11, 34, 40, 72]);
  sheet.freezePanes.freezeRows(4);
}

// Deviations
{
  const sheet = workbook.worksheets.getItem("Deviations");
  addTitle(sheet, "Pipeline Deviations & Judgment Calls", `${disclaimer} Every non-trivial deviation is recorded with rationale and impact.`, "D");
  const headers = ["Item", "Decision", "Reason", "Impact"];
  sheet.getRange("A4:D4").values = [headers];
  styleHeader(sheet, "A4:D4");
  const rows = payload.deviations.map((r) => [r.item, r.decision, r.reason, r.impact]);
  sheet.getRange(`A5:D${4 + rows.length}`).values = rows;
  styleBody(sheet, `A5:D${4 + rows.length}`);
  sheet.getRange(`A5:D${4 + rows.length}`).format.wrapText = true;
  sheet.getRange(`A5:D${4 + rows.length}`).format.rowHeight = 56;
  setWidths(sheet, [30, 30, 70, 62]);
  sheet.freezePanes.freezeRows(4);
}

// Sources and preservation
{
  const sheet = workbook.worksheets.getItem("Sources");
  addTitle(sheet, "Sources, Origin Screen & Preservation", `${disclaimer} Source inputs are hash-checked before and after the final run.`, "D");
  sheet.getRange("A4:D4").values = [["Source / Input", "Before SHA-256", "After SHA-256", "Unchanged"]];
  styleHeader(sheet, "A4:D4");
  const preservationRows = payload.preservation.map((r) => [path.relative(project, r.path), r.sha256_before, r.sha256_after, r.unchanged]);
  sheet.getRange(`A5:D${4 + preservationRows.length}`).values = preservationRows;
  styleBody(sheet, `A5:D${4 + preservationRows.length}`);
  sheet.getRange(`A5:C${4 + preservationRows.length}`).format = {
    font: { color: colors.ink, size: 8 },
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "all", style: "thin", color: colors.line },
  };
  sheet.getRange(`A5:D${4 + preservationRows.length}`).format.rowHeight = 30;
  const originStart = 7 + preservationRows.length;
  sheet.getRange(`A${originStart}:D${originStart}`).values = [["League", "Origin type", "Ranking eligible", "Rows"]];
  styleHeader(sheet, `A${originStart}:D${originStart}`);
  const originRows = payload.origin_summary.map((r) => [r.source_league, r.player_origin_type, r.ranking_eligible, r.row_count]);
  sheet.getRange(`A${originStart + 1}:D${originStart + originRows.length}`).values = originRows;
  styleBody(sheet, `A${originStart + 1}:D${originStart + originRows.length}`);
  const urlStart = originStart + originRows.length + 3;
  sheet.getRange(`A${urlStart}:B${urlStart}`).values = [["Origin screen source", "URL"]];
  styleHeader(sheet, `A${urlStart}:B${urlStart}`);
  sheet.getRange(`A${urlStart + 1}:B${urlStart + 2}`).values = [
    ["NPB foreign roster — permanent end-of-2025 revision", "https://en.wikipedia.org/w/index.php?oldid=1328092301&title=List_of_current_foreign_Nippon_Professional_Baseball_players"],
    ["KBO 2025 foreign-player statistics roster", "https://mykbostats.com/players/foreign/2025"],
  ];
  styleBody(sheet, `A${urlStart + 1}:B${urlStart + 2}`);
  setWidths(sheet, [62, 55, 55, 12]);
  sheet.freezePanes.freezeRows(4);
}

await fs.mkdir(path.join(outputDir, "review_renders"), { recursive: true });

const inspect = await workbook.inspect({
  kind: "table",
  range: "Overview!A1:O40",
  include: "values,formulas",
  tableMaxRows: 40,
  tableMaxCols: 15,
  maxChars: 10000,
});
await fs.writeFile(path.join(outputDir, "contract_value_final_review_inspection.txt"), inspect.ndjson, "utf8");

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 300 },
  summary: "final formula error scan",
});
await fs.writeFile(path.join(outputDir, "contract_value_final_review_formula_errors.ndjson"), errors.ndjson, "utf8");

const renderSpecs = {
  Overview: "A1:O22",
  "Method Comparison": "A1:M12",
  "Historical 76": "A1:T25",
  Ranking: "A1:R30",
  "Case Studies": "A1:P10",
  "Tier & Position": "A1:G32",
  Validation: "A1:E17",
  Deviations: "A1:D14",
  Sources: "A1:D25",
};
for (const [sheetName, range] of Object.entries(renderSpecs)) {
  const blob = await workbook.render({ sheetName, range, scale: 1.25, format: "png" });
  const safe = sheetName.replaceAll(" ", "_").replaceAll("&", "and");
  await fs.writeFile(
    path.join(outputDir, "review_renders", `${safe}.png`),
    new Uint8Array(await blob.arrayBuffer()),
  );
}

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outputDir, "contract_value_final_review.xlsx"));

console.log(JSON.stringify({
  workbook: path.join(outputDir, "contract_value_final_review.xlsx"),
  sheets,
  renders: Object.keys(renderSpecs).length,
}, null, 2));
