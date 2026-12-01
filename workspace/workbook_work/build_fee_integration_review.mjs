import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const referenceDir = `${root}/Data_cleaning_2(with_fee)/_reference`;
const previewDir = `${root}/workbook_work/previews/fee_integration`;
const outputPath = `${referenceDir}/integration_validation_review.xlsx`;

const readText = async (name) => (await fs.readFile(`${referenceDir}/${name}`, "utf8")).replace(/^\uFEFF/, "");
const summaryJson = JSON.parse(await fs.readFile(`${referenceDir}/integration_validation_summary.json`, "utf8"));

const workbook = await Workbook.fromCSV(await readText("validation_checks.csv"), {
  sheetName: "Validation Checks",
});
await workbook.fromCSV(await readText("contract_expansion_spot_checks.csv"), {
  sheetName: "Expansion Checks",
});
await workbook.fromCSV(await readText("contract_type_spot_checks.csv"), {
  sheetName: "Type Checks",
});
await workbook.fromCSV(await readText("contract_match_rate_by_league_year.csv"), {
  sheetName: "Match Rates",
});
await workbook.fromCSV(await readText("unmatched_contract_seasons.csv"), {
  sheetName: "Unmatched Contracts",
});
await workbook.fromCSV(await readText("file_preservation_diff.csv"), {
  sheetName: "Preservation",
});
await workbook.fromCSV(await readText("service_time_ambiguous_homonyms.csv"), {
  sheetName: "Service Ambiguities",
});
await workbook.fromCSV(await readText("source_inventory.csv"), {
  sheetName: "Source Inventory",
});
const summary = workbook.worksheets.add("Summary");

const sheets = {
  validation: workbook.worksheets.getItem("Validation Checks"),
  expansion: workbook.worksheets.getItem("Expansion Checks"),
  types: workbook.worksheets.getItem("Type Checks"),
  rates: workbook.worksheets.getItem("Match Rates"),
  unmatched: workbook.worksheets.getItem("Unmatched Contracts"),
  preservation: workbook.worksheets.getItem("Preservation"),
  ambiguities: workbook.worksheets.getItem("Service Ambiguities"),
  inventory: workbook.worksheets.getItem("Source Inventory"),
  summary,
};

for (const sheet of Object.values(sheets)) {
  sheet.showGridLines = false;
}

const styleImported = ({ sheet, range, tableName, widths, freezeColumns = 1, percentColumn = null }) => {
  sheet.getRange(range).format.font = { name: "Aptos", size: 9, color: "#1F2937" };
  sheet.tables.add(range, true, tableName).style = "TableStyleMedium2";
  const header = range.replace(/[0-9]+:[A-Z]+[0-9]+$/, "1");
  const lastColumn = range.match(/:([A-Z]+)[0-9]+$/)?.[1] ?? "A";
  sheet.getRange(`A1:${lastColumn}1`).format = {
    fill: "#17365D",
    font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
    rowHeight: 36,
    verticalAlignment: "center",
    wrapText: true,
  };
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(freezeColumns);
  for (const [column, width] of Object.entries(widths)) {
    sheet.getRange(`${column}:${column}`).format.columnWidth = width;
  }
  if (percentColumn) {
    sheet.getRange(`${percentColumn}2:${percentColumn}${range.match(/[0-9]+$/)[0]}`).format.numberFormat = "0.0%";
  }
};

styleImported({
  sheet: sheets.validation,
  range: "A1:D12",
  tableName: "ValidationChecksTable",
  widths: { A: 47, B: 12, C: 34, D: 34 },
});
sheets.validation.getRange("B2:B12").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});
sheets.validation.getRange("B2:B12").conditionalFormats.add("containsText", {
  text: "False",
  format: { fill: "#FEE2E2", font: { bold: true, color: "#991B1B" } },
});

styleImported({
  sheet: sheets.expansion,
  range: "A1:I6",
  tableName: "ExpansionChecksTable",
  widths: { A: 24, B: 16, C: 19, D: 19, E: 55, F: 30, G: 18, H: 20, I: 11 },
  freezeColumns: 1,
});
sheets.expansion.getRange("E2:F6").format.wrapText = true;
sheets.expansion.getRange("G2:H6").format.numberFormat = "$#,##0.00";
sheets.expansion.getRange("I2:I6").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});

styleImported({
  sheet: sheets.types,
  range: "A1:O6",
  tableName: "TypeChecksTable",
  widths: {
    A: 24, B: 24, C: 10, D: 12, E: 23, F: 27, G: 24, H: 17,
    I: 17, J: 18, K: 22, L: 14, M: 22, N: 22, O: 22, P: 11,
  },
  freezeColumns: 4,
});
sheets.types.getRange("P2:P6").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});

styleImported({
  sheet: sheets.rates,
  range: "A1:G91",
  tableName: "MatchRatesTable",
  widths: { A: 11, B: 11, C: 18, D: 24, E: 26, F: 14, G: 58 },
  freezeColumns: 2,
  percentColumn: "F",
});
sheets.rates.getRange("G2:G91").format.wrapText = true;

styleImported({
  sheet: sheets.unmatched,
  range: "A1:I1212",
  tableName: "UnmatchedContractsTable",
  widths: { A: 11, B: 11, C: 15, D: 27, E: 27, F: 16, G: 24, H: 19, I: 37 },
  freezeColumns: 3,
});
sheets.unmatched.getRange("I2:I1212").conditionalFormats.add("containsText", {
  text: "outside_tiering_year_coverage",
  format: { fill: "#E5E7EB", font: { color: "#4B5563" } },
});
sheets.unmatched.getRange("I2:I1212").conditionalFormats.add("containsText", {
  text: "player_absent_or_name_unmatched",
  format: { fill: "#FFF7ED", font: { color: "#9A3412" } },
});

styleImported({
  sheet: sheets.preservation,
  range: "A1:K247",
  tableName: "PreservationTable",
  widths: { A: 34, B: 12, C: 12, D: 14, E: 14, F: 15, G: 24, H: 20, I: 19, J: 20, K: 22, L: 11 },
  freezeColumns: 1,
});
sheets.preservation.getRange("L2:L247").conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});

styleImported({
  sheet: sheets.ambiguities,
  range: "A1:H32",
  tableName: "ServiceAmbiguitiesTable",
  widths: { A: 27, B: 11, C: 13, D: 31, E: 20, F: 25, G: 18, H: 50 },
  freezeColumns: 3,
});
sheets.ambiguities.getRange("H2:H32").format.wrapText = true;
sheets.ambiguities.getRange("H2:H32").conditionalFormats.add("containsText", {
  text: "left_as_NA",
  format: { fill: "#FFF7ED", font: { color: "#9A3412" } },
});

styleImported({
  sheet: sheets.inventory,
  range: "A1:G62",
  tableName: "SourceInventoryTable",
  widths: { A: 28, B: 11, C: 55, D: 20, E: 13, F: 13, G: 68 },
  freezeColumns: 2,
});
sheets.inventory.getRange("G2:G62").format.wrapText = true;
sheets.inventory.getRange("D2:D62").conditionalFormats.add("containsText", {
  text: "missing_source_file",
  format: { fill: "#FFF7ED", font: { bold: true, color: "#9A3412" } },
});

summary.getRange("A1:H1").merge();
summary.getRange("A1").values = [["Data_cleaning_2(with_fee) Integration Review"]];
summary.getRange("A1:H1").format = {
  fill: "#17365D",
  font: { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" },
  rowHeight: 40,
  verticalAlignment: "center",
};
summary.getRange("A3:B3").values = [["Validation", "Result"]];
summary.getRange("A4:A9").values = [
  ["Overall status"],
  ["Checks passed"],
  ["Tiering data files"],
  ["Mirrored input files"],
  ["Preservation checks"],
  ["Service ambiguities left NA"],
];
summary.getRange("B4").values = [[summaryJson.validation.all_checks_pass ? "PASS" : "FAIL"]];
summary.getRange("B5").formulas = [["=COUNTIF('Validation Checks'!$B$2:$B$12,TRUE)&\"/\"&COUNTA('Validation Checks'!$A$2:$A$12)"]];
summary.getRange("B6:B9").values = [
  [summaryJson.tiering_files.data_csv_files],
  [summaryJson.tiering_files.mirrored_total_files_excluding_reference_outputs],
  [`${summaryJson.tiering_files.preservation_checks_passed}/${summaryJson.tiering_files.preservation_checks_total}`],
  [summaryJson.service_time.ambiguous_same_role_name_season_groups_left_na],
];

summary.getRange("D3:E3").values = [["Contract processing", "Result"]];
summary.getRange("D4:D10").values = [
  ["Core first-contract rows"],
  ["Cot's FA contract rows"],
  ["Contract-unit rows"],
  ["Expanded candidate rows"],
  ["Selected player-season rows"],
  ["1993-2025 match rate"],
  ["Unmatched in coverage"],
];
summary.getRange("E4:E10").values = [
  [summaryJson.source_inventory.core_contract_rows],
  [summaryJson.source_inventory.cots_free_agency_contract_rows_used],
  [summaryJson.contract_tables.contract_unit_rows],
  [summaryJson.contract_tables.expanded_all_candidate_rows],
  [summaryJson.contract_tables.contract_by_season_selected_rows],
  [summaryJson.contract_tables.match_rate_in_coverage],
  [summaryJson.contract_tables.contract_records_in_1993_2025_coverage - summaryJson.contract_tables.matched_contract_records_in_coverage],
];
summary.getRange("E9").format.numberFormat = "0.0%";

summary.getRange("G3:H3").values = [["Allowed sources used", "Result"]];
summary.getRange("G4:G9").values = [
  ["Cot's FA files"],
  ["Missing FA year"],
  ["Arbitration by-club files"],
  ["Service-time files"],
  ["MLS 6+ classified pre-arb"],
  ["Ohtani 2018 NA amount check"],
];
summary.getRange("H4:H9").values = [
  [summaryJson.source_inventory.cots_free_agency_files_used],
  [summaryJson.source_inventory.cots_free_agency_missing_years.join(", ")],
  [summaryJson.source_inventory.arbitration_files_used],
  [summaryJson.source_inventory.service_time_files_used],
  [summaryJson.classification.mls_6plus_pre_arb_errors],
  [summaryJson.validation.failed_checks.includes("ohtani_2018_market_contract_amounts_remain_na") ? "FAIL" : "PASS"],
];

for (const range of ["A3:B3", "D3:E3", "G3:H3"]) {
  summary.getRange(range).format = {
    fill: "#D9EAF7",
    font: { bold: true, color: "#17365D" },
  };
}
summary.getRange("B4").format = {
  fill: summaryJson.validation.all_checks_pass ? "#DCFCE7" : "#FEE2E2",
  font: { bold: true, color: summaryJson.validation.all_checks_pass ? "#166534" : "#991B1B" },
};
summary.getRange("H9").format = {
  fill: summaryJson.validation.failed_checks.includes("ohtani_2018_market_contract_amounts_remain_na") ? "#FEE2E2" : "#DCFCE7",
  font: { bold: true, color: summaryJson.validation.failed_checks.includes("ohtani_2018_market_contract_amounts_remain_na") ? "#991B1B" : "#166534" },
};
summary.getRange("A1:H18").format.font = { name: "Aptos", size: 11, color: "#1F2937" };
summary.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
for (const [column, width] of Object.entries({ A: 31, B: 18, C: 3, D: 31, E: 18, F: 3, G: 31, H: 19 })) {
  summary.getRange(`${column}:${column}`).format.columnWidth = width;
}
summary.getRange("A12:H16").merge();
summary.getRange("A12").values = [[
  "Interpretation: market_fa_contract overrides service-time eligibility. Otherwise, arbitration-file membership is checked first; remaining rows use MLS < 3 (pre_arb), 3-<6 (arbitration), and >= 6 (free_agent_eligible). NPB/KBO contract and MLS fields remain NA. Same-name MLS conflicts that cannot be resolved within the hitter/pitcher role are intentionally left NA.",
]];
summary.getRange("A12:H16").format = {
  fill: "#FFF7ED",
  font: { italic: true, color: "#7C2D12" },
  wrapText: true,
  verticalAlignment: "center",
};

const inspections = [];
for (const [sheetId, range] of [
  ["Summary", "A1:H16"],
  ["Validation Checks", "A1:D12"],
  ["Expansion Checks", "A1:I6"],
  ["Type Checks", "A1:O6"],
  ["Match Rates", "A1:G18"],
  ["Unmatched Contracts", "A1:I18"],
  ["Preservation", "A1:K18"],
  ["Service Ambiguities", "A1:H18"],
  ["Source Inventory", "A1:G18"],
]) {
  inspections.push(await workbook.inspect({
    kind: "table",
    sheetId,
    range,
    include: "values,formulas",
    tableMaxRows: 20,
    tableMaxCols: 16,
    maxChars: 10000,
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
  ["validation.png", "Validation Checks", "A1:D12"],
  ["expansion.png", "Expansion Checks", "A1:I6"],
  ["types.png", "Type Checks", "A1:O6"],
  ["rates.png", "Match Rates", "A1:G20"],
  ["unmatched.png", "Unmatched Contracts", "A1:I20"],
  ["preservation.png", "Preservation", "A1:K20"],
  ["ambiguities.png", "Service Ambiguities", "A1:H20"],
  ["inventory.png", "Source Inventory", "A1:G20"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.1, format: "png" });
  await fs.writeFile(`${previewDir}/${fileName}`, new Uint8Array(await preview.arrayBuffer()));
}

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);

for (const inspection of inspections) console.log(inspection.ndjson);
console.log(errors.ndjson);
console.log(outputPath);
