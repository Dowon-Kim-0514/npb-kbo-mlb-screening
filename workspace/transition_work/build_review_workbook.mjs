import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";


const root = process.cwd();
const outDir = path.join(root, "outputs", "npb_kbo_to_mlb_mapping_20260805");
const previewDir = path.join(outDir, "workbook_previews");
await fs.mkdir(previewDir, { recursive: true });

const csvSheets = [
  ["Confirmed", "npb_kbo_to_mlb_confirmed.csv"],
  ["Cross Asia", "cross_asia_transfer_players.csv"],
  ["Insufficient MLB", "insufficient_mlb_sample.csv"],
  ["Training Pairs", "translation_model_training_pairs.csv"],
  ["Training Selection", "training_selection_summary.csv"],
  ["Season Map", "npb_kbo_to_mlb_season_mapping.csv"],
  ["Reverse & Dual", "reverse_or_dual_career.csv"],
  ["Homonym Excluded", "homonym_excluded.csv"],
  ["Manual Review", "needs_manual_review.csv"],
  ["External Compare", "external_source_comparison.csv"],
  ["Spot Checks", "spot_check_10_players.csv"],
  ["Origin Validation", "origin_validation_checks.csv"],
  ["Pattern Validation", "pattern_validation_checks.csv"],
  ["QA", "qa_checks.csv"],
];

const [firstSheetName, firstFileName] = csvSheets[0];
const firstCsvText = (await fs.readFile(path.join(outDir, firstFileName), "utf8")).replace(/^\uFEFF/, "");
const workbook = await Workbook.fromCSV(firstCsvText, { sheetName: firstSheetName });
console.error(`stage: imported ${firstSheetName}`);
for (const [sheetName, fileName] of csvSheets.slice(1)) {
  const csvText = (await fs.readFile(path.join(outDir, fileName), "utf8")).replace(/^\uFEFF/, "");
  try {
    await workbook.fromCSV(csvText, { sheetName });
    console.error(`stage: imported ${sheetName}`);
  } catch (error) {
    console.error(`IMPORT_ERROR ${sheetName}: ${error?.message ?? String(error)}`);
    process.exit(1);
  }
}
console.error("stage: csv import complete");
const summary = workbook.worksheets.add("Summary");

const theme = {
  navy: "#17324D",
  blue: "#2F75B5",
  paleBlue: "#D9EAF7",
  teal: "#2A7F8E",
  green: "#DDEEDC",
  greenText: "#25643B",
  gold: "#D8A321",
  paleGold: "#F5E7B3",
  orange: "#F4B183",
  paleOrange: "#FCE4D6",
  red: "#F4CCCC",
  gray: "#E7E6E6",
  light: "#F5F7FA",
  ink: "#172033",
  muted: "#5B6573",
  white: "#FFFFFF",
};

const rowsBySheet = {};
const headersBySheet = {};
const columnLetter = (index) => {
  let value = index + 1;
  let output = "";
  while (value > 0) {
    value -= 1;
    output = String.fromCharCode(65 + (value % 26)) + output;
    value = Math.floor(value / 26);
  }
  return output;
};
for (const [sheetName] of csvSheets) {
  console.error(`stage: styling ${sheetName}`);
  const sheet = workbook.worksheets.getItem(sheetName);
  const used = sheet.getUsedRange(true);
  const values = used.values;
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  rowsBySheet[sheetName] = rows;
  headersBySheet[sheetName] = values[0]?.map((value) => String(value)) ?? [];
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  if (["Confirmed", "Cross Asia", "Insufficient MLB", "Training Pairs", "Reverse & Dual", "Homonym Excluded", "Manual Review"].includes(sheetName)) {
    sheet.freezePanes.freezeColumns(3);
  }
  used.format = {
    font: { name: "Aptos", size: 9, color: theme.ink },
    rowHeight: 18,
    verticalAlignment: "center",
  };
  used.format.autofitColumns();
  const header = used.getRow(0);
  header.format = {
    fill: theme.navy,
    font: { name: "Aptos Display", size: 9, bold: true, color: theme.white },
    rowHeight: 30,
    wrapText: true,
    verticalAlignment: "center",
  };
  for (let col = 0; col < cols; col += 1) {
    const columnRange = sheet.getRangeByIndexes(0, col, rows, 1);
    const headerValue = String(values[0][col] ?? "");
    let maxWidth = 26;
    if (/url|reason|note|source_type|years/i.test(headerValue)) maxWidth = 38;
    if (/player_name|asia_name|mlb_name|classification/i.test(headerValue)) maxWidth = 24;
    if (/year|gap|age|difference/i.test(headerValue)) maxWidth = 14;
    if (/true|false|status|tier|league|role|position/i.test(headerValue)) maxWidth = 19;
    if (columnRange.format.columnWidth > maxWidth) columnRange.format.columnWidth = maxWidth;
    if (columnRange.format.columnWidth < 9) columnRange.format.columnWidth = 9;
    if (/url|reason|note|source_type/i.test(headerValue)) columnRange.format.wrapText = true;
    if (/year|gap|age|difference/i.test(headerValue) && rows > 1) {
      sheet.getRangeByIndexes(1, col, rows - 1, 1).format.numberFormat = "0";
    }
  }
  if (rows > 1 && rows < 3000) {
    const lastColumn = String.fromCharCode(64 + Math.min(cols, 26));
    // Table styling is limited to the first 26 columns; wider analytical
    // sheets retain the same header/body theme without an overlapping table.
    if (cols <= 26) {
      const table = sheet.tables.add(`A1:${lastColumn}${rows}`, true, `${sheetName.replace(/[^A-Za-z0-9]/g, "")}Table`);
      table.style = "TableStyleMedium2";
    }
  }

  const headers = values[0]?.map((value) => String(value)) ?? [];
  const addTextRule = (headerName, text, fill, fontColor) => {
    const index = headers.indexOf(headerName);
    if (index < 0 || rows <= 1) return;
    const range = sheet.getRangeByIndexes(1, index, rows - 1, 1);
    range.conditionalFormats.add("containsText", {
      text,
      format: { fill, font: { bold: true, color: fontColor } },
    });
  };
  addTextRule("confidence_tier", "external_confirmed", theme.green, theme.greenText);
  addTextRule("confidence_tier", "high_internal", theme.paleBlue, theme.blue);
  addTextRule("confidence_tier", "manual_review", theme.paleOrange, "#9C4A00");
  addTextRule("external_status", "BOTH", theme.green, theme.greenText);
  addTextRule("external_status", "OUR_ONLY", theme.paleOrange, "#9C4A00");
  addTextRule("comparison_category", "EXTERNAL_ONLY", theme.red, "#9C1C1C");
  addTextRule("comparison_category", "OUR_ONLY", theme.paleOrange, "#9C4A00");
  addTextRule("comparison_category", "BOTH", theme.green, theme.greenText);
  addTextRule("transfer_class", "candidate_long_gap", theme.paleOrange, "#9C4A00");
  addTextRule("transfer_class", "signed_no_mlb_appearance", theme.paleOrange, "#9C4A00");
  addTextRule("player_origin_type", "domestic_developed", theme.green, theme.greenText);
  addTextRule("player_origin_type", "foreign_import_via_asia", theme.paleOrange, "#9C4A00");
  addTextRule("player_origin_type", "unknown", theme.red, "#9C1C1C");
  addTextRule("validation_passed", "True", theme.green, theme.greenText);
  addTextRule("validation_passed", "False", theme.red, "#9C1C1C");
  addTextRule("passed", "True", theme.green, theme.greenText);
  addTextRule("passed", "False", theme.red, "#9C1C1C");
  addTextRule("cross_asia_transfer", "True", theme.paleBlue, theme.blue);
  addTextRule("has_meaningful_mlb_sample", "True", theme.green, theme.greenText);
  addTextRule("has_meaningful_mlb_sample", "False", theme.paleOrange, "#9C4A00");
  addTextRule("translation_model_eligible", "True", theme.green, theme.greenText);
  addTextRule("source_season_in_integrated_data", "False", theme.red, "#9C1C1C");
}
console.error("stage: data sheet styling complete");

const trainingSelectionSheet = workbook.worksheets.getItem("Training Selection");
trainingSelectionSheet.getRange("A:A").format.columnWidth = 40;
trainingSelectionSheet.getRange("B:B").format.columnWidth = 12;
trainingSelectionSheet.getRange("C:C").format.columnWidth = 64;
trainingSelectionSheet.getUsedRange(true).format.wrapText = true;
trainingSelectionSheet.getUsedRange(true).format.autofitRows();

const patternValidationSheet = workbook.worksheets.getItem("Pattern Validation");
patternValidationSheet.getRange("A:A").format.columnWidth = 36;
patternValidationSheet.getRange("B:B").format.columnWidth = 12;
patternValidationSheet.getRange("C:D").format.columnWidth = 34;
patternValidationSheet.getRange("E:E").format.columnWidth = 58;
patternValidationSheet.getUsedRange(true).format.wrapText = true;
patternValidationSheet.getUsedRange(true).format.autofitRows();

const qaSheet = workbook.worksheets.getItem("QA");
qaSheet.getRange("A:A").format.columnWidth = 52;
qaSheet.getRange("B:B").format.columnWidth = 12;
qaSheet.getRange("C:C").format.columnWidth = 62;
qaSheet.getUsedRange(true).format.wrapText = true;
qaSheet.getUsedRange(true).format.autofitRows();

summary.showGridLines = false;
summary.freezePanes.freezeRows(4);
summary.getRange("A1:N2").merge();
summary.getRange("A1").values = [["NPB / KBO → MLB Transition Mapping"]];
summary.getRange("A1:N2").format = {
  fill: theme.navy,
  font: { name: "Aptos Display", size: 22, bold: true, color: theme.white },
  horizontalAlignment: "left",
  verticalAlignment: "center",
};
summary.getRange("A3:N3").merge();
summary.getRange("A3").values = [["Combined NPB/KBO chronology • role-specific MLB sample thresholds • translation-pair selection | Data through 2025"]];
summary.getRange("A3:N3").format = {
  fill: theme.paleBlue,
  font: { name: "Aptos", size: 10, italic: true, color: theme.navy },
  verticalAlignment: "center",
};

const confirmedHeaders = headersBySheet["Confirmed"];
const confirmedColumn = (name) => columnLetter(confirmedHeaders.indexOf(name));
const sourceLeagueColumn = confirmedColumn("source_league_for_translation");
const originTypeColumn = confirmedColumn("player_origin_type");
const crossAsiaColumn = confirmedColumn("cross_asia_transfer");
const meaningfulColumn = confirmedColumn("has_meaningful_mlb_sample");
const trainingColumn = confirmedColumn("translation_model_eligible");
const sourceAvailableColumn = confirmedColumn("source_season_in_integrated_data");
const transferClassColumn = confirmedColumn("transfer_class");
const patternHeaders = headersBySheet["Pattern Validation"];
const patternPassedColumn = columnLetter(patternHeaders.indexOf("passed"));

summary.getRange("A5:B5").values = [["KPI", "Value"]];
summary.getRange("A6:A16").values = [
  ["Confirmed unique players"],
  ["Cross-Asia transfers"],
  ["Meaningful MLB sample"],
  ["Insufficient MLB sample"],
  ["Translation training pairs"],
  ["Signed, no MLB appearance"],
  ["Source-season rows missing"],
  ["Reverse / dual careers"],
  ["Homonym exclusions"],
  ["Manual-review subset"],
  ["Required pattern checks"],
];
summary.getRange("B6:B16").formulas = [
  [`=COUNTA('Confirmed'!$A$2:$A$${rowsBySheet["Confirmed"]})`],
  [`=COUNTIF('Confirmed'!$${crossAsiaColumn}$2:$${crossAsiaColumn}$${rowsBySheet["Confirmed"]},TRUE)`],
  [`=COUNTIF('Confirmed'!$${meaningfulColumn}$2:$${meaningfulColumn}$${rowsBySheet["Confirmed"]},TRUE)`],
  [`=COUNTIF('Confirmed'!$${meaningfulColumn}$2:$${meaningfulColumn}$${rowsBySheet["Confirmed"]},FALSE)`],
  [`=COUNTIF('Confirmed'!$${trainingColumn}$2:$${trainingColumn}$${rowsBySheet["Confirmed"]},TRUE)`],
  [`=COUNTIF('Confirmed'!$${transferClassColumn}$2:$${transferClassColumn}$${rowsBySheet["Confirmed"]},"signed_no_mlb_appearance")`],
  [`=COUNTIF('Confirmed'!$${sourceAvailableColumn}$2:$${sourceAvailableColumn}$${rowsBySheet["Confirmed"]},FALSE)`],
  [`=COUNTA('Reverse & Dual'!$A$2:$A$${rowsBySheet["Reverse & Dual"]})`],
  [`=COUNTA('Homonym Excluded'!$A$2:$A$${rowsBySheet["Homonym Excluded"]})`],
  [`=COUNTA('Manual Review'!$A$2:$A$${rowsBySheet["Manual Review"]})`],
  [`=COUNTIF('Pattern Validation'!$${patternPassedColumn}$2:$${patternPassedColumn}$${rowsBySheet["Pattern Validation"]},TRUE)&"/${rowsBySheet["Pattern Validation"] - 1}"`],
];
console.error("stage: summary KPI formulas complete");

summary.getRange("D5:F5").values = [["League", "Candidates", "Benchmark"]];
summary.getRange("D6:D7").values = [["NPB"], ["KBO"]];
summary.getRange("E6:E7").formulas = [
  [`=COUNTIF('Confirmed'!$${sourceLeagueColumn}$2:$${sourceLeagueColumn}$${rowsBySheet["Confirmed"]},"NPB")`],
  [`=COUNTIF('Confirmed'!$${sourceLeagueColumn}$2:$${sourceLeagueColumn}$${rowsBySheet["Confirmed"]},"KBO")`],
];
summary.getRange("F6:F7").values = [[65], [28]];

summary.getRange("D10:E10").values = [["Origin group", "Count"]];
summary.getRange("D11:D14").values = [["NPB domestic"], ["NPB foreign"], ["KBO domestic"], ["KBO foreign"]];
summary.getRange("E11:E14").formulas = [
  [`=COUNTIFS('Confirmed'!$${sourceLeagueColumn}$2:$${sourceLeagueColumn}$${rowsBySheet["Confirmed"]},"NPB",'Confirmed'!$${originTypeColumn}$2:$${originTypeColumn}$${rowsBySheet["Confirmed"]},"domestic_developed")`],
  [`=COUNTIFS('Confirmed'!$${sourceLeagueColumn}$2:$${sourceLeagueColumn}$${rowsBySheet["Confirmed"]},"NPB",'Confirmed'!$${originTypeColumn}$2:$${originTypeColumn}$${rowsBySheet["Confirmed"]},"foreign_import_via_asia")`],
  [`=COUNTIFS('Confirmed'!$${sourceLeagueColumn}$2:$${sourceLeagueColumn}$${rowsBySheet["Confirmed"]},"KBO",'Confirmed'!$${originTypeColumn}$2:$${originTypeColumn}$${rowsBySheet["Confirmed"]},"domestic_developed")`],
  [`=COUNTIFS('Confirmed'!$${sourceLeagueColumn}$2:$${sourceLeagueColumn}$${rowsBySheet["Confirmed"]},"KBO",'Confirmed'!$${originTypeColumn}$2:$${originTypeColumn}$${rowsBySheet["Confirmed"]},"foreign_import_via_asia")`],
];

for (const address of ["A5:B5", "D5:F5", "D10:E10"]) {
  summary.getRange(address).format = {
    fill: theme.teal,
    font: { name: "Aptos Display", size: 10, bold: true, color: theme.white },
    rowHeight: 24,
  };
}
summary.getRange("A6:A16").format = { fill: theme.light, font: { name: "Aptos", size: 10, bold: true, color: theme.ink } };
summary.getRange("B6:B16").format = { fill: theme.white, font: { name: "Aptos Display", size: 12, bold: true, color: theme.blue }, horizontalAlignment: "center" };
summary.getRange("D6:F7").format = { font: { name: "Aptos", size: 10, color: theme.ink }, horizontalAlignment: "center" };
summary.getRange("D11:E14").format = { font: { name: "Aptos", size: 10, color: theme.ink } };
summary.getRange("E11:E14").format.horizontalAlignment = "center";

summary.getRange("A18:F18").merge();
summary.getRange("A18").values = [["Interpretation notes"]];
summary.getRange("A18:F18").format = { fill: theme.navy, font: { name: "Aptos Display", size: 11, bold: true, color: theme.white } };
summary.getRange("A19:F24").merge();
summary.getRange("A19").values = [[
  "• confirmed contains one row per player; verified signings with no MLB appearance remain flagged in the file.\n" +
  "• cross_asia_transfer combines NPB and KBO history before selecting the true last Asia season.\n" +
  "• Meaningful MLB sample: batter PA >= 50 or pitcher IP >= 20 in at least one season.\n" +
  "• Translation pairs require domestic_developed + meaningful MLB sample; foreign-via-Asia stays in confirmed.\n" +
  "• Chang-Yong Lim and Dae-Ho Lee have externally verified NPB chronology but missing integrated NPB source rows."
]];
summary.getRange("A19:F24").format = {
  fill: theme.light,
  font: { name: "Aptos", size: 10, color: theme.muted },
  wrapText: true,
  verticalAlignment: "top",
};

summary.getRange("A26:F26").merge();
summary.getRange("A26").values = [["Primary sources"]];
summary.getRange("A26:F26").format = { fill: theme.navy, font: { name: "Aptos Display", size: 11, bold: true, color: theme.white } };
summary.getRange("A27:F30").merge();
summary.getRange("A27").values = [[
  "MLB.com official signings: Woo-Suk Go, Suk-Min Yoon, Koyo Aoyagi\n" +
  "MLB.com career chronology: Chang-Yong Lim, Seunghwan Oh, Dae-Ho Lee\n" +
  "Baseball-Reference Posting System and country-born MLB rosters\n" +
  "Baseball-Reference individual player pages (Born field) for origin exceptions"
]];
summary.getRange("A27:F30").format = { fill: theme.paleBlue, font: { name: "Aptos", size: 9, color: theme.navy }, wrapText: true, verticalAlignment: "top" };

summary.getRange("A1:N2").format.font = { name: "Aptos Display", size: 22, bold: true, color: theme.white };
summary.getRange("A3:N3").format.font = { name: "Aptos", size: 10, italic: true, color: theme.navy };
summary.getRange("A:A").format.columnWidth = 27;
summary.getRange("B:B").format.columnWidth = 15;
summary.getRange("C:C").format.columnWidth = 3;
summary.getRange("D:D").format.columnWidth = 21;
summary.getRange("E:F").format.columnWidth = 14;
summary.getRange("G:N").format.columnWidth = 11;
summary.getRange("1:3").format.rowHeight = 26;

const leagueChart = summary.charts.add("bar", summary.getRange("D5:F7"));
leagueChart.title = "Translation Source League vs Benchmark";
leagueChart.hasLegend = true;
leagueChart.setPosition("G5", "N15");
const originChart = summary.charts.add("bar", summary.getRange("D10:E14"));
originChart.title = "Origin Classification Mix";
originChart.hasLegend = false;
originChart.setPosition("G17", "N30");
console.error("stage: summary and charts complete");

const previewSpecs = [
  ["Summary", "A1:N30", 1.2],
  ["Confirmed", "A1:S20", 0.9],
  ["Cross Asia", "A1:S12", 0.9],
  ["Insufficient MLB", "A1:S20", 0.9],
  ["Training Pairs", "A1:S20", 0.9],
  ["Training Selection", "A1:C8", 1.2],
  ["Season Map", "A1:N22", 0.9],
  ["Reverse & Dual", "A1:P20", 0.9],
  ["Homonym Excluded", "A1:S18", 0.9],
  ["Manual Review", "A1:S20", 0.9],
  ["External Compare", "A1:G22", 1.0],
  ["Spot Checks", "A1:I12", 1.1],
  ["Origin Validation", "A1:K16", 1.0],
  ["Pattern Validation", "A1:E7", 1.1],
  ["QA", "A1:C26", 1.2],
];
for (const [sheetName, range, scale] of previewSpecs) {
  console.error(`stage: rendering ${sheetName}`);
  const preview = await workbook.render({ sheetName, range, scale, format: "png" });
  await fs.writeFile(
    path.join(previewDir, `${sheetName.replaceAll(" ", "_").replaceAll("&", "and")}.png`),
    new Uint8Array(await preview.arrayBuffer()),
  );
}
console.error("stage: rendering complete");

const summaryInspect = await workbook.inspect({
  kind: "table",
  range: "'Summary'!A1:N30",
  include: "values,formulas",
  tableMaxRows: 30,
  tableMaxCols: 14,
  maxChars: 12000,
});
console.log(summaryInspect.ndjson.slice(0, 2500));
const confirmedInspect = await workbook.inspect({
  kind: "table",
  range: "'Confirmed'!A1:S12",
  include: "values,formulas",
  tableMaxRows: 12,
  tableMaxCols: 19,
  maxChars: 10000,
});
console.log(confirmedInspect.ndjson.slice(0, 2500));
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "workbook formula error scan",
});
console.log(errors.ndjson);

const output = await SpreadsheetFile.exportXlsx(workbook);
const outputPath = path.join(outDir, "NPB_KBO_to_MLB_transition_review.xlsx");
await output.save(outputPath);
console.log(JSON.stringify({ outputPath, previewDir }));
