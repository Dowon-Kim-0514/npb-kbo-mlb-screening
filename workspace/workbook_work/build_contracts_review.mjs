import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const outputDir = `${root}/outputs/npb_kbo_to_mlb_mapping_20260805`;
const csvPath = `${outputDir}/non_posted_domestic_players_contracts.csv`;
const auditPath = `${outputDir}/non_posted_domestic_players_contracts_audit.json`;
const xlsxPath = `${outputDir}/non_posted_domestic_players_contracts_review.xlsx`;
const previewDir = `${root}/workbook_work/previews`;

const csvText = await fs.readFile(csvPath, "utf8");
const audit = JSON.parse(await fs.readFile(auditPath, "utf8"));
const workbook = await Workbook.fromCSV(csvText, { sheetName: "Contracts" });
const contracts = workbook.worksheets.getItem("Contracts");
const summary = workbook.worksheets.add("Summary");
const auditSheet = workbook.worksheets.add("Audit");

for (const sheet of [contracts, summary, auditSheet]) {
  sheet.showGridLines = false;
}

const used = contracts.getUsedRange();
used.format.font = { name: "Aptos", size: 10, color: "#1F2937" };
contracts.getRange("A1:M1").format = {
  fill: "#17365D",
  font: { name: "Aptos", size: 10, bold: true, color: "#FFFFFF" },
  rowHeight: 32,
  verticalAlignment: "center",
  wrapText: true,
  borders: { preset: "doubleBottom", style: "thin", color: "#9FBAD0" },
};
contracts.freezePanes.freezeRows(1);
contracts.freezePanes.freezeColumns(1);
contracts.tables.add("A1:M52", true, "ContractResearchTable").style = "TableStyleMedium2";

const widths = {
  A: 19, B: 12, C: 13, D: 22, E: 13, F: 17, G: 15,
  H: 12, I: 18, J: 17, K: 52, L: 11, M: 74,
};
for (const [column, width] of Object.entries(widths)) {
  contracts.getRange(`${column}:${column}`).format.columnWidth = width;
}
contracts.getRange("A2:M52").format.verticalAlignment = "top";
contracts.getRange("K2:K52").format = {
  font: { color: "#0563C1", underline: true },
  wrapText: true,
  verticalAlignment: "top",
};
contracts.getRange("M2:M52").format.wrapText = true;
contracts.getRange("F2:G52").format.numberFormat = "$#,##0.00";
contracts.getRange("C2:C52").format.numberFormat = "0";
contracts.getRange("E2:E52").format.numberFormat = "0";
contracts.getRange("H2:H52").format.numberFormat = "0";
contracts.getRange("L2:L52").conditionalFormats.add("containsText", {
  text: "high",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});
contracts.getRange("L2:L52").conditionalFormats.add("containsText", {
  text: "medium",
  format: { fill: "#FEF3C7", font: { bold: true, color: "#92400E" } },
});
contracts.getRange("L2:L52").conditionalFormats.add("containsText", {
  text: "low",
  format: { fill: "#FEE2E2", font: { bold: true, color: "#991B1B" } },
});
contracts.getRange("I2:I52").conditionalFormats.add("containsText", {
  text: "unknown",
  format: { fill: "#FFEDD5", font: { color: "#9A3412" } },
});
contracts.getRange("E2:J52").conditionalFormats.add("containsText", {
  text: "NA",
  format: { fill: "#FFF7ED", font: { italic: true, color: "#9A3412" } },
});

auditSheet.getRange("A1:B11").values = [
  ["Metric", "Value"],
  ["Confirmed roster", audit.confirmed_total],
  ["Domestic developed", audit.domestic_developed_total],
  ["Posting-table matches", audit.posting_table_matches],
  ["Individual research targets", audit.research_targets],
  ["Output rows", audit.output_rows],
  ["High confidence", audit.confidence_counts.high ?? 0],
  ["Medium confidence", audit.confidence_counts.medium ?? 0],
  ["Low confidence", audit.confidence_counts.low ?? 0],
  ["Unknown mechanism", audit.mechanism_counts.unknown ?? 0],
  ["Rows with unresolved terms", audit.incomplete_contract_terms_count],
];
auditSheet.getRange("D1:F5").values = [
  ["Required special case", "Mechanism", "Result"],
  ["Kodai Senga", audit.special_cases["Kodai Senga"].mechanism, "International FA; not posted"],
  ["Chang-Yong Lim", audit.special_cases["Chang-Yong Lim"].mechanism, "NPB-to-MLB free-agent route; not posted"],
  ["Seunghwan Oh", audit.special_cases["Seunghwan Oh"].mechanism, "Free agent; no posting fee"],
  ["Dae-Ho Lee", audit.special_cases["Dae-Ho Lee"].mechanism, "NPB free agent; no posting fee"],
];
auditSheet.getRange("A1:B1").format = {
  fill: "#17365D",
  font: { bold: true, color: "#FFFFFF" },
};
auditSheet.getRange("D1:F1").format = {
  fill: "#17365D",
  font: { bold: true, color: "#FFFFFF" },
};
auditSheet.getRange("A1:F11").format.font = { name: "Aptos", size: 10 };
auditSheet.getRange("A:A").format.columnWidth = 29;
auditSheet.getRange("B:B").format.columnWidth = 15;
auditSheet.getRange("D:D").format.columnWidth = 23;
auditSheet.getRange("E:E").format.columnWidth = 18;
auditSheet.getRange("F:F").format.columnWidth = 42;
auditSheet.getRange("F2:F5").format.wrapText = true;
auditSheet.freezePanes.freezeRows(1);

summary.getRange("A1:F1").merge();
summary.getRange("A1").values = [["NPB/KBO → MLB First-Contract Research Review"]];
summary.getRange("A1:F1").format = {
  fill: "#17365D",
  font: { name: "Aptos Display", size: 17, bold: true, color: "#FFFFFF" },
  rowHeight: 34,
  verticalAlignment: "center",
};
summary.getRange("A3:B3").values = [["Scope reconciliation", "Count"]];
summary.getRange("A4:A7").values = [
  ["Confirmed roster"], ["Domestic developed"], ["Posting-table matches"], ["Individual research targets"],
];
summary.getRange("B4:B6").formulas = [
  ["='Audit'!B2"], ["='Audit'!B3"], ["='Audit'!B4"],
];
summary.getRange("B7").formulas = [["=COUNTA('Contracts'!$A$2:$A$52)"]];

summary.getRange("D3:E3").values = [["Confidence", "Count"]];
summary.getRange("D4:D6").values = [["high"], ["medium"], ["low"]];
summary.getRange("E4:E6").formulas = [
  ["=COUNTIF('Contracts'!$L$2:$L$52,D4)"],
  ["=COUNTIF('Contracts'!$L$2:$L$52,D5)"],
  ["=COUNTIF('Contracts'!$L$2:$L$52,D6)"],
];
summary.getRange("A9:B9").values = [["Quality-control item", "Count"]];
summary.getRange("A10:A11").values = [["Unknown mechanism"], ["Rows with unresolved terms"]];
summary.getRange("B10").formulas = [["=COUNTIF('Contracts'!$I$2:$I$52,\"unknown\")"]];
summary.getRange("B11").formulas = [["='Audit'!B11"]];

summary.getRange("A3:B3").format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" } };
summary.getRange("D3:E3").format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" } };
summary.getRange("A9:B9").format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" } };
summary.getRange("A1:F14").format.font = { name: "Aptos", size: 11 };
summary.getRange("A1:F1").format.font = { name: "Aptos Display", size: 17, bold: true, color: "#FFFFFF" };
summary.getRange("A:A").format.columnWidth = 31;
summary.getRange("B:B").format.columnWidth = 13;
summary.getRange("D:D").format.columnWidth = 15;
summary.getRange("E:E").format.columnWidth = 13;
summary.getRange("B4:B11").format.numberFormat = "0";
summary.getRange("E4:E6").format.numberFormat = "0";
summary.getRange("A13:F14").merge();
summary.getRange("A13").values = [["Numeric fields use announced/guaranteed amounts only. Conditional incentives, club options, and unresolved historical terms remain in notes or NA."]];
summary.getRange("A13:F14").format = {
  fill: "#FFF7ED",
  font: { italic: true, color: "#7C2D12" },
  wrapText: true,
  verticalAlignment: "center",
};

const confidenceChart = summary.charts.add("bar", summary.getRange("D3:E6"));
confidenceChart.title = "Research confidence distribution";
confidenceChart.hasLegend = false;
confidenceChart.yAxis = { numberFormatCode: "0" };
confidenceChart.setPosition("H2", "N14");

const checks = [];
checks.push(await workbook.inspect({
  kind: "table",
  sheetId: "Summary",
  range: "A1:E14",
  include: "values,formulas",
  tableMaxRows: 14,
  tableMaxCols: 5,
  maxChars: 6000,
}));
checks.push(await workbook.inspect({
  kind: "table",
  sheetId: "Contracts",
  range: "A1:M8",
  include: "values,formulas",
  tableMaxRows: 8,
  tableMaxCols: 13,
  maxChars: 8000,
}));
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});

await fs.mkdir(previewDir, { recursive: true });
for (const [sheetName, range] of [["Summary", "A1:N14"], ["Contracts", "A1:M16"], ["Audit", "A1:F11"]]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.4, format: "png" });
  await fs.writeFile(`${previewDir}/${sheetName.toLowerCase()}.png`, new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(xlsxPath);

console.log(checks[0].ndjson);
console.log(errors.ndjson);
console.log(xlsxPath);
