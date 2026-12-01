import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = ".";
const outputDir = `${root}/outputs/npb_kbo_to_mlb_all_players_20260810`;
const csvPath = `${outputDir}/npb_kbo_to_mlb_all_confirmed_players.csv`;
const xlsxPath = `${outputDir}/npb_kbo_to_mlb_all_confirmed_players_review.xlsx`;
const previewDir = `${root}/workbook_work/previews/all_confirmed_players`;

const csvText = (await fs.readFile(csvPath, "utf8")).replace(/^\uFEFF/, "");
const workbook = await Workbook.fromCSV(csvText, { sheetName: "All Players" });
const data = workbook.worksheets.getItem("All Players");
const summary = workbook.worksheets.add("Summary");

for (const sheet of [data, summary]) {
  sheet.showGridLines = false;
}

const lastRow = 92;
data.getRange(`A1:AG${lastRow}`).format.font = { name: "Aptos", size: 9, color: "#1F2937" };
data.getRange("A1:AG1").format = {
  fill: "#17365D",
  font: { name: "Aptos", size: 9, bold: true, color: "#FFFFFF" },
  rowHeight: 42,
  verticalAlignment: "center",
  wrapText: true,
  borders: { preset: "doubleBottom", style: "thin", color: "#9FBAD0" },
};
data.freezePanes.freezeRows(1);
data.freezePanes.freezeColumns(2);
data.tables.add(`A1:AG${lastRow}`, true, "AllConfirmedPlayersTable").style = "TableStyleMedium2";

const widths = {
  A: 19, B: 20, C: 43, D: 12, E: 15, F: 26, G: 18, H: 13,
  I: 12, J: 11, K: 22, L: 15, M: 13, N: 16, O: 16, P: 20,
  Q: 16, R: 12, S: 13, T: 26, U: 24, V: 16, W: 18, X: 16,
  Y: 12, Z: 16, AA: 15, AB: 25, AC: 52, AD: 48, AE: 52, AF: 11, AG: 72,
};
for (const [column, width] of Object.entries(widths)) {
  data.getRange(`${column}:${column}`).format.columnWidth = width;
}
data.getRange(`A2:AG${lastRow}`).format.verticalAlignment = "top";
data.getRange(`C2:C${lastRow}`).format.wrapText = true;
data.getRange(`F2:F${lastRow}`).format.wrapText = true;
data.getRange(`AB2:AB${lastRow}`).format.wrapText = true;
data.getRange(`AG2:AG${lastRow}`).format.wrapText = true;
data.getRange(`V2:V${lastRow}`).format.numberFormat = "$#,##0.00";
data.getRange(`Z2:AA${lastRow}`).format.numberFormat = "$#,##0.00";
data.getRange(`I2:J${lastRow}`).format.numberFormat = "0";
data.getRange(`L2:L${lastRow}`).format.numberFormat = "0";
data.getRange(`Y2:Y${lastRow}`).format.numberFormat = "0";

for (const column of ["AC", "AD", "AE"]) {
  data.getRange(`${column}2:${column}${lastRow}`).format = {
    font: { color: "#0563C1", underline: true },
    wrapText: true,
    verticalAlignment: "top",
  };
}

data.getRange(`E2:E${lastRow}`).conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});
data.getRange(`E2:E${lastRow}`).conditionalFormats.add("containsText", {
  text: "False",
  format: { fill: "#F3F4F6", font: { color: "#4B5563" } },
});
data.getRange(`Q2:Q${lastRow}`).conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#FEF3C7", font: { bold: true, color: "#92400E" } },
});
data.getRange(`P2:P${lastRow}`).conditionalFormats.add("containsText", {
  text: "posting",
  format: { fill: "#DBEAFE", font: { bold: true, color: "#1E40AF" } },
});
data.getRange(`P2:P${lastRow}`).conditionalFormats.add("containsText", {
  text: "domestic_fa",
  format: { fill: "#DCFCE7", font: { color: "#166534" } },
});
data.getRange(`P2:P${lastRow}`).conditionalFormats.add("containsText", {
  text: "unknown",
  format: { fill: "#FFEDD5", font: { color: "#9A3412" } },
});
data.getRange(`N2:N${lastRow}`).conditionalFormats.add("containsText", {
  text: "False",
  format: { fill: "#FEE2E2", font: { color: "#991B1B" } },
});
data.getRange(`O2:O${lastRow}`).conditionalFormats.add("containsText", {
  text: "True",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});
data.getRange(`AF2:AF${lastRow}`).conditionalFormats.add("containsText", {
  text: "high",
  format: { fill: "#DCFCE7", font: { bold: true, color: "#166534" } },
});
data.getRange(`AF2:AF${lastRow}`).conditionalFormats.add("containsText", {
  text: "medium",
  format: { fill: "#FEF3C7", font: { bold: true, color: "#92400E" } },
});
data.getRange(`AF2:AF${lastRow}`).conditionalFormats.add("containsText", {
  text: "low",
  format: { fill: "#FEE2E2", font: { bold: true, color: "#991B1B" } },
});

summary.getRange("A1:H1").merge();
summary.getRange("A1").values = [["NPB/KBO → MLB Complete Player Master"]];
summary.getRange("A1:H1").format = {
  fill: "#17365D",
  font: { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" },
  rowHeight: 38,
  verticalAlignment: "center",
};
summary.getRange("A3:B3").values = [["Scope reconciliation", "Count"]];
summary.getRange("A4:A10").values = [
  ["Final union rows"],
  ["Confirmed in mapping"],
  ["Domestic-developed Asian cohort"],
  ["Successful-posting table rows"],
  ["Domestic + posting-table match"],
  ["Domestic, outside successful table"],
  ["Posting rows outside domestic cohort"],
];
summary.getRange("B4:B10").formulas = [
  [`=COUNTA('All Players'!$A$2:$A$${lastRow})`],
  [`=COUNTIF('All Players'!$D$2:$D$${lastRow},"True")`],
  [`=COUNTIF('All Players'!$E$2:$E$${lastRow},"True")`],
  [`=COUNTIF('All Players'!$Q$2:$Q$${lastRow},"True")`],
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$Q$2:$Q$${lastRow},"True")`],
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$Q$2:$Q$${lastRow},"False")`],
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"False",'All Players'!$Q$2:$Q$${lastRow},"True")`],
];

summary.getRange("D3:E3").values = [["Transfer mechanism (domestic cohort)", "Count"]];
summary.getRange("D4:D7").values = [["posting"], ["domestic_fa"], ["voluntary_retirement"], ["unknown"]];
summary.getRange("E4:E7").formulas = [
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$P$2:$P$${lastRow},D4)`],
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$P$2:$P$${lastRow},D5)`],
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$P$2:$P$${lastRow},D6)`],
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$P$2:$P$${lastRow},D7)`],
];

summary.getRange("G3:H3").values = [["Last Asia league (domestic cohort)", "Count"]];
summary.getRange("G4:G5").values = [["NPB"], ["KBO"]];
summary.getRange("H4:H5").formulas = [
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$H$2:$H$${lastRow},G4)`],
  [`=COUNTIFS('All Players'!$E$2:$E$${lastRow},"True",'All Players'!$H$2:$H$${lastRow},G5)`],
];

for (const range of ["A3:B3", "D3:E3", "G3:H3"]) {
  summary.getRange(range).format = { fill: "#D9EAF7", font: { bold: true, color: "#17365D" }, wrapText: true };
}
summary.getRange("A1:H14").format.font = { name: "Aptos", size: 11, color: "#1F2937" };
summary.getRange("A1:H1").format.font = { name: "Aptos Display", size: 18, bold: true, color: "#FFFFFF" };
summary.getRange("A:A").format.columnWidth = 36;
summary.getRange("B:B").format.columnWidth = 12;
summary.getRange("D:D").format.columnWidth = 34;
summary.getRange("E:E").format.columnWidth = 12;
summary.getRange("G:G").format.columnWidth = 32;
summary.getRange("H:H").format.columnWidth = 12;
summary.getRange("B4:B10").format.numberFormat = "0";
summary.getRange("E4:E7").format.numberFormat = "0";
summary.getRange("H4:H5").format.numberFormat = "0";
summary.getRange("A12:H14").merge();
summary.getRange("A12").values = [["The master preserves every domestic-developed confirmed player and every row in the supplied successful-posting tables. Two posting-table entries outside the 89-player domestic cohort remain in the file and are clearly flagged rather than deleted."]];
summary.getRange("A12:H14").format = {
  fill: "#FFF7ED",
  font: { italic: true, color: "#7C2D12" },
  wrapText: true,
  verticalAlignment: "center",
};
summary.freezePanes.freezeRows(1);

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
  sheetId: "All Players",
  range: "A1:Q10",
  include: "values,formulas",
  tableMaxRows: 10,
  tableMaxCols: 17,
  maxChars: 10000,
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
  ["all_players_left.png", "All Players", "A1:Q16"],
  ["all_players_right.png", "All Players", "R1:AG16"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1.2, format: "png" });
  await fs.writeFile(`${previewDir}/${fileName}`, new Uint8Array(await preview.arrayBuffer()));
}

await fs.mkdir(outputDir, { recursive: true });
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(xlsxPath);

console.log(inspectSummary.ndjson);
console.log(inspectData.ndjson);
console.log(errors.ndjson);
console.log(xlsxPath);
