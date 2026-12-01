import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";


const root = process.cwd();
const tierRoot = path.join(root, "Data_cleaning(tiering)");
const previewRoot = path.join(root, "analysis_work", "validation_workbook_previews");
await fs.mkdir(previewRoot, { recursive: true });

const sources = [
  ["Final QA", "_final_qa_checks.csv"],
  ["Hand Checks", "_hand_calculation_examples.csv"],
  ["Role Checks", "_pitcher_role_validation.csv"],
  ["KBO Samples", "_kbo_sample_sizes.csv"],
  ["Tier Duplication", "_tier_final_duplication_check.csv"],
];

const loadCsv = async (fileName) => (await fs.readFile(path.join(tierRoot, fileName), "utf8")).replace(/^\uFEFF/, "");
const firstText = await loadCsv(sources[0][1]);
const workbook = await Workbook.fromCSV(firstText, { sheetName: sources[0][0] });
for (const [sheetName, fileName] of sources.slice(1)) {
  const csvText = await loadCsv(fileName);
  await workbook.fromCSV(csvText, { sheetName });
}

for (const [sheetName] of sources) {
  const sheet = workbook.worksheets.getItem(sheetName);
  const used = sheet.getUsedRange(true);
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  used.format.font = { name: "Aptos", size: 10, color: "#172033" };
  used.format.rowHeight = 18;
  used.format.autofitColumns();
  used.format.wrapText = false;
  const header = used.getRow(0);
  header.format = {
    fill: "#17324D",
    font: { name: "Aptos Display", size: 10, bold: true, color: "#FFFFFF" },
    rowHeight: 24,
    verticalAlignment: "center",
  };
  const rows = used.values.length;
  const cols = used.values[0]?.length ?? 0;
  for (let col = 0; col < cols; col += 1) {
    const columnRange = sheet.getRangeByIndexes(0, col, rows, 1);
    if (columnRange.format.columnWidth > 28) columnRange.format.columnWidth = 28;
    if (columnRange.format.columnWidth < 10) columnRange.format.columnWidth = 10;
  }
  const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  const bytes = new Uint8Array(await preview.arrayBuffer());
  await fs.writeFile(path.join(previewRoot, `${sheetName.replaceAll(" ", "_")}.png`), bytes);
}

const check = await workbook.inspect({
  kind: "table",
  range: "'Final QA'!A1:C30",
  include: "values,formulas",
  tableMaxRows: 30,
  tableMaxCols: 8,
  maxChars: 6000,
});
console.log(check.ndjson);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});
console.log(errors.ndjson);

const output = await SpreadsheetFile.exportXlsx(workbook);
const outputPath = path.join(tierRoot, "validation_summary.xlsx");
await output.save(outputPath);
console.log(JSON.stringify({ outputPath, previewRoot }));
