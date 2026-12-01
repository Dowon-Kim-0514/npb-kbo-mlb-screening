import fs from "node:fs/promises";
import { Workbook } from "@oai/artifact-tool";

const source = new URL("../outputs/Model_2(contract_value_comp_lower_bound_fixed)/lower_bound_method_comparison.csv", import.meta.url);
const csvText = await fs.readFile(source, "utf8");
const workbook = await Workbook.fromCSV(csvText, { sheetName: "Comparison" });
const sheet = workbook.worksheets.getItem("Comparison");
const used = sheet.getUsedRange();
used.format.font = { name: "Arial", size: 9, color: "#1A1A1A" };
sheet.getRange("A1:AJ1").format = {
  fill: "#17324D",
  font: { name: "Arial", size: 9, bold: true, color: "#FFFFFF" },
  wrapText: true,
};
sheet.freezePanes.freezeRows(1);
sheet.getRange("A1:AJ11").format.autofitColumns();
sheet.getRange("A1:AJ11").format.autofitRows();
const inspection = await workbook.inspect({
  kind: "table",
  range: "Comparison!A1:AJ11",
  include: "values,formulas",
  tableMaxRows: 11,
  tableMaxCols: 36,
  maxChars: 12000,
});
console.log(inspection.ndjson);
const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "formula error scan",
});
console.log(errors.ndjson);
const preview = await workbook.render({
  sheetName: "Comparison",
  range: "A1:T11",
  scale: 1.2,
  format: "png",
});
const cache = new URL("../.cache/", import.meta.url);
await fs.mkdir(cache, { recursive: true });
await fs.writeFile(new URL("lower_bound_method_comparison.png", cache), new Uint8Array(await preview.arrayBuffer()));
