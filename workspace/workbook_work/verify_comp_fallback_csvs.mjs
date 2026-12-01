import fs from "node:fs/promises";
import path from "node:path";
import { Workbook } from "@oai/artifact-tool";

const root = ".";
const output = path.join(root, "outputs/Model_2(contract_value_comp_fallback_fixed)");
const files = [
  "comp_count_interval_method_comparison.csv",
  "fallback_pattern_analysis.csv",
];

for (const file of files) {
  const csvText = await fs.readFile(path.join(output, file), "utf8");
  const workbook = await Workbook.fromCSV(csvText, { sheetName: "Data" });
  const sheet = workbook.worksheets.getItem("Data");
  const used = sheet.getUsedRange(true);
  used.format.autofitColumns();
  used.format.autofitRows();
  const header = sheet.getRangeByIndexes(0, 0, 1, used.columnCount);
  header.format = { fill: "#1A1A1A", font: { bold: true, color: "#FFFFFF" } };
  sheet.freezePanes.freezeRows(1);
  const previewRows = Math.min(25, used.rowCount);
  const previewCols = Math.min(18, used.columnCount);
  const previewRange = sheet.getRangeByIndexes(0, 0, previewRows, previewCols);
  const inspection = await workbook.inspect({
    kind: "table",
    range: `Data!${previewRange.address.split("!").at(-1)}`,
    include: "values,formulas",
    tableMaxRows: previewRows,
    tableMaxCols: previewCols,
    maxChars: 9000,
  });
  console.log(`FILE ${file}\n${inspection.ndjson}`);
  const render = await workbook.render({
    sheetName: "Data",
    range: previewRange.address.split("!").at(-1),
    scale: 1,
    format: "png",
  });
  await fs.writeFile(
    path.join("/tmp", `${file.replace(/\.csv$/i, "")}.png`),
    new Uint8Array(await render.arrayBuffer()),
  );
}
