import fs from "node:fs/promises";
import path from "node:path";
import { Workbook } from "@oai/artifact-tool";

const root = ".";
const output = path.join(root, "outputs/Model_2(contract_value_comp_high_value_fixed)");
const files = [
  "inflation_adjustment_method_comparison.csv",
  "comp_count_era_window_comparison.csv",
  "high_value_before_after_707.csv",
];

for (const file of files) {
  const csvText = await fs.readFile(path.join(output, file), "utf8");
  // The 707-row audit contains large JSON trace columns.  Import a bounded
  // preview for visual QA; row-count and schema checks are performed separately.
  const previewCsv = file === "high_value_before_after_707.csv"
    ? csvText.split(/\r?\n/).slice(0, 16).join("\n")
    : csvText;
  const workbook = await Workbook.fromCSV(previewCsv, { sheetName: "Data" });
  const sheet = workbook.worksheets.getItem("Data");
  const used = sheet.getUsedRange(true);
  used.format.autofitColumns();
  used.format.autofitRows();
  const header = sheet.getRangeByIndexes(0, 0, 1, used.columnCount);
  header.format = { fill: "#1A1A1A", font: { bold: true, color: "#FFFFFF" } };
  sheet.freezePanes.freezeRows(1);
  const previewRows = Math.min(15, used.rowCount);
  const previewCols = Math.min(12, used.columnCount);
  const previewRange = sheet.getRangeByIndexes(0, 0, previewRows, previewCols);
  const inspection = await workbook.inspect({
    kind: "table",
    range: `Data!${previewRange.address.split("!").at(-1)}`,
    include: "values,formulas",
    tableMaxRows: previewRows,
    tableMaxCols: previewCols,
    maxChars: 5000,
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
