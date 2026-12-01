import fs from "node:fs/promises";
import path from "node:path";
import { Workbook } from "@oai/artifact-tool";

const root = ".";
const output = path.join(root, "outputs", "Model_2(contract_value_comp_age_service)");
const preview = path.join(root, ".cache", "comp-age-service-csv-preview");
await fs.mkdir(preview, { recursive: true });

for (const file of [
  "comp_filter_order_comparison.csv",
  "comp_service_year_range_comparison.csv",
  "outlier_correction_review.csv",
]) {
  const text = await fs.readFile(path.join(output, file), "utf8");
  const workbook = await Workbook.fromCSV(text, { sheetName: "Data" });
  const inspection = await workbook.inspect({
    kind: "table",
    range: "Data!A1:N12",
    include: "values,formulas",
    tableMaxRows: 12,
    tableMaxCols: 14,
    maxChars: 6000,
  });
  const rendered = await workbook.render({
    sheetName: "Data",
    range: "A1:N12",
    scale: 1,
    format: "png",
  });
  await fs.writeFile(
    path.join(preview, `${file}.png`),
    new Uint8Array(await rendered.arrayBuffer()),
  );
  console.log(JSON.stringify({ file, inspection: inspection.ndjson.slice(0, 2000) }));
}
