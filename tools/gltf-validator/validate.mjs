// Usage: node tools/gltf-validator/validate.mjs FILE.glb [REPORT.json]
import fs from "node:fs";
import validator from "gltf-validator";

const [file, reportPath] = process.argv.slice(2);
const report = await validator.validateBytes(new Uint8Array(fs.readFileSync(file)), {
  uri: file.split(/[\/]/).pop(),
  maxIssues: 0,
});
const { numErrors, numWarnings, numInfos, numHints } = report.issues;
if (reportPath) fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify({ validator: report.validatorVersion, numErrors, numWarnings, numInfos, numHints,
  messages: report.issues.messages.map((m) => `${m.severity} ${m.code} ${m.pointer ?? ""} ${m.message}`) }, null, 2));
process.exit(numErrors > 0 ? 1 : 0);
