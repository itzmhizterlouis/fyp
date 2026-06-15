import { copyFileSync, existsSync, mkdirSync, readdirSync } from "node:fs";
import { join } from "node:path";

const serverDir = join(process.cwd(), ".next", "server");
const chunksDir = join(serverDir, "chunks");

if (!existsSync(chunksDir)) {
  process.exit(0);
}

mkdirSync(serverDir, { recursive: true });

for (const entry of readdirSync(chunksDir, { withFileTypes: true })) {
  if (!entry.isFile() || !entry.name.endsWith(".js")) {
    continue;
  }

  const sourcePath = join(chunksDir, entry.name);
  const targetPath = join(serverDir, entry.name);

  copyFileSync(sourcePath, targetPath);
}

if (process.env.CI !== "true") {
  // Keep the message short so it stays out of the way during normal runs.
  console.log("Synced Next server chunks.");
}
