#!/usr/bin/env node
/**
 * Enforces the loader's size budget.
 *
 * The loader goes on every page of a customer's website, including pages whose
 * visitors never open the chat. That makes its size a cost borne by people who
 * get no benefit from it, which is why it has a hard budget rather than a
 * guideline - and why the budget is checked in CI rather than remembered.
 *
 * 8 KB gzipped. For reference, that is about a quarter of a small hero image,
 * and small enough that nobody has to think about whether adding the chatbot
 * will hurt their page speed score.
 */
import { gzipSync } from 'node:zlib';
import { readFileSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const LOADER = join(here, '..', '..', 'backend', 'static', 'widget', 'loader.js');
const BUDGET_GZIP_BYTES = 8 * 1024;

let raw;
try {
  raw = readFileSync(LOADER);
} catch {
  console.error(`loader not built: ${LOADER}\nRun: npm run build`);
  process.exit(2);
}

const gzipped = gzipSync(raw, { level: 9 });
const rawKb = (statSync(LOADER).size / 1024).toFixed(2);
const gzipKb = (gzipped.length / 1024).toFixed(2);
const budgetKb = (BUDGET_GZIP_BYTES / 1024).toFixed(2);

console.log(`loader.js  raw ${rawKb} KB  gzip ${gzipKb} KB  (budget ${budgetKb} KB gzip)`);

if (gzipped.length > BUDGET_GZIP_BYTES) {
  console.error(
    `\nOVER BUDGET by ${((gzipped.length - BUDGET_GZIP_BYTES) / 1024).toFixed(2)} KB.\n` +
      `The loader runs on every page of every customer site, including pages\n` +
      `whose visitors never open the chat. Move the work into the widget bundle,\n` +
      `which only loads when the iframe does.`,
  );
  process.exit(1);
}
