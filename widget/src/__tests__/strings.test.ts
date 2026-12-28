/**
 * Test group 8 (part): every visitor-facing string comes from the strings file.
 *
 * Hindi is a planned addition. Scattering literals through components is what
 * turns that into a rewrite instead of a translation, so this checks that the
 * source of the widget contains none.
 */
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';

import { strings } from '../strings';

const SRC = join(__dirname, '..');

describe('strings', () => {
  it('has a non-empty value for every entry', () => {
    for (const [key, value] of Object.entries(strings)) {
      const text =
        typeof value === 'function' ? String((value as (n: number) => string)(5)) : value;
      expect(text, key).toBeTruthy();
    }
  });

  it('parameterises counts rather than concatenating around them', () => {
    expect(strings.charactersRemaining(12)).toContain('12');
    expect(strings.errorTooLong(500)).toContain('500');
  });

  it('tells a rate-limited or over-quota visitor what to do, not what broke', () => {
    for (const message of [strings.errorQuota, strings.errorRateLimited, strings.errorExpired]) {
      expect(message).not.toMatch(/\b(429|503|401|403|status|quota|token|error code)\b/i);
    }
    expect(strings.errorQuota).toMatch(/contact the institute/i);
  });

  it('is the only place the panel components get their words from', () => {
    // main.tsx is where the UI is; any quoted sentence-looking literal in a JSX
    // text position or an attribute should instead be a `strings.` reference.
    const source = readFileSync(join(SRC, 'main.tsx'), 'utf-8');

    // Visible English inside JSX: `>Some words<` with a space-separated phrase.
    const jsxText = [...source.matchAll(/>\s*([A-Z][a-z]+(?: [a-zA-Z']+){1,})\s*</g)].map(
      (m) => m[1],
    );
    expect(jsxText, `literal text in JSX: ${jsxText.join(' | ')}`).toEqual([]);

    // aria-label / title / placeholder attributes with a literal.
    const attrs = [...source.matchAll(/(?:aria-label|title|placeholder)="([^"]+)"/g)].map(
      (m) => m[1],
    );
    expect(attrs, `literal attributes: ${attrs.join(' | ')}`).toEqual([]);
  });

  it('has no other source file with visitor-facing sentences', () => {
    for (const file of readdirSync(SRC).filter(
      (f: string) => f.endsWith('.ts') && f !== 'strings.ts',
    )) {
      const source = readFileSync(join(SRC, file), 'utf-8');
      // An error message passed to WidgetError that is not from `strings`.
      const literal = [...source.matchAll(/new WidgetError\([^,]+,[^,]+,\s*'([^']{12,})'/g)];
      expect(
        literal.map((m) => m[1]),
        file,
      ).toEqual([]);
    }
  });
});
