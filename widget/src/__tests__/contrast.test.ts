/**
 * Test group 8 (part): the contrast fallback.
 *
 * Institutes pick their brand colour, and brand colours are frequently light.
 * White on #ffd400 is unreadable, and a chat widget nobody can read is worse
 * than one in the wrong colour.
 */
import { describe, expect, it } from 'vitest';

import {
  DARK_TEXT,
  LIGHT_TEXT,
  accentFor,
  contrastRatio,
  isReadable,
  parseHex,
  textOn,
  type Rgb,
} from '../contrast';

describe('parseHex', () => {
  it('reads long and short hex', () => {
    expect(parseHex('#1d4ed8')).toEqual({ r: 29, g: 78, b: 216 });
    expect(parseHex('#fff')).toEqual({ r: 255, g: 255, b: 255 });
    expect(parseHex('  #ABC  ')).toEqual({ r: 170, g: 187, b: 204 });
  });

  it.each(['red', '#12', '#12345', '#gggggg', 'rgb(0,0,0)', '', null, undefined])(
    'refuses %s',
    (value) => {
      expect(parseHex(value as string)).toBeNull();
    },
  );
});

describe('contrastRatio', () => {
  it('is 21 for black on white and 1 for a colour on itself', () => {
    const black = { r: 0, g: 0, b: 0 };
    const white = { r: 255, g: 255, b: 255 };
    expect(contrastRatio(black, white)).toBeCloseTo(21, 1);
    expect(contrastRatio(white, white)).toBeCloseTo(1, 5);
  });

  it('is symmetric', () => {
    const a = { r: 29, g: 78, b: 216 };
    const b = { r: 250, g: 250, b: 250 };
    expect(contrastRatio(a, b)).toBeCloseTo(contrastRatio(b, a), 10);
  });
});

describe('textOn', () => {
  it('uses white text on a dark brand colour', () => {
    expect(textOn('#1d4ed8')).toBe(LIGHT_TEXT);
    expect(textOn('#7c2d12')).toBe(LIGHT_TEXT);
    expect(textOn('#000000')).toBe(LIGHT_TEXT);
  });

  it('uses dark text on a light brand colour', () => {
    // The case that motivates the whole module.
    expect(textOn('#ffd400')).toBe(DARK_TEXT);
    expect(textOn('#ffffff')).toBe(DARK_TEXT);
    expect(textOn('#a7f3d0')).toBe(DARK_TEXT);
  });

  it('falls back to white for an unparseable colour', () => {
    expect(textOn('not-a-colour')).toBe(LIGHT_TEXT);
  });
});

describe('accentFor', () => {
  it('leaves a readable brand colour exactly as configured', () => {
    expect(accentFor('#1d4ed8')).toEqual({
      background: '#1d4ed8',
      text: LIGHT_TEXT,
      adjusted: false,
    });
    // Yellow is kept too, with dark text rather than being replaced.
    const yellow = accentFor('#ffd400');
    expect(yellow).toMatchObject({ background: '#ffd400', text: DARK_TEXT, adjusted: false });
  });

  it('gives every colour a text colour that clears the bar - without changing the colour', () => {
    // A sweep across the colour space, because "works for the examples" is how
    // contrast bugs ship. Every result must clear 3:1 (WCAG 1.4.11, UI elements),
    // and the customer's colour must come back untouched.
    let worst = Infinity;
    for (let r = 0; r <= 255; r += 17) {
      for (let g = 0; g <= 255; g += 17) {
        for (let b = 0; b <= 255; b += 17) {
          const hex = `#${[r, g, b].map((c) => c.toString(16).padStart(2, '0')).join('')}`;
          const accent = accentFor(hex);
          expect(accent.background, hex).toBe(hex);
          expect(isReadable(accent.background, accent.text), hex).toBe(true);
          worst = Math.min(
            worst,
            contrastRatio(parseHex(hex) as Rgb, parseHex(accent.text) as Rgb),
          );
        }
      }
    }
    // The floor is about 4.2:1, at a mid-tone where white and dark text tie. That
    // is why no "darken it" fallback is needed - and why this asserts it.
    expect(worst).toBeGreaterThan(4);
  });

  it('keeps a mid-tone colour and picks whichever text reads better', () => {
    const accent = accentFor('#808080');
    expect(accent.background).toBe('#808080');
    expect(isReadable(accent.background, accent.text)).toBe(true);
  });

  it('uses the default blue for a colour it cannot parse', () => {
    expect(accentFor('banana')).toMatchObject({ background: '#1d4ed8', adjusted: true });
    expect(accentFor(null)).toMatchObject({ adjusted: true });
  });
});
