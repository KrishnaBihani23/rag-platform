/**
 * Choosing readable text for whatever colour the customer picked.
 *
 * The primary colour is a free-form hex value set in the dashboard, and it is
 * used as the background of the launcher bubble, the header and the send button.
 * Institutes pick their brand colour, and brand colours are frequently light -
 * yellow, light green, pale orange. White text on #ffd400 is unreadable, and a
 * chat widget nobody can read is worse than one in the wrong colour.
 *
 * So the text colour is computed, not configured. WCAG 2.1 relative luminance
 * and contrast ratio, with the AA threshold for large text (3:1) as the bar for
 * UI elements like the bubble, which is what WCAG 1.4.11 actually asks for.
 */

const AA_LARGE_TEXT = 3;

// A dark slate rather than pure black: on a mid-tone brand colour it reads as
// deliberate where #000 reads as a bug.
export const DARK_TEXT = '#0f172a';
export const LIGHT_TEXT = '#ffffff';

export interface Rgb {
  r: number;
  g: number;
  b: number;
}

/** Parses #rgb or #rrggbb. Null for anything else. */
export function parseHex(value: string | null | undefined): Rgb | null {
  const text = (value || '').trim().toLowerCase();
  const match = /^#([0-9a-f]{3}|[0-9a-f]{6})$/.exec(text);
  if (!match) return null;

  let hex = match[1];
  if (hex.length === 3) {
    hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
  }
  return {
    r: parseInt(hex.slice(0, 2), 16),
    g: parseInt(hex.slice(2, 4), 16),
    b: parseInt(hex.slice(4, 6), 16),
  };
}

/** WCAG 2.1 relative luminance. */
export function luminance({ r, g, b }: Rgb): number {
  const channel = (value: number): number => {
    const srgb = value / 255;
    return srgb <= 0.03928 ? srgb / 12.92 : Math.pow((srgb + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

/** WCAG contrast ratio between two colours, 1 to 21. */
export function contrastRatio(a: Rgb, b: Rgb): number {
  const first = luminance(a);
  const second = luminance(b);
  const lighter = Math.max(first, second);
  const darker = Math.min(first, second);
  return (lighter + 0.05) / (darker + 0.05);
}

/**
 * The text colour to use on a given background.
 *
 * Picks whichever of white and dark slate has more contrast, rather than
 * thresholding on luminance: at the midpoint the two approaches disagree, and
 * "more contrast" is the property actually wanted.
 */
export function textOn(background: string | null | undefined): string {
  const rgb = parseHex(background);
  if (!rgb) return LIGHT_TEXT;

  const white = contrastRatio(rgb, { r: 255, g: 255, b: 255 });
  const dark = contrastRatio(rgb, parseHex(DARK_TEXT) as Rgb);
  return dark > white ? DARK_TEXT : LIGHT_TEXT;
}

/** Whether a background/foreground pair clears the bar for UI elements. */
export function isReadable(background: string, foreground: string): boolean {
  const bg = parseHex(background);
  const fg = parseHex(foreground);
  if (!bg || !fg) return false;
  return contrastRatio(bg, fg) >= AA_LARGE_TEXT;
}

/**
 * The accent to use for a given brand colour: the colour itself, and text that
 * is readable on it.
 *
 * The brand colour is NEVER changed. An earlier version darkened colours it
 * judged unreadable, and it was dead code: with near-black as the alternative to
 * white, one of the two always clears about 4.2:1 whatever the background (the
 * worst case is a mid-tone around relative luminance 0.2, where white and dark
 * text tie). So the answer to "the brand colour is too light for white text" is
 * to switch the TEXT to dark, which is what textOn does, and the customer's
 * colour survives intact.
 *
 * Only an unparseable value falls back to the default blue.
 */
export function accentFor(background: string | null | undefined): {
  background: string;
  text: string;
  adjusted: boolean;
} {
  if (!parseHex(background)) return { background: '#1d4ed8', text: LIGHT_TEXT, adjusted: true };
  return { background: background as string, text: textOn(background), adjusted: false };
}
