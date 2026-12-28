/**
 * Test group 8: model output and source text are never markup.
 *
 * Everything these functions handle came from a page a crawler fetched off the
 * open web, and the widget runs on a customer's site with their visitors on it.
 * An `innerHTML` anywhere in this path is a stored XSS with a delivery
 * mechanism, so the tests assert on the resulting DOM rather than on a string -
 * a string assertion would pass for markup that a browser would still execute.
 */

import { describe, expect, it } from 'vitest';

import {
  isSafeLink,
  parseBlocks,
  parseInline,
  renderAnswer,
  renderCitationLink,
} from '../safeText';

/** The rendered answer, as a host element. */
function render(answer: string): HTMLElement {
  const host = document.createElement('div');
  host.appendChild(renderAnswer(answer));
  return host;
}

describe('renderAnswer', () => {
  it('renders a script tag as inert text, not as an element', () => {
    const host = render('Fees are 45000 <script>alert(1)</script> per year.');

    // The characters are visible to the reader...
    expect(host.textContent).toContain('<script>alert(1)</script>');
    // ...and there is no script element anywhere in the tree.
    expect(host.querySelector('script')).toBeNull();
    expect(host.getElementsByTagName('script')).toHaveLength(0);
  });

  it('renders an img onerror payload as inert text', () => {
    const host = render('See <img src=x onerror="fetch(\'https://evil.example\')"> here.');

    expect(host.querySelector('img')).toBeNull();
    expect(host.textContent).toContain('<img src=x onerror=');
    // Nothing in the tree carries an event handler attribute.
    for (const element of Array.from(host.querySelectorAll('*'))) {
      expect(element.getAttributeNames().some((n) => n.startsWith('on'))).toBe(false);
    }
  });

  it('renders an iframe and a style tag as text', () => {
    const host = render(
      '<iframe src="https://evil.example"></iframe><style>body{display:none}</style>',
    );
    expect(host.querySelector('iframe')).toBeNull();
    expect(host.querySelector('style')).toBeNull();
    expect(host.textContent).toContain('<iframe');
  });

  it('produces only the small set of elements it is allowed to', () => {
    const host = render('A **bold** claim.\nA second line.\n\n- one\n- two');
    const tags = new Set(Array.from(host.querySelectorAll('*')).map((e) => e.tagName));
    expect(tags).toEqual(new Set(['P', 'STRONG', 'BR', 'UL', 'LI']));
  });

  it('keeps bold formatting as a strong element', () => {
    const host = render('The fee is **45000 rupees**.');
    const strong = host.querySelector('strong');
    expect(strong?.textContent).toBe('45000 rupees');
  });

  it('does not treat markup inside bold markers as markup', () => {
    const host = render('**<b>not bold</b>**');
    expect(host.querySelector('b')).toBeNull();
    expect(host.querySelector('strong')?.textContent).toBe('<b>not bold</b>');
  });

  it('renders bullet lists', () => {
    const host = render('- Full Stack Java\n- Data Science');
    expect(host.querySelectorAll('li')).toHaveLength(2);
    expect(host.querySelectorAll('li')[1].textContent).toBe('Data Science');
  });

  it('keeps line breaks within a paragraph', () => {
    const host = render('First line.\nSecond line.');
    expect(host.querySelectorAll('br')).toHaveLength(1);
  });

  it('handles empty and whitespace-only answers without producing nodes', () => {
    expect(render('').children).toHaveLength(0);
    expect(render('   \n\n  ').children).toHaveLength(0);
  });
});

describe('parseInline', () => {
  it('splits bold from plain text', () => {
    expect(parseInline('a **b** c')).toEqual([
      { kind: 'text', text: 'a ' },
      { kind: 'bold', text: 'b' },
      { kind: 'text', text: ' c' },
    ]);
  });

  it('leaves an unclosed marker alone', () => {
    expect(parseInline('a ** b')).toEqual([{ kind: 'text', text: 'a ** b' }]);
  });
});

describe('parseBlocks', () => {
  it('does not turn a numbered list into markup', () => {
    // "2026." at the start of a sentence about fees is why numbered lists are
    // deliberately left as text.
    const blocks = parseBlocks('2026. The fee is 52000.');
    expect(blocks).toHaveLength(1);
    expect(blocks[0].kind).toBe('paragraph');
  });
});

describe('isSafeLink', () => {
  it('accepts http and https', () => {
    expect(isSafeLink('https://demotechacademy.example/fees')).toBe(true);
    expect(isSafeLink('http://demotechacademy.example/fees')).toBe(true);
  });

  it.each([
    'javascript:alert(1)',
    'JavaScript:alert(1)',
    '  javascript:alert(1)  ',
    // data: is the one people forget: it can carry a whole HTML document.
    'data:text/html,<script>alert(1)</script>',
    'vbscript:msgbox(1)',
    'file:///etc/passwd',
    '/relative/path',
    'fees.html',
    '',
  ])('refuses %s', (url) => {
    expect(isSafeLink(url)).toBe(false);
  });

  it('refuses null and undefined', () => {
    expect(isSafeLink(null)).toBe(false);
    expect(isSafeLink(undefined)).toBe(false);
  });
});

describe('renderCitationLink', () => {
  it('builds an anchor for a safe url, with noopener and noreferrer', () => {
    const node = renderCitationLink('https://demotechacademy.example/fees', 'Fees 2026');
    expect(node).toBeInstanceOf(HTMLAnchorElement);
    const anchor = node as HTMLAnchorElement;
    expect(anchor.href).toBe('https://demotechacademy.example/fees');
    expect(anchor.target).toBe('_blank');
    // noopener so the opened tab cannot reach back through window.opener;
    // noreferrer so the visitor's path through the site is not leaked.
    expect(anchor.rel).toBe('noopener noreferrer');
    expect(anchor.textContent).toBe('Fees 2026');
  });

  it('falls back to plain text for an unsafe url, so nothing is clickable', () => {
    const node = renderCitationLink('javascript:alert(1)', 'Fees 2026');
    expect(node).not.toBeInstanceOf(HTMLAnchorElement);
    expect(node.textContent).toBe('Fees 2026');
  });

  it('falls back to plain text when a document has no url at all', () => {
    const node = renderCitationLink(null, 'prospectus.docx');
    expect(node).not.toBeInstanceOf(HTMLAnchorElement);
    expect(node.textContent).toBe('prospectus.docx');
  });
});
