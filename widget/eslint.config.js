import js from '@eslint/js';
import globals from 'globals';
import tseslint from 'typescript-eslint';

// No react-hooks plugin: the widget is Preact, whose hooks rules differ, and
// pulling in a React-specific plugin to lint code that does not use React would
// add a dependency to check the wrong thing.
export default tseslint.config(
  { ignores: ['dist', 'coverage', 'node_modules'] },
  {
    extends: [js.configs.recommended, ...tseslint.configs.recommended],
    files: ['**/*.{ts,tsx}'],
    languageOptions: {
      ecmaVersion: 2022,
      globals: { ...globals.browser, ...globals.node },
    },
    rules: {
      // The widget runs on other people's pages. A stray console statement is
      // output in a stranger's devtools that they never asked for.
      'no-console': 'error',
      // innerHTML on model or source text is the XSS this codebase is arranged to
      // make impossible; the rule makes the mistake loud rather than subtle.
      'no-restricted-properties': [
        'error',
        { property: 'innerHTML', message: 'Build DOM nodes; never parse model or source text.' },
        { property: 'outerHTML', message: 'Build DOM nodes; never parse model or source text.' },
        { property: 'insertAdjacentHTML', message: 'Build DOM nodes; never parse model or source text.' },
      ],
      'no-restricted-syntax': [
        'error',
        {
          selector: "JSXAttribute[name.name='dangerouslySetInnerHTML']",
          message: 'Never render model or source text as HTML.',
        },
      ],
    },
  },
);
