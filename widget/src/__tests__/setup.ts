// jsdom gives the widget tests a real DOM, which is the point: the security
// tests assert on the resulting node tree, and a string assertion would pass for
// markup a browser would still execute.
import '@testing-library/jest-dom/vitest';
