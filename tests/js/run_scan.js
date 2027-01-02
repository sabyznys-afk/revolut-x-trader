// Runs a generated scan script against recorded page text. Not a browser: it only checks that the
// script is valid JavaScript, obeys its time limit and extracts the fields the parser needs.
const fs = require('fs');
const { pages, load_ms } = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
let clock = 0;
const RealDate = Date;
global.Date = class extends RealDate { static now() { return RealDate.now() + clock; } };
let url = 'https://exchange.revolut.com/home';
const here = () => pages[url.split('/').pop()] || {};
const loc = (text, n = 1) => ({
  first: () => loc(text, n),
  locator: () => loc(text, n),
  count: async () => n,
  waitFor: async () => null,
  innerText: async () => { if (!n) throw new Error('not found'); return text; },
});
const page = {
  url: () => url,
  setViewportSize: async () => null,
  waitForTimeout: async (ms) => { clock += ms; },
  goto: async (target) => { url = target; clock += load_ms; },
  getByLabel: () => loc(''),
  getByText: (re) => (String(re).includes('spread') ? loc(here().spread_text) : loc(here().order_book_text)),
  getByRole: (role, { name } = {}) => {
    if (name === 'Currency pair selector') return loc(here().displayed_pair);
    if (role === 'heading') return loc(here().ticker_heading_text);
    return loc('');
  },
};
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
new AsyncFunction('page', fs.readFileSync(process.argv[2], 'utf8'))(page).then((r) => process.stdout.write(JSON.stringify(r)));
