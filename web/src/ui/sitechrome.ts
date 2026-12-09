// The olympicbench.com chrome the front page shares with the rest of the site: the five-ring
// mark, the wordmark, the site header (nav, theme toggle, GitHub) and the theme switch. The
// theme choice is the site's own localStorage key, so the viewer opens in the theme the reader
// picked on any other page.
import '../styles/site.css';
import { h, svg } from '../broadcast/dom';

export const REPO_URL = 'https://github.com/reacher-z/OlympicBench';
const SITE_ORIGIN = 'https://olympicbench.com';
const THEME_KEY = 'ob-theme';

/** The site's primary navigation, in the order the Astro header shows it. */
export const SITE_NAV: readonly { href: string; label: string }[] = [
  { href: '/leaderboard/', label: 'Leaderboard' },
  { href: '/docs/getting-started/', label: 'Run' },
  { href: '/docs/harbor-tasks/', label: 'Tasks' },
  { href: '/docs/scoring/', label: 'Eval' },
  { href: '/leaderboard/#pareto', label: 'Analysis' },
  { href: '/events/', label: 'Events' },
  { href: '/policy/', label: 'Policy' },
  { href: '/watch/', label: 'Watch' },
  { href: '/docs/', label: 'Docs' },
  { href: '/#citation', label: 'Citation' },
];

/** Site links stay on the page's own origin on olympicbench.com and point there from anywhere else. */
export function siteHref(path: string, host = location.hostname): string {
  return host === 'olympicbench.com' || host.endsWith('.olympicbench.com') ? path : `${SITE_ORIGIN}${path}`;
}

/** Five concentric bands, outside in blue, yellow, green, black, red (the favicon geometry). */
export function ringMark(cls = 'st-ringmark'): SVGSVGElement {
  return svg(
    `<svg viewBox="-16 -16 32 32" aria-hidden="true" focusable="false">
      <circle r="16" style="fill:var(--s-ring-blue,#005eff)"/>
      <circle r="13" style="fill:var(--s-ring-yellow,#ffdb00)"/>
      <circle r="10" style="fill:var(--s-ring-green,#0fa911)"/>
      <circle r="7" style="fill:var(--s-ring-black,#000)"/>
      <circle r="4" style="fill:var(--s-ring-red,#ff0000)"/>
    </svg>`,
    cls,
  );
}

/** The repo wordmark; CSS shows the light or dark file for the resolved theme. */
export function wordmark(): HTMLSpanElement {
  const img = (theme: 'light' | 'dark') => {
    const i = h('img', `st-wordmark__${theme}`);
    i.src = `brand/wordmark-${theme}.svg`;
    i.alt = '';
    i.width = 116;
    i.height = 26;
    i.decoding = 'async';
    return i;
  };
  return h('span', 'st-wordmark', img('light'), img('dark'));
}

const SUN =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M4.6 4.6l1.6 1.6M17.8 17.8l1.6 1.6M2.5 12h2.2M19.3 12h2.2M4.6 19.4l1.6-1.6M17.8 6.2l1.6-1.6"/></svg>';
const MOON =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20.5 14.2A8.5 8.5 0 1 1 9.8 3.5a6.8 6.8 0 0 0 10.7 10.7z"/></svg>';
const MENU =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg>';
const CLOSE =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
const GITHUB =
  '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>';

/** The theme in force: the stored choice, else the system preference. */
export function resolvedTheme(): 'light' | 'dark' {
  const pinned = document.documentElement.getAttribute('data-theme');
  if (pinned === 'light' || pinned === 'dark') return pinned;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

/** Updates theme toggle labels and browser bar theme-color to match the active theme. */
export function syncThemeControls(chromeHidden = isChromeHidden()): void {
  const dark = resolvedTheme() === 'dark';
  document.querySelectorAll<HTMLElement>('[data-theme-toggle]').forEach((tb) => {
    tb.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  });
  syncThemeColor(chromeHidden);
}

function isChromeHidden(): boolean {
  const app = document.getElementById('app');
  if (!app) return false;
  return app.classList.contains('is-chrome-hidden') || app.classList.contains('is-fullscreen');
}

/** Pins the theme, remembers it for every page of the site and recolours the browser bar. */
export function setTheme(theme: 'light' | 'dark'): void {
  document.documentElement.setAttribute('data-theme', theme);
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    /* private mode: the choice lasts for this page */
  }
  syncThemeControls();
}

/** The browser bar takes the header colour while the site header is shown, stadium dark when full-bleed. */
export function syncThemeColor(fullBleed = isChromeHidden()): void {
  const pinned = document.documentElement.getAttribute('data-theme');
  document.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]').forEach((m) => {
    if (fullBleed) {
      m.content = '#05080f';
      return;
    }
    const own = m.getAttribute('data-theme-color') === 'dark' ? '#0d1117' : '#ffffff';
    m.content = pinned === 'dark' ? '#0d1117' : pinned === 'light' ? '#ffffff' : own;
  });
}

let themeListenersBound = false;
function bindThemeListeners(): void {
  if (themeListenersBound || typeof window === 'undefined') return;
  themeListenersBound = true;
  const mq = matchMedia('(prefers-color-scheme: dark)');
  mq.addEventListener?.('change', () => syncThemeControls());
  window.addEventListener('storage', (e) => {
    if (e.key !== THEME_KEY) return;
    if (e.newValue === 'light' || e.newValue === 'dark') {
      document.documentElement.setAttribute('data-theme', e.newValue);
    } else if (e.newValue === null) {
      document.documentElement.removeAttribute('data-theme');
    }
    syncThemeControls();
  });
}

/** The site header with the given nav item marked current. */
export function siteHeader(current = '/watch/'): HTMLElement {
  const links = SITE_NAV.map((item) => {
    const a = h('a', 'st-nav__link', item.label);
    a.href = siteHref(item.href);
    if (item.href === current) a.setAttribute('aria-current', 'page');
    return h('li', null, a);
  });
  const nav = h('nav', 'st-nav', h('ul', 'st-nav__list', ...links));
  nav.id = 'st-nav';
  nav.setAttribute('aria-label', 'Primary');

  const brand = h('a', 'st-brand', ringMark(), wordmark());
  brand.href = siteHref('/');
  brand.setAttribute('aria-label', 'OlympicBench home');

  const menu = h('button', 'st-icon-btn st-menu', svg(MENU, 'st-open'), svg(CLOSE, 'st-close'));
  menu.type = 'button';
  menu.setAttribute('aria-label', 'Menu');
  menu.setAttribute('aria-controls', 'st-nav');
  menu.setAttribute('aria-expanded', 'false');

  const theme = h('button', 'st-icon-btn', svg(SUN, 'st-sun'), svg(MOON, 'st-moon'));
  theme.type = 'button';
  theme.setAttribute('data-theme-toggle', '');
  theme.setAttribute('aria-label', resolvedTheme() === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  theme.addEventListener('click', () => setTheme(resolvedTheme() === 'dark' ? 'light' : 'dark'));

  const gh = h('a', 'st-icon-btn', svg(GITHUB));
  gh.href = REPO_URL;
  gh.rel = 'noopener';
  gh.setAttribute('aria-label', 'OlympicBench on GitHub');

  const head = h('header', 'st-head', h('div', 'st-head__inner', brand, nav, h('div', 'st-tools', menu, theme, gh)));
  const setOpen = (open: boolean) => {
    head.toggleAttribute('data-open', open);
    menu.setAttribute('aria-expanded', String(open));
  };
  menu.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = !head.hasAttribute('data-open');
    setOpen(open);
    if (open) nav.querySelector('a')?.focus();
  });
  nav.addEventListener('click', (e) => {
    if ((e.target as HTMLElement).closest('a')) setOpen(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && head.hasAttribute('data-open')) {
      e.stopPropagation();
      setOpen(false);
      menu.focus();
    }
  });
  document.addEventListener('click', (e) => {
    if (head.hasAttribute('data-open') && !head.contains(e.target as Node)) setOpen(false);
  });
  matchMedia('(min-width: 64em)').addEventListener?.('change', (e) => {
    if (e.matches) setOpen(false);
  });
  bindThemeListeners();
  return head;
}

/** Mounts the persistent shared site header once onto the app root (#app). */
export function mountSiteHeader(appRoot: HTMLElement | null, current = '/watch/'): HTMLElement | null {
  if (!appRoot) return null;
  let head = appRoot.querySelector<HTMLElement>(':scope > .st-head');
  if (!head) {
    head = siteHeader(current);
    appRoot.prepend(head);
  }
  appRoot.classList.add('has-site-header');
  syncThemeControls();
  return head;
}
