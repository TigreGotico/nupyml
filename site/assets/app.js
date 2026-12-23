const $ = (id) => document.getElementById(id);
const LINK_NAMES = { doi: "DOI", arxiv: "arXiv", acl: "ACL Anthology", wikipedia: "Wikipedia", other: "Source page" };
const linkName = (kind, url) => (url.includes("semanticscholar.org/") ? "Semantic Scholar" : url.includes("zbmath.org/") ? "zbMATH" : LINK_NAMES[kind]);
const state = { q: "", families: new Set(), view: "timeline", zoom: "authors", sort: "year", down: false };
let data, byId, shown;

/** Build an element. Strings become text nodes, so data is never read as HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  node.append(...children.flat().filter((c) => c != null && c !== false));
  return node;
}

const surname = (name) => {
  const words = name.replace(/\s+(Jr|Sr|II|III)\.?$/i, "").split(" ");
  let start = words.length - 1;
  if (start > 0 && /^(Filho|Neto)$/.test(words[start])) start -= 1;
  while (start > 0 && /^(van|von|der|den|de|del|di|la|le|ter)$/i.test(words[start - 1])) start -= 1;
  return words.slice(start).join(" ");
};
function shortAuthors(authors) {
  const names = authors.map(surname);
  if (names.length > 2) return `${names[0]} et al.`;
  return names.join(" and ");
}
const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
const fold = (text) => text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

function filtered() {
  const words = fold(state.q).split(/\s+/).filter(Boolean);
  return data.algorithms.filter((a) =>
    (!state.families.size || state.families.has(a.family)) && words.every((w) => a.text.includes(w)));
}

function periodOf(year) {
  return year < 1900 ? 1800 : Math.floor(year / 10) * 10;
}
const periodName = (p) => (p === 1800 ? "Before 1900" : `${p}s`);

function drawYears() {
  const last = data.algorithms.at(-1).year;
  const total = new Map(), now = new Map();
  const slot = (year) => (year < 1900 ? Math.floor(year / 10) * 10 : year);
  for (const a of data.algorithms) total.set(slot(a.year), (total.get(slot(a.year)) ?? 0) + 1);
  for (const a of shown) now.set(slot(a.year), (now.get(slot(a.year)) ?? 0) + 1);
  const top = Math.max(...total.values());
  const buttons = [];
  for (let p = 1800; p <= last; p = p === 1800 ? 1900 : p + 10) {
    const step = p === 1800 ? 10 : 1;
    const bars = [];
    let count = 0;
    for (let y = p; y < p + 10 * step; y += step) {
      const all = total.get(y) ?? 0, on = now.get(y) ?? 0;
      count += on;
      const bar = el("i", { title: all ? `${step === 10 ? `${y}s` : y}: ${on} of ${all}` : null });
      bar.style.height = `${(100 * all) / top}%`;
      const fill = el("b");
      fill.style.height = all ? `${(100 * on) / all}%` : "0";
      bar.append(fill);
      bars.push(bar);
    }
    const wide = matchMedia("(min-width: 861px)").matches;
    const label = wide ? `${p}s` : p % 100 ? `’${p % 100}` : p;
    buttons.push(el("button", {
      type: "button", "data-period": p, "aria-label": `${periodName(p)}, ${plural(count, "algorithm")}`,
      onclick: () => jump(p),
    }, el("span", { class: "bars", "aria-hidden": "true" }, bars), el("span", { class: "label", "aria-hidden": "true" }, String(label))));
  }
  $("years").replaceChildren(...buttons);
}

function jump(period) {
  const target = document.querySelector(`[data-start="${period}"]`)
    ?? [...document.querySelectorAll("[data-start]")].find((n) => +n.dataset.start >= period);
  target?.scrollIntoView({ block: "start", behavior: "instant" });
  target?.querySelector("h2, th a")?.focus({ preventScroll: true });
}

const doubt = (a) => (!a.verified ? "source not confirmed" : a.older ? "an older source can exist" : "");
function entryLink(a) {
  const link = el("a", { href: `#${a.id}`, "data-id": a.id }, el("strong", {}, a.name));
  if (state.zoom !== "names") link.append(" ", el("span", {}, shortAuthors(a.authors)));
  if (doubt(a)) link.append(el("span", { class: "doubt" }, state.zoom === "names" ? " (?)" : `, ${doubt(a)}`));
  if (state.zoom === "text") link.append(el("em", {}, a.summary));
  return link;
}

function drawTimeline() {
  const periods = Map.groupBy(shown, (a) => periodOf(a.year));
  const parts = [];
  let before = null, bar = false;
  for (const [period, items] of periods) {
    const section = el("section", { class: "decade", "data-start": period, "aria-label": periodName(period) },
      el("h2", { tabindex: "-1" }, periodName(period), el("small", {}, plural(items.length, "algorithm"))));
    const years = Map.groupBy(items, (a) => a.year);
    const first = years.keys().next().value;
    for (const [year, list] of years) {
      const missing = before === null ? 0 : year - before - 1;
      if (missing > 0) {
        const gap = el("p", { class: "gap" }, missing > 4 ? `${missing} years with no entry` : el("span", { class: "hidden" }, `${missing} with no entry`));
        gap.style.setProperty("--years", missing);
        (year === first ? parts.at(-1) : section).append(gap);
      }
      bar = !bar;
      section.append(el("div", { class: bar ? "year bar" : "year" }, el("h3", {}, String(year)),
        el("ul", {}, list.map((a) => el("li", {}, entryLink(a))))));
      before = year;
    }
    parts.push(section);
  }
  return parts;
}

function drawTable() {
  const value = { year: (a) => a.year, name: (a) => fold(a.name), authors: (a) => fold(surname(a.authors[0])), family: (a) => data.families[a.family] };
  const get = value[state.sort];
  const rows = [...shown].sort((a, b) => (get(a) < get(b) ? -1 : get(a) > get(b) ? 1 : 0) * (state.down ? -1 : 1));
  const head = [["year", "Year"], ["name", "Algorithm"], ["authors", "Authors"], ["family", "Family"]].map(([key, label]) =>
    el("th", { scope: "col", "aria-sort": state.sort === key && (state.down ? "descending" : "ascending") },
      el("button", { type: "button", "data-sort": key, onclick: () => {
        state.down = state.sort === key && !state.down;
        state.sort = key;
        draw();
        document.querySelector(`[data-sort="${key}"]`).focus();
      } }, label)));
  const seen = new Set();
  return [el("table", {},
    el("caption", {}, "Select a column title to sort. Select a name to see its source and import line."),
    el("thead", {}, el("tr", {}, head, el("th", { scope: "col" }, "Links"))),
    el("tbody", {}, rows.map((a) => {
      const period = periodOf(a.year);
      const first = state.sort === "year" && !state.down && !seen.has(period) && seen.add(period);
      return el("tr", { "data-start": first ? period : null },
        el("td", {}, String(a.year)),
        el("th", { scope: "row" }, el("a", { href: `#${a.id}`, "data-id": a.id }, a.name), doubt(a) ? ` (${doubt(a)})` : null),
        el("td", {}, shortAuthors(a.authors)), el("td", {}, data.families[a.family]),
        el("td", {}, Object.entries(a.links).flatMap(([kind, url], i) => [i ? ", " : "", el("a", { href: url, "aria-label": `${linkName(kind, url)}: ${a.name}` }, linkName(kind, url))])));
    })))];
}

function draw() {
  shown = filtered();
  $("paper").dataset.zoom = state.zoom;
  $("zoom").hidden = state.view === "table";
  $("listing").replaceChildren(...(shown.length
    ? state.view === "table" ? drawTable() : drawTimeline()
    : [el("p", { class: "empty" }, "No algorithm matches. Try a shorter word, an author or a class name such as KMeans, or clear the filters.")]));
  drawYears();
  const active = state.q || state.families.size;
  $("count").textContent = active ? `${shown.length} of ${plural(data.algorithms.length, "algorithm")}` : plural(shown.length, "algorithm");
  $("clear").hidden = !active;
  $("familystate").textContent = state.families.size ? `${state.families.size} of ${Object.keys(data.families).length}` : "all";
  if (!$("card").hidden) $("card").querySelector("nav").replaceWith(cardNav(byId.get(location.hash.slice(1))));
  markCurrent();
  watch();
}

let observer;
function watch() {
  observer?.disconnect();
  observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      for (const b of $("years").children) {
        b.toggleAttribute("aria-current", b.dataset.period === entry.target.dataset.start);
        if (b.hasAttribute("aria-current")) b.setAttribute("aria-current", "true");
      }
    }
  }, { rootMargin: "-120px 0px -75% 0px" });
  document.querySelectorAll("section[data-start]").forEach((s) => observer.observe(s));
}

function bibtex(a) {
  const plain = (t) => fold(t).replace(/ø/g, "o").replace(/ł/g, "l").replace(/[^a-z0-9]/g, "");
  const kind = { "journal-article": "article", article: "article", "proceedings-article": "inproceedings", book: "book", monograph: "book", "book-chapter": "incollection" }[a.type] ?? "misc";
  const year = a.published ?? a.year;
  const id = plain(surname(a.authors[0])) + year + plain(a.title.split(/\s+/).find((w) => w.length > 3) ?? "");
  const fields = {
    title: `{${a.title}}`, author: a.authors.join(" and "),
    [{ article: "journal", inproceedings: "booktitle", incollection: "booktitle" }[kind] ?? "howpublished"]: a.venue,
    year, volume: a.volume, number: a.issue, pages: a.pages?.replace(/^((?:[IVXLC]+-)?[\w.]+)[-–](\w)/, "$1--$2"), publisher: a.publisher,
    doi: a.links.doi?.replace("https://doi.org/", ""),
    eprint: a.links.arxiv?.replace("https://arxiv.org/abs/", ""), archivePrefix: a.links.arxiv && "arXiv",
    url: a.links.doi || a.links.arxiv ? null : a.links.acl ?? a.links.other,
  };
  const escape = (v) => String(v).replace(/([&%#$])/g, "\\$1");
  const lines = Object.entries(fields).filter(([, v]) => v).map(([k, v]) => `  ${k} = {${["doi", "url", "eprint"].includes(k) ? v : escape(v)}}`);
  return `@${kind}{${id},\n${lines.join(",\n")}\n}`;
}

function citation(s) {
  const names = s.authors.length > 8 ? `${s.authors.slice(0, 7).join(", ")} and ${s.authors.length - 7} others` : s.authors.join(", ");
  const place = [s.venue, s.volume && `volume ${s.volume}`, s.issue && `issue ${s.issue}`, s.pages && `pages ${s.pages}`].filter(Boolean).join(", ");
  const year = s.published && s.published !== s.year ? `${s.year}, published ${s.published}` : s.year;
  return el("p", {}, `${names} (${year}). `, el("cite", {}, s.title), ".", place ? ` ${place}.` : "", !place && s.publisher ? ` ${s.publisher}.` : "");
}
const linkList = (links) => el("ul", { class: "links" }, Object.entries(links).map(([kind, url]) => el("li", {}, el("a", { href: url, rel: "noopener" }, linkName(kind, url)))));

function copyButton(label, text) {
  return el("button", { type: "button", class: "copy", onclick: async (event) => {
    const button = event.currentTarget;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(button.previousElementSibling);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      button.textContent = "Selected. Press Ctrl+C";
    }
    setTimeout(() => { button.textContent = label; }, 2500);
  } }, label);
}

/** Earlier and Later move through the entries that the filter shows. */
function cardNav(a) {
  const place = shown.indexOf(a);
  const go = (step) => {
    const next = shown[place + step];
    return el("button", { type: "button", disabled: !next, onclick: () => { location.hash = next.id; } }, step < 0 ? "Earlier" : "Later");
  };
  return el("nav", { "aria-label": "Entry" }, place < 0 ? null : [go(-1), go(1)], el("button", { type: "button", onclick: closeCard }, "Close"));
}

let opener;
function openCard(a) {
  const imports = a.imports.join("\n");
  const card = $("card");
  card.replaceChildren(...[
    cardNav(a),
    el("h2", { id: "cardtitle", tabindex: "-1" }, a.name),
    el("p", { class: "when" }, `${a.year}, ${data.families[a.family]}`),
    el("p", {}, a.summary),
    a.verified ? "" : el("p", { class: "doubt" }, "No public bibliography confirmed this source. Check it before you cite it."),
    a.older ? el("p", { class: "doubt" }, "An older source can exist. Check the year before you cite it.") : "",
    el("h3", {}, "Source"), citation(a), linkList(a.links),
    a.note ? el("p", {}, a.note) : "",
    a.also.length ? [el("h3", {}, "More sources"), el("ul", { class: "sources" }, a.also.map((s) => el("li", {}, citation(s), linkList(s.links))))] : "",
    el("h3", {}, "In nupyml"), el("pre", { tabindex: "0" }, imports), copyButton(a.imports.length > 1 ? "Copy imports" : "Copy import", imports),
    el("h3", {}, "BibTeX"), el("pre", { tabindex: "0" }, bibtex(a)), copyButton("Copy BibTeX", bibtex(a)),
    a.verified ? el("p", { class: "when" }, `Checked with ${a.checked_with.join(", ")}.`) : "",
  ].flat());
  card.hidden = false;
  card.scrollTop = 0;
  document.querySelector(".desk").classList.add("open");
  document.title = `${a.name} (${a.year}), nupyml timeline`;
  markCurrent();
  $("cardtitle").focus({ preventScroll: true });
}

function closeCard() {
  const id = location.hash.slice(1);
  history.pushState(null, "", location.pathname + location.search);
  hideCard();
  (document.querySelector(`[data-id="${CSS.escape(id)}"]`) ?? opener ?? $("listing"))?.focus({ preventScroll: true });
}
function hideCard() {
  $("card").hidden = true;
  document.querySelector(".desk").classList.remove("open");
  document.title = "nupyml timeline: its algorithms by year of publication";
  markCurrent();
}
function markCurrent() {
  const id = $("card").hidden ? null : location.hash.slice(1);
  for (const link of document.querySelectorAll("[data-id]")) {
    if (link.dataset.id === id) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
}

function route(scroll) {
  const id = location.hash.slice(1);
  const a = byId.get(id);
  if (!a) { if (!$("card").hidden) hideCard(); return; }
  openCard(a);
  const link = document.querySelector(`[data-id="${CSS.escape(id)}"]`);
  if (!link) return;
  const box = link.getBoundingClientRect();
  if (scroll || box.top < 120 || box.bottom > innerHeight) link.scrollIntoView({ block: "center", behavior: scroll ? "instant" : "auto" });
}

function clearFilters() {
  state.q = $("q").value = "";
  state.families.clear();
  document.querySelectorAll("#familylist input").forEach((i) => { i.checked = false; });
  draw();
  $("q").focus();
}

function themeButton() {
  const isDark = () => (document.documentElement.dataset.theme ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
  const label = () => { $("theme").textContent = isDark() ? "Light theme" : "Dark theme"; };
  $("theme").addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* the choice lasts for this visit */ }
    label();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", label);
  label();
}

async function start() {
  themeButton();
  try {
    const answer = await fetch("data/algorithms.json");
    if (!answer.ok) throw new Error(`status ${answer.status}`);
    data = await answer.json();
  } catch (error) {
    $("intro").textContent = `The data did not load (${error.message}). Reload the page.`;
    return;
  }
  const { algorithms, counts, families, nupyml_version: version } = data;
  for (const a of algorithms) {
    a.text = fold([a.name, a.names.join(" "), a.authors.join(" "), a.title, a.summary, a.year, families[a.family]].join(" "));
  }
  byId = new Map(algorithms.map((a) => [a.id, a]));
  $("intro").textContent = `${plural(algorithms.length, "algorithm")} from ${algorithms[0].year} to ${algorithms.at(-1).year}, each with its source and the line that imports it. The data describes nupyml ${version}.`;
  $("about").textContent = `nupyml ${version} has ${counts.names.toLocaleString("en")} public classes and functions. ${counts.names_in_entries.toLocaleString("en")} of them belong to the ${algorithms.length.toLocaleString("en")} algorithms here. The other ${counts.names_in_helpers} are helpers, such as base classes, data sets and simple metrics. A bibliography, the text itself or a text that cites it confirmed the source of ${counts.verified} algorithms. The page marks ${counts.older} algorithms for which an older source can exist.`;

  const perFamily = Object.groupBy(algorithms, (a) => a.family);
  $("familylist").append(...Object.entries(families).map(([key, name]) => el("label", {},
    el("input", { type: "checkbox", value: key, onchange: (e) => { state.families[e.target.checked ? "add" : "delete"](key); draw(); } }),
    el("span", {}, name), el("i", {}, String(perFamily[key].length)))));
  $("families").open = matchMedia("(min-width: 861px)").matches;
  let timer;
  $("q").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => { state.q = e.target.value; draw(); }, 120); });
  $("controls").addEventListener("submit", (e) => e.preventDefault());
  $("controls").addEventListener("change", (e) => {
    if (e.target.name === "view" || e.target.name === "zoom") { state[e.target.name] = e.target.value; draw(); }
  });
  $("clear").addEventListener("click", clearFilters);
  addEventListener("hashchange", () => route(false));
  addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("card").hidden) closeCard();
    if (e.key === "/" && !/^(INPUT|TEXTAREA)$/.test(e.target.tagName)) { e.preventDefault(); $("q").focus(); }
  });
  matchMedia("(min-width: 861px)").addEventListener("change", drawYears);
  $("listing").addEventListener("click", (e) => { opener = e.target.closest("a"); });
  draw();
  route(true);
}
start();
