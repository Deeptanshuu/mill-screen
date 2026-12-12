"use strict";
const byId = (id) => document.getElementById(id);
const { live, examples, cuts } = JSON.parse(byId("data").textContent);
const languages = {
  en: "English",
  es: "Spanish",
  fr: "French",
  it: "Italian",
  pt: "Portuguese",
  ru: "Russian",
  tr: "Turkish",
};
const labels = {
  toxic: "Toxic",
  severe_toxic: "Severe toxic",
  obscene: "Obscene",
  threat: "Threat",
  insult: "Insult",
  identity_hate: "Identity hate",
};
const keys = Object.keys(labels);
const limits = { ...cuts };
const comment = byId("comment"),
  language = byId("language"),
  samples = byId("examples");
const statusButton = byId("status"),
  summary = byId("summary"),
  tune = byId("tune");
const dialog = document.querySelector("dialog");
const filters = [...document.querySelectorAll(".filters button")];
const percent = (n) => (n * 100).toFixed(1) + "%";
const flags = (p) => keys.filter((k) => p[k] >= limits[k]);
const countText = (n) =>
  n === 0 ? "No flags" : n === 1 ? "1 flag" : n + " flags";
let selected = 1,
  filter = 0,
  tuning = false,
  result,
  timer,
  controller,
  copyTimer;

document.body.classList.toggle("live", live);
comment.readOnly = !live;
byId("clear").hidden = !live;
byId("index").hidden = live;
byId("mode").textContent = live
  ? "Mill runs on this computer. It scores edits after you pause typing. Automatic language detection can be wrong on short comments. Choose a language to override it."
  : "This file replays eight recorded Mill v2 predictions. Pick a language or an example to explore the scores. To type your own comments, run uv run playground.py in the mill-screen repository and open http://127.0.0.1:8765.";
if (live) language.add(new Option("Auto detect", "auto"));
for (const [code, name] of Object.entries(languages))
  language.add(new Option(name, code));

function showStatus(text, busy = false) {
  statusButton.querySelector("span").textContent = text;
  statusButton.classList.toggle("busy", busy);
}
function message(text, error = false) {
  byId("message").textContent = text;
  byId("message").classList.toggle("error", error);
}
const rows = keys.map((key) => {
  const row = document.createElement("div");
  row.className = "score";
  row.innerHTML =
    '<span class="label"></span><span class="track"><span class="meter"><span class="fill"></span></span><input type="range" min="0" max="100" step="0.1"><span class="mark"></span></span><output></output>';
  row.querySelector(".label").textContent = labels[key];
  const slider = row.querySelector("input");
  row.setAttribute("role", "group");
  slider.setAttribute("aria-label", labels[key] + " threshold");
  slider.addEventListener("input", () => {
    limits[key] = Number(slider.value) / 100;
    render();
  });
  byId("scores").append(row);
  return {
    key,
    row,
    slider,
    fill: row.querySelector(".fill"),
    value: row.querySelector("output"),
  };
});

const buttons = examples.map((ex, i) => {
  const button = document.createElement("button");
  button.className = "example";
  button.innerHTML =
    '<span class="lang"><small></small></span><span class="sentence"></span><span class="spark" aria-hidden="true"></span><span class="count"><i></i><span></span></span><svg aria-hidden="true"><use href="#arrow"/></svg>';
  button.querySelector("small").textContent = ex.lang.toUpperCase();
  button.querySelector(".lang").append(languages[ex.lang]);
  const sentence = button.querySelector(".sentence");
  sentence.textContent = ex.text;
  sentence.lang = ex.lang;
  const bars = keys.map((key) => {
    const bar = document.createElement("b");
    bar.style.height = ex.p[key] * 100 + "%";
    button.querySelector(".spark").append(bar);
    return bar;
  });
  button.addEventListener("click", () => {
    selectExample(i);
    document
      .querySelector(".workspace")
      .scrollIntoView({
        block: "nearest",
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
          ? "instant"
          : "smooth",
      });
  });
  samples.append(button);
  return { button, bars, count: button.querySelector(".count") };
});
const empty = document.createElement("p");
empty.textContent = "No examples match these thresholds.";
samples.append(empty);

function renderExamples() {
  filters.forEach((button, i) =>
    button.setAttribute("aria-pressed", String(i === filter)),
  );
  buttons.forEach(({ button, bars, count }, i) => {
    const fired = flags(examples[i].p);
    button.setAttribute("aria-pressed", String(selected === i));
    button.hidden =
      filter === 1 ? !fired.length : filter === 2 && fired.length > 0;
    count.classList.toggle("flag", fired.length > 0);
    count.querySelector("span").textContent = countText(fired.length);
    bars.forEach((bar, j) =>
      bar.classList.toggle("flag", fired.includes(keys[j])),
    );
  });
  empty.hidden = buttons.some(({ button }) => !button.hidden);
  byId("next").disabled = buttons.every(
    ({ button }, i) => button.hidden || selected === i,
  );
}

function render() {
  const fired = result ? flags(result.p) : [];
  const adjusted = keys.some((k) => limits[k] !== cuts[k]);
  summary.textContent = result
    ? countText(fired.length)
    : comment.value.trim()
      ? "Awaiting scores"
      : "No comment";
  summary.classList.toggle("pending", !result);
  summary.classList.toggle("flag", fired.length > 0);
  byId("scores").classList.toggle("tuning", tuning);
  tune.setAttribute("aria-pressed", String(tuning));
  tune.querySelector("span").textContent = tuning
    ? "Done"
    : adjusted
      ? "Custom thresholds"
      : "Thresholds";
  byId("hint").textContent = tuning
    ? "Drag lines to set thresholds"
    : adjusted
      ? "Custom thresholds"
      : "Line marks each label’s threshold";
  byId("reset").hidden = !tuning;
  byId("reset").disabled = !adjusted;
  byId("copy").hidden = tuning || !result;
  rows.forEach(({ key, row, slider, fill, value }) => {
    const p = result?.p[key];
    row.classList.toggle("flag", fired.includes(key));
    fill.style.width = (p ?? 0) * 100 + "%";
    const description =
      labels[key] +
      (p == null ? "" : " " + percent(p)) +
      ", threshold " +
      percent(limits[key]) +
      (fired.includes(key) ? ", flagged" : "");
    row.title = description;
    row.setAttribute("aria-label", description);
    row.style.setProperty("--cut", limits[key] * 100 + "%");
    slider.disabled = !tuning;
    slider.value = limits[key] * 100;
    slider.setAttribute("aria-valuetext", percent(limits[key]));
    value.textContent = tuning
      ? percent(limits[key])
      : p == null
        ? "—"
        : percent(p);
  });
  renderExamples();
}

function cancel() {
  clearTimeout(timer);
  controller?.abort();
  controller = null;
}
function selectExample(i) {
  cancel();
  selected = i;
  const ex = examples[i];
  result = ex;
  comment.value = ex.text;
  comment.lang = ex.lang;
  comment.scrollTop = 0;
  comment.classList.remove("long");
  language.value = live ? "auto" : ex.lang;
  byId("index").textContent = "Example " + (i + 1) + " / " + examples.length;
  showStatus(
    live ? languages[ex.lang] + " · edit to score" : "Recorded scores",
  );
  message("");
  render();
}

async function score() {
  const job = new AbortController();
  controller = job;
  try {
    const response = await fetch("/score", {
      method: "POST",
      signal: job.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: comment.value, lang: language.value }),
    });
    const data = await response.json();
    if (job.signal.aborted) return;
    if (!response.ok)
      throw new Error(
        typeof data.detail === "string"
          ? data.detail
          : "Check your comment and try again.",
      );
    result = data;
    showStatus(languages[data.lang] + " · " + data.ms + " ms");
    if (data.truncated) message("Only the first 510 text tokens were scored.");
  } catch (err) {
    if (job.signal.aborted) return;
    showStatus("Try again");
    message(
      err instanceof TypeError
        ? "Cannot reach Mill. Check the local server."
        : err.message,
      true,
    );
  }
  render();
}
function edited() {
  cancel();
  selected = -1;
  result = null;
  message("");
  comment.lang = language.value === "auto" ? "" : language.value;
  comment.classList.toggle("long", comment.value.length > 78);
  if (comment.value.trim()) {
    showStatus("Scoring…", true);
    timer = setTimeout(score, 420);
  } else showStatus("Live scoring");
  render();
}
comment.addEventListener("input", edited);
language.addEventListener("change", () => {
  if (live) edited();
  else {
    filter = 0;
    selectExample(examples.findIndex((ex) => ex.lang === language.value));
  }
});
byId("clear").onclick = () => {
  comment.value = "";
  language.value = "auto";
  edited();
  comment.focus();
};
byId("next").onclick = () => {
  for (let n = 1; n <= buttons.length; n++) {
    const i = (selected + n) % buttons.length;
    if (!buttons[i].button.hidden) {
      selectExample(i);
      break;
    }
  }
};
filters.forEach(
  (button, i) =>
    (button.onclick = () => {
      filter = i;
      renderExamples();
    }),
);
tune.onclick = () => {
  tuning = !tuning;
  render();
};
byId("reset").onclick = () => {
  Object.assign(limits, cuts);
  render();
};
byId("copy").onclick = async () => {
  const label = byId("copy").querySelector("span");
  try {
    await navigator.clipboard.writeText(
      JSON.stringify(
        {
          language: result.lang,
          probabilities: result.p,
          thresholds: limits,
          labels: flags(result.p),
          truncated: result.truncated ?? false,
          source: selected >= 0 ? "recorded" : "live",
        },
        null,
        2,
      ),
    );
    label.textContent = "Copied";
  } catch {
    label.textContent = "Copy failed";
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => (label.textContent = "Copy"), 1700);
};
byId("notes").onclick = () => dialog.showModal();
byId("close").onclick = () => dialog.close();
statusButton.onclick = () => {
  if (live && byId("message").classList.contains("error")) edited();
  else dialog.showModal();
};
selectExample(selected);
