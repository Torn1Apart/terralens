"use strict";

const get = id => document.getElementById(id);
const formatter = new Intl.NumberFormat("ru", {style:"percent", maximumFractionDigits:1});
const decimal = new Intl.NumberFormat("ru", {maximumFractionDigits:3});
const integer = new Intl.NumberFormat("ru");
const labels = {
  AnnualCrop:"Однолетние культуры", Forest:"Лес", HerbaceousVegetation:"Травянистая растительность",
  Highway:"Автомагистраль", Industrial:"Промышленная застройка", Pasture:"Пастбище",
  PermanentCrop:"Многолетние культуры", Residential:"Жилая застройка",
  River:"Река", SeaLake:"Море или озеро"
};
const shortLabels = {
  AnnualCrop:"Однол.", Forest:"Лес", HerbaceousVegetation:"Травы", Highway:"Дорога",
  Industrial:"Пром.", Pasture:"Пастб.", PermanentCrop:"Многол.", Residential:"Жилое",
  River:"Река", SeaLake:"Водоём"
};
const conditions = {clear:"Исходный снимок", haze:"Дымка", blur:"Размытие", lowres:"Низкое разрешение"};
const roles = {train:"Обучение", validation:"Валидация", test:"Тест"};
const modelNames = {
  dummy:"Базовый по частоте", majority:"Базовый по частоте",
  color:"Только цвет", texture:"Цвет и текстура", combined:"Цвет и текстура",
  color_texture:"Цвет и текстура"
};
const state = {examples:[], selected:null, condition:"clear", run:null, overlay:false, result:null,
  galleryLimit:16};
const finite = Number.isFinite;
const percent = n => finite(n) ? formatter.format(n) : "—";
const name = label => labels[label] || label || "Без разметки";
const imagePath = id => "/api/images/" + encodeURIComponent(id) + ".jpg";
const clamp = n => Math.max(0,Math.min(1,n));

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function bar(label, score, caption = percent(score), style = "prediction-label") {
  const title = el("div",style);
  title.append(el("strong","",label),el("span","",caption));
  const track = el("span","track");
  track.setAttribute("aria-hidden","true");
  const fill = el("i");
  fill.style.setProperty("--width",(finite(score) ? 100*clamp(score) : 0) + "%");
  track.append(fill);
  return [title,track];
}
function error(message = "") {
  get("global-error").textContent = message;
  get("global-error").hidden = !message;
}
function status(stage) {
  const indicator = get("run-indicator");
  indicator.dataset.state = stage;
  indicator.textContent = {loading:"Анализируем",ready:"Анализ готов",error:"Ошибка анализа"}[stage];
  get("workbench").setAttribute("aria-busy",String(stage === "loading"));
}
async function request(route, body, signal) {
  const options = body ? {method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body),signal} : {signal};
  const response = await fetch(route,options);
  if (!response.ok) {
    let detail;
    try { detail = (await response.json()).error; } catch {}
    throw new Error(detail || "Сервер вернул ошибку " + response.status + ".");
  }
  return response.json();
}

function updateImage(url, label) {
  if (typeof url !== "string" || !/^(?:\/api\/images\/|data:image\/(?:png|jpeg|webp);base64,)/.test(url)) return;
  const photo = get("base-image");
  photo.src = url;
  photo.alt = label;
  photo.hidden = false;
  get("image-placeholder").hidden = true;
  get("viewer-stage").style.setProperty("--backdrop","url(" + JSON.stringify(url) + ")");
}
function renderOverlay() {
  const rows = state.result?.heatmap;
  const enabled = Array.isArray(rows) && rows.length > 0 && Array.isArray(rows[0]) && rows[0].length > 0;
  get("overlay-toggle").disabled = !enabled;
  const active = enabled && state.overlay;
  const map = get("heatmap");
  get("overlay-toggle").setAttribute("aria-pressed",String(active));
  map.hidden = !active;
  get("heatmap-legend").hidden = !active;
  map.replaceChildren();
  if (!active) return;
  map.style.gridTemplateColumns = "repeat(" + rows[0].length + ",1fr)";
  map.style.gridTemplateRows = "repeat(" + rows.length + ",1fr)";
  for (const row of rows) {
    for (const value of row) {
      const patch = el("span");
      if (finite(value) && Math.abs(value) > .015) {
        const alpha = Math.min(.82,Math.abs(value)*.73+.08);
        const hue = value > 0 ? "255,133,55" : "77,140,251";
        patch.style.backgroundColor = "rgba(" + hue + "," + alpha + ")";
      }
      map.append(patch);
    }
  }
}
function renderResult(result, selected) {
  state.result = result;
  const ordered = (result.predictions || []).slice().sort((a,b) => b.probability-a.probability);
  get("top-result").textContent = ordered.length ? name(ordered[0].label) : "Результат анализа";
  const truth = result.label || selected.label;
  get("truth").hidden = !truth;
  get("truth").textContent = truth ? "Разметка EuroSAT · " + name(truth) : "";
  get("prediction-list").replaceChildren();
  for (const item of ordered.slice(0,5)) {
    const row = el("li");
    row.append(...bar(name(item.label),item.probability));
    get("prediction-list").append(row);
  }
  if (!ordered.length) get("prediction-list").append(el("li","soft-empty","Нет рассчитанных оценок."));
  if (result.image_url) updateImage(result.image_url,selected.file ? "Загруженный снимок" : "Спутниковый снимок EuroSAT");
  get("record-name").textContent = selected.file || "EuroSAT · " + selected.id;
  get("record-source").textContent = (selected.file ? "Ваш снимок" : "Тестовая выборка") +
    " · " + conditions[state.condition].toLowerCase();
  get("reading-note").textContent = selected.file
    ? "Оценки относятся к десяти классам EuroSAT. Для вашего снимка нет эталонной разметки."
    : "Карта влияния показывает изменение оценки первого класса при закрытии участков снимка.";
  renderOverlay();
  renderNeighbors(result.neighbors || []);
}
function renderNeighbors(neighbors = []) {
  const list = get("neighbor-list");
  list.replaceChildren();
  for (const item of neighbors.slice(0,4)) {
    const button = el("button","neighbor-card");
    button.type = "button";
    button.dataset.id = item.id;
    const photo = el("img");
    photo.src = imagePath(item.id);
    photo.alt = "";
    const info = el("span","neighbor-content");
    info.append(el("strong","",name(item.label)),el("span","neighbor-score",percent(item.similarity)));
    button.append(photo,info);
    button.setAttribute("aria-label","Сравнить с похожим участком " + name(item.label) + " " + item.id);
    button.addEventListener("click",() => {
      get("preview-current").src = get("base-image").src;
      get("preview-neighbor").src = imagePath(item.id);
      get("preview-caption").textContent = name(item.label) + " · сходство " + percent(item.similarity);
      get("neighbor-preview").showModal();
    });
    list.append(button);
  }
  if (!neighbors.length) list.append(el("p","soft-empty","Похожие снимки появятся после анализа."));
}

async function analyze() {
  const selected = state.selected;
  if (!selected) return;
  state.run?.abort();
  const run = new AbortController();
  state.run = run;
  const body = selected.file ? {image:selected.data} : {example_id:selected.id};
  if (state.condition !== "clear") body.condition = state.condition;
  status("loading");
  error();
  get("overlay-toggle").disabled = true;
  try {
    const result = await request("/api/analyze",body,run.signal);
    if (state.run !== run) return;
    renderResult(result,selected);
    status("ready");
  } catch (problem) {
    if (run.signal.aborted) return;
    status("error");
    error(problem.message || "Проверьте снимок и повторите попытку.");
    get("top-result").textContent = "Анализ недоступен";
    get("truth").hidden = true;
    get("prediction-list").replaceChildren(el("li","soft-empty","Оценки недоступны."));
    state.result = null;
    renderOverlay();
    renderNeighbors();
  } finally {
    if (state.run === run) state.run = null;
  }
}
function makeSelection(selected, scroll = false) {
  state.selected = selected;
  state.condition = "clear";
  state.overlay = false;
  state.result = null;
  get("condition-select").value = "clear";
  get("condition-select").disabled = false;
  get("record-name").textContent = selected.file || "EuroSAT · " + selected.id;
  get("record-source").textContent = selected.file ? "Загруженный снимок" : "Тестовая выборка";
  get("truth").hidden = true;
  get("top-result").textContent = "Идёт анализ";
  get("prediction-list").replaceChildren(el("li","soft-empty","Модель оценивает изображение."));
  renderNeighbors();
  renderOverlay();
  renderSelected();
  if (scroll) get("workbench").scrollIntoView({block:"start"});
  return analyze();
}
function selectExample(record, scroll = false) {
  if (!record?.id) return;
  updateImage(imagePath(record.id),"Спутниковый снимок EuroSAT · " + name(record.label));
  makeSelection(record,scroll);
}
function renderSelected() {
  for (const button of get("example-gallery").querySelectorAll("button[data-id]")) {
    button.setAttribute("aria-pressed",String(button.dataset.id === state.selected?.id));
  }
}
function representativeOrder(examples) {
  const first = [];
  const rest = [];
  const seen = new Set();
  for (const item of examples) {
    if (seen.has(item.label)) rest.push(item);
    else {
      first.push(item);
      seen.add(item.label);
    }
  }
  return first.concat(rest);
}
function gallery() {
  const filter = get("gallery-filter").value;
  const rows = filter ? state.examples.filter(item => item.label === filter) : representativeOrder(state.examples);
  const container = get("example-gallery");
  container.replaceChildren();
  for (const record of rows.slice(0,state.galleryLimit)) {
    const button = el("button","gallery-card");
    button.type = "button";
    button.dataset.id = record.id;
    const photo = el("img");
    photo.src = imagePath(record.id);
    photo.alt = "";
    photo.loading = "lazy";
    button.append(photo,el("strong","",name(record.label)),el("small","",record.id));
    button.addEventListener("click",() => selectExample(record,true));
    container.append(button);
  }
  if (!rows.length) container.append(el("p","soft-empty","Нет снимков для выбранного класса."));
  get("gallery-count").textContent = "Показано " + Math.min(state.galleryLimit,rows.length) + " из " + rows.length;
  get("show-more").hidden = rows.length <= state.galleryLimit;
  renderSelected();
}
function filterOptions(classes) {
  const filter = get("gallery-filter");
  for (const label of classes) {
    const option = el("option","",name(label));
    option.value = label;
    filter.append(option);
  }
  filter.disabled = false;
}

function buildTable(id, records, entries, rowHook) {
  const list = get(id);
  list.replaceChildren();
  for (const record of records) {
    const row = el("tr");
    rowHook?.(row,record);
    for (const entry of entries) row.append(el("td","",entry(record)));
    list.append(row);
  }
}
function confusion(classes,matrix) {
  const table = get("confusion-table");
  table.replaceChildren();
  if (!classes.length || !matrix.length) return;
  const head = el("thead");
  const top = el("tr");
  const key = el("th","","Класс");
  key.scope = "col";
  top.append(key);
  for (const label of classes) {
    const column = el("th","",shortLabels[label] || label);
    column.scope = "col";
    column.title = name(label);
    top.append(column);
  }
  head.append(top);
  table.append(head);
  const rows = el("tbody");
  for (const [index,label] of classes.entries()) {
    const row = el("tr");
    const header = el("th","",name(label));
    header.scope = "row";
    row.append(header);
    const rowData = matrix[index] || [];
    const sum = rowData.reduce((total,value) => total + (Number(value)||0),0);
    for (const [column,target] of classes.entries()) {
      const value = rowData[column];
      const cell = el("td","",finite(value) ? integer.format(value) : "—");
      const proportion = sum && value ? value/sum : 0;
      cell.title = "Разметка · " + name(label) + ". Ответ · " + name(target);
      if (value && index === column) {
        cell.style.setProperty("--cell","rgba(59,111,50," + (.12+proportion*.86) + ")");
        if (proportion > .54) cell.style.setProperty("--cell-ink","#fff");
      } else if (value) {
        cell.style.setProperty("--cell","rgba(207,142,52," + (.15+proportion*.67) + ")");
      }
      row.append(cell);
    }
    rows.append(row);
  }
  table.append(rows);
}
function modelStudy(overview) {
  const counts = overview.dataset?.counts || {};
  const stats = get("split-list");
  stats.replaceChildren();
  for (const [key,label] of Object.entries(roles)) {
    const tile = el("div","stat");
    tile.append(el("span","",label),el("strong","",finite(counts[key]) ? integer.format(counts[key]) : "—"));
    stats.append(tile);
  }
  get("research-source").textContent = "Снимки " + (overview.dataset?.name || "EuroSAT RGB") +
    " · " + (overview.classes?.length || 10) + " классов земного покрова.";
  buildTable("method-rows",overview.models || [],[row => modelNames[row.id] || row.name,
    row => percent(row.accuracy),row => percent(row.macro_f1)],(row,record) => {
    row.dataset.selected = String(record.id === overview.selected_model);
  });
  const study = overview.calibration || {};
  if (finite(study.ece_before) && finite(study.ece_after)) {
    get("calibration-note").textContent = "Ошибка калибровки ECE · " +
      percent(study.ece_before) + " → " + percent(study.ece_after) + ".";
  }
  const robustness = get("robustness-list");
  robustness.replaceChildren();
  for (const metric of overview.robustness || []) {
    const line = el("div");
    line.append(...bar(conditions[metric.id] || metric.name,metric.accuracy,
      percent(metric.accuracy),"robustness-label"));
    robustness.append(line);
  }
  const classList = get("class-list");
  classList.replaceChildren();
  for (const metric of overview.class_metrics || []) {
    const line = el("div");
    line.append(...bar(name(metric.label),metric.recall,percent(metric.recall),"class-label"));
    if (finite(metric.support)) line.title = integer.format(metric.support) + " тестовых снимков";
    classList.append(line);
  }
  buildTable("selective-rows",overview.selective || [],[row => percent(row.threshold),
    row => percent(row.coverage),row => percent(row.accuracy)]);
  confusion(overview.classes || [],overview.confusion || []);
  get("research-content").hidden = false;
}
async function augmentationStudy() {
  try {
    const study = await request("/api/augmentation");
    if (!Array.isArray(study.results) || !study.results.length) return;
    buildTable("augmentation-rows",study.results,[row => conditions[row.condition] || row.condition,
      row => percent(row.clean_training?.accuracy),row => percent(row.augmented_training?.accuracy)]);
    const count = finite(study.panel_count) ? integer.format(study.panel_count) : "отдельные";
    get("augmentation-setup").textContent = "Доля верных ответов в дополнительной проверке · " + count + " снимков.";
    get("augmentation-note").textContent =
      "Дымка, размытие и низкое разрешение имитируются. В анализе снимков используется исходная модель.";
    get("augmentation-study").hidden = false;
  } catch {
  }
}

function fileAsDataURL(file) {
  return new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.addEventListener("load",() => resolve(reader.result),{once:true});
    reader.addEventListener("error",() => reject(new Error("Не удалось прочитать файл.")),{once:true});
    reader.readAsDataURL(file);
  });
}
get("upload-button").addEventListener("click",() => get("photo-file").click());
get("photo-file").addEventListener("change",async event => {
  const file = event.currentTarget.files[0];
  event.currentTarget.value = "";
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return error("Выберите изображение JPEG, PNG или WebP.");
  if (!file.size || file.size > 5*1024*1024) return error("Выберите непустое изображение размером до 5 МиБ.");
  try {
    const url = await fileAsDataURL(file);
    updateImage(url,"Ваш загруженный снимок");
    await makeSelection({file:file.name,data:url.split(",",2)[1]},true);
  } catch (problem) {
    error(problem.message);
  }
});
get("overlay-toggle").addEventListener("click",() => {
  state.overlay = !state.overlay;
  renderOverlay();
});
get("preview-close").addEventListener("click",() => get("neighbor-preview").close());
get("condition-select").addEventListener("change",event => {
  state.condition = event.currentTarget.value;
  analyze();
});
get("gallery-filter").addEventListener("change",() => {
  state.galleryLimit = 16;
  gallery();
});
get("show-more").addEventListener("click",() => {
  state.galleryLimit += 16;
  gallery();
});
async function init() {
  renderNeighbors();
  try {
    const [overview,source] = await Promise.all([request("/api/overview"),request("/api/examples")]);
    state.examples = Array.isArray(source.examples) ? source.examples : [];
    modelStudy(overview);
    augmentationStudy();
    filterOptions(overview.classes || [...new Set(state.examples.map(item => item.label))]);
    gallery();
    const first = state.examples.find(item => item.label === "River" && item.label === item.predicted &&
      item.confidence >= .6) || state.examples.find(item => item.label === "River") || state.examples[0];
    if (first) selectExample(first);
    else {
      status("error");
      get("image-placeholder").textContent = "В архиве пока нет снимков.";
    }
  } catch (problem) {
    status("error");
    error("Не удалось открыть лабораторию. " + problem.message);
    get("image-placeholder").textContent = "Архив недоступен";
  }
}
init();
