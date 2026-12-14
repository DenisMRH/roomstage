"use strict";

const $ = (id) => document.getElementById(id);
const modes = {
  A0: ["Без LoRA", "SDXL без LoRA"],
  A: ["С LoRA", "SDXL с LoRA"],
  B: ["Глубина", "LoRA с картой глубины"],
  C: ["Контуры", "LoRA с контурами Canny"],
  D: ["Обе карты", "LoRA с обеими картами"],
};
const styles = {
  Скандинавский: "Scandinavian style, pale oak, natural linen.",
  Минимализм: "Minimalist style, simple shapes, neutral colors.",
  Современный: "Contemporary design, clean lines, refined materials.",
  Классика: "Classic style, carved wood, elegant upholstery.",
};
const tasks = ["Гостиная", "Спальня", "Столовая"];
const prompts = [
  "A living room furnished with a large teal velvet sofa, oak legs, cream cushions and a wool throw. Soft daylight, realistic interior photograph, natural contact shadows.",
  "A bedroom furnished with a double bed, upholstered headboard, oatmeal linen bedding, soft pillows and an oak nightstand. Soft daylight, realistic interior photograph, natural contact shadows.",
  "A dining room furnished with a solid oak dining table and four matching upholstered dining chairs. Soft daylight, realistic interior photograph, natural contact shadows.",
];
const checked = () => [...$("modes").querySelectorAll("input:checked")].map((el) => el.value);
const task = () => Number($("settings").elements.task.value);
const running = (job) => job?.status === "running";
const countText = (n) => (n === 1 ? "1 вариант" : n === 5 ? "5 вариантов" : n + " варианта");
const jobURL = (id) => "/api/job/" + id;
let currentJob = null,
  active = null,
  photo = "/example/X",
  localPhoto = null,
  locked = false;
const example = { task: 0, prompt: prompts[0], seed: 815565843, modes: Object.keys(modes) };
let weightsReady = false,
  timer,
  revision = 0,
  uploadedFile = null;
const hint = $("hint").textContent;

async function request(path, data) {
  let response;
  try {
    response = await fetch(
      path,
      data
        ? {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
          }
        : {},
    );
  } catch {
    throw new Error("Нет связи со студией. Запустите сервер и обновите страницу.");
  }
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error || "Не удалось выполнить запрос.");
  return answer;
}

function notice(text = "", error = false) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
  $("notice").classList.toggle("error", error);
}

function controls(busy = locked) {
  locked = busy;
  $("inputs").disabled = busy;
  $("choose").disabled = busy;
  const n = checked().length;
  $("go").disabled = busy || !weightsReady || !n || !$("prompt").value.trim();
  $("go").querySelector("span").textContent = busy
    ? "Идёт генерация…"
    : n
      ? "Сгенерировать " + countText(n)
      : "Выберите режим";
  $("all").textContent = n === 5 ? "Снять все" : "Выбрать все";
  $("progress").hidden = !busy;
  if (!weightsReady) $("go").querySelector("span").textContent = "Для генерации нужны веса и GPU";
  for (const btn of $("styles").children) {
    btn.setAttribute("aria-pressed", String($("prompt").value.includes(styles[btn.textContent])));
  }
}

for (const [key, [short, label]] of Object.entries(modes)) {
  const option = document.createElement("label");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = true;
  input.value = key;
  input.onchange = () => controls();
  const badge = document.createElement("i");
  badge.textContent = key;
  option.append(input, label, badge);
  $("modes").append(option);
}
$("all").onclick = () => {
  const all = checked().length !== 5;
  for (const input of $("modes").querySelectorAll("input")) input.checked = all;
  controls();
};
function withoutStyle(text) {
  for (const style of Object.values(styles)) text = text.replace(style, "");
  return text.trim();
}
for (const [name, style] of Object.entries(styles)) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = name;
  btn.title = "Добавить или убрать стиль в промпте";
  btn.onclick = () => {
    const txt = $("prompt").value;
    const next = withoutStyle(txt) + (txt.includes(style) ? "" : " " + style);
    if (next.length > 600) return notice("Сократите промпт, чтобы добавить стиль.", true);
    $("prompt").value = next.trim();
    $("prompt").scrollTop = $("prompt").scrollHeight;
    controls();
  };
  $("styles").append(btn);
}
$("resetPrompt").onclick = () => {
  $("prompt").value = prompts[task()];
  controls();
};
for (const radio of document.querySelectorAll("[name=task]")) {
  radio.onchange = () => {
    const txt = $("prompt").value;
    if (!txt.trim() || prompts.includes(withoutStyle(txt))) {
      const style = Object.values(styles).find((s) => txt.includes(s));
      $("prompt").value = prompts[task()] + (style ? " " + style : "");
    } else {
      notice("Ваш текст сохранён. Если нужно, измените в нём назначение комнаты.");
    }
    controls();
  };
}
$("random").onclick = () => {
  $("seed").value = crypto.getRandomValues(new Uint32Array(1))[0];
};
$("prompt").oninput = () => controls();
$("slide").oninput = () => $("canvas").style.setProperty("--split", $("slide").value + "%");
function fullscreen(open) {
  document.body.classList.toggle("full", open);
  $("zoom")
    .querySelector("use")
    .setAttribute("href", open ? "#close" : "#expand");
  $("zoom").title = open ? "Свернуть" : "На весь экран";
  $("zoom").setAttribute("aria-label", $("zoom").title);
}
$("zoom").onclick = () => fullscreen(!document.body.classList.contains("full"));
document.addEventListener("keydown", (event) => {
  if ($("dialog").open) return;
  if (event.key === "Escape") fullscreen(false);
  if (event.target.matches("textarea,input")) return;
  if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
    const list = [...$("variants").querySelectorAll("button:not(:disabled)")];
    const index = list.findIndex((b) => b.dataset.mode === active);
    if (index !== -1)
      list[(index + (event.key === "ArrowLeft" ? -1 : 1) + list.length) % list.length].click();
  }
});

function showVariant(mode) {
  active = mode;
  $("canvas").classList.toggle("single", !mode);
  $("leftTag").textContent = mode ? "До" : "Исходник";
  $("current").textContent = mode ? modes[mode][1] : "";
  $("save").hidden = !mode;
  if (mode) {
    const path = (currentJob ? jobURL(currentJob.id) : "/example") + "/" + mode;
    if ($("after").getAttribute("src") !== path) $("after").src = path;
    $("after").alt = modes[mode][1];
    $("save").href = path;
    $("save").download = "RoomStage-" + (currentJob?.params.seed ?? example.seed) + "-" + mode + ".png";
  }
  for (const btn of $("variants").children)
    btn.setAttribute("aria-pressed", String(btn.dataset.mode === active));
}

function gallery(keys, ready) {
  const root = $("variants");
  const existing = [...root.children].map((b) => b.dataset.mode);
  if (existing.join() !== keys.join()) root.replaceChildren();
  keys.forEach((key, i) => {
    const button = root.children[i] || document.createElement("button");
    if (!button.parentNode) {
      button.className = "thumb";
      button.dataset.mode = key;
      button.title = modes[key][1];
      button.setAttribute("aria-label", modes[key][1]);
      button.onclick = () => showVariant(key);
      const mini = document.createElement("div");
      mini.className = "mini";
      const index = document.createElement("span");
      index.textContent = key;
      mini.append(index);
      button.append(mini, modes[key][0]);
      root.append(button);
    }
    button.disabled = !ready.includes(key);
    const tile = button.firstElementChild;
    if (!button.disabled && !tile.querySelector("img")) {
      const img = new Image();
      img.alt = "";
      img.src = (currentJob ? jobURL(currentJob.id) : "/example") + "/" + key;
      tile.prepend(img);
    }
  });
  root.hidden = keys.length === 0;
  showVariant(ready.includes(active) ? active : ready[0] || null);
}

function resetView(src, caption, demo = false) {
  clearTimeout(timer);
  revision++;
  if (localPhoto && localPhoto !== src) {
    URL.revokeObjectURL(localPhoto);
    localPhoto = null;
    uploadedFile = null;
  }
  photo = src;
  active = null;
  $("before").src = src;
  $("source").textContent = caption;
  $("canvas").classList.toggle("demo", demo);
  $("hint").textContent = demo
    ? hint
    : "Студия сохранит фото без метаданных и описание в папке work/studio.";
  $("variants").replaceChildren();
  $("slide").value = demo ? 38 : 24;
  $("slide").oninput();
  notice();
}

function restore(params) {
  $("settings").elements.task.value = String(params.task);
  $("seed").value = params.seed;
  $("prompt").value = params.prompt;
  for (const box of $("modes").querySelectorAll("input")) box.checked = params.modes.includes(box.value);
}

function showExample() {
  currentJob = null;
  resetView("/example/X", "Пример", true);
  restore(example);
  gallery(example.modes, example.modes);
  controls(false);
}

async function upload(file) {
  if (!file || locked) return;
  if (file.size > 15 * 1024 ** 2 || !["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    return notice("Выберите JPEG, PNG или WebP до 15 МБ.", true);
  }
  const url = URL.createObjectURL(file),
    img = new Image();
  img.src = url;
  try {
    await img.decode();
    const w = img.naturalWidth,
      h = img.naturalHeight;
    if (w * h > 32000000 || Math.min(w, h) < 128 || Math.max(w, h) > 4 * Math.min(w, h)) {
      throw new Error();
    }
  } catch {
    URL.revokeObjectURL(url);
    return notice(
      "Проверьте фото. Нужно от 128 пикселей по каждой стороне, до 32 Мп и пропорции до 4 к 1.",
      true,
    );
  }
  currentJob = null;
  resetView(url, file.name);
  localPhoto = url;
  uploadedFile = file;
  gallery([], []);
  controls(false);
}
$("choose").onclick = () => $("file").click();
$("file").onchange = () => {
  upload($("file").files[0]);
  $("file").value = "";
};
for (const name of ["dragover", "drop"]) window.addEventListener(name, (event) => event.preventDefault());
$("canvas").ondragover = () => {
  if (!locked) $("canvas").classList.add("drag");
};
$("canvas").ondragleave = () => $("canvas").classList.remove("drag");
$("canvas").ondrop = (event) => {
  $("canvas").classList.remove("drag");
  upload(event.dataTransfer.files[0]);
};

async function readPhoto() {
  let blob = uploadedFile;
  if (!blob) {
    const response = await fetch(photo);
    if (!response.ok) throw new Error("Не удалось прочитать исходник.");
    blob = await response.blob();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("Не удалось прочитать фото."));
    reader.readAsDataURL(blob);
  });
}

function showJob(job, initial = true) {
  currentJob = job;
  if (initial) {
    resetView(jobURL(job.id) + "/X", tasks[job.params.task]);
    restore(job.params);
  }
  const ready = Object.keys(job.outputs);
  gallery(job.params.modes, ready);
  controls(running(job));
  $("progress").firstElementChild.style.width =
    Math.max(5, (100 * ready.length) / job.params.modes.length) + "%";
  if (job.status === "done") {
    notice("Готово · " + countText(ready.length) + " · seed " + job.params.seed);
  } else {
    notice(job.message, !locked);
  }
  if (locked) {
    const current = revision;
    timer = setTimeout(async () => {
      try {
        const latest = await request(jobURL(job.id));
        if (revision === current) showJob(latest, false);
      } catch (err) {
        if (revision === current) {
          controls(false);
          notice(err.message, true);
        }
      }
    }, 1200);
  }
}

async function submit() {
  if (locked || !weightsReady) return;
  if (Number($("seed").value) > 4294967295)
    return notice("Seed должен быть от 0 до 4294967295.", true);
  controls(true);
  $("progress").firstElementChild.style.width = "3%";
  notice("Подготавливаем запрос…");
  try {
    const job = await request("/api/generate", {
      photo: await readPhoto(),
      prompt: $("prompt").value,
      task: task(),
      seed: Number($("seed").value),
      modes: checked(),
    });
    showJob(job);
    if (matchMedia("(max-width:900px)").matches) $("canvas").scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    controls(false);
    notice(err.message, true);
  }
}
$("settings").onsubmit = (e) => {
  e.preventDefault();
  submit();
};

function dialog(title) {
  $("dialog").querySelector("h2").textContent = title;
  $("content").replaceChildren();
  $("dialog").showModal();
}
$("dismiss").onclick = () => $("dialog").close();
$("help").onclick = () => {
  dialog("Как это работает");
  $("content").append($("guide").content.cloneNode(true));
};
$("past").onclick = async () => {
  dialog("История запусков");
  try {
    const jobs = await request("/api/history");
    if (!jobs.length) {
      const text = document.createElement("p");
      text.textContent = "Здесь появятся ваши генерации.";
      $("content").append(text);
    }
    for (const job of [...jobs, null]) {
      const button = document.createElement("button");
      button.className = "entry";
      const thumb = new Image();
      thumb.alt = "";
      thumb.src = job ? jobURL(job.id) + "/" + (Object.keys(job.outputs)[0] || "X") : "/example/A0";
      const span = document.createElement("span");
      span.textContent = job
        ? tasks[job.params.task] +
          " · " +
          new Date(job.started).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" })
        : "Пример RoomStage";
      const detail = document.createElement("small");
      detail.textContent = job
        ? job.status === "done"
          ? countText(job.params.modes.length)
          : job.message
        : "Гостиная · 5 вариантов";
      const prompt = document.createElement("small");
      prompt.textContent = (job?.params || example).prompt;
      span.append(detail, prompt);
      button.append(thumb, span);
      button.disabled = locked;
      button.onclick = () => {
        if (job) showJob(job);
        else showExample();
        $("dialog").close();
      };
      $("content").append(button);
    }
  } catch (err) {
    $("content").textContent = err.message;
  }
};

async function start() {
  controls(true);
  try {
    weightsReady = (await request("/api/health")).weights;
    const latest = (await request("/api/history"))[0];
    if (running(latest)) showJob(latest);
    else showExample();
  } catch (err) {
    notice(err.message, true);
  }
}
start();
