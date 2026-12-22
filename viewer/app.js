/* weather-seg static viewer. Plain JS, no build step, no backend. */
(function () {
  "use strict";

  const CONDITIONS = ["fog", "night", "rain", "snow", "glare"];
  const SEVERITIES = [
    { key: "clean", label: "Clean" },
    { key: "1", label: "Mild (1)" },
    { key: "3", label: "Moderate (3)" },
    { key: "5", label: "Severe (5)" },
  ];
  const SEVERITY_ALIASES = { mild: "1", moderate: "3", severe: "5", clean: "clean", 1: "1", 3: "3", 5: "5" };

  // Official Cityscapes colours, trainId order.
  const CLASSES = [
    ["road", [128, 64, 128]],
    ["sidewalk", [244, 35, 232]],
    ["building", [70, 70, 70]],
    ["wall", [102, 102, 156]],
    ["fence", [190, 153, 153]],
    ["pole", [153, 153, 153]],
    ["traffic light", [250, 170, 30]],
    ["traffic sign", [220, 220, 0]],
    ["vegetation", [107, 142, 35]],
    ["terrain", [152, 251, 152]],
    ["sky", [70, 130, 180]],
    ["person", [220, 20, 60]],
    ["rider", [255, 0, 0]],
    ["car", [0, 0, 142]],
    ["truck", [0, 0, 70]],
    ["bus", [0, 60, 100]],
    ["train", [0, 80, 100]],
    ["motorcycle", [0, 0, 230]],
    ["bicycle", [119, 11, 32]],
  ];

  const MODEL_SHORT = {
    A1: "A1 (Baseline B0)",
    A2: "A2 (B0 fine-tuned)",
    A3: "A3 (B0 + weather aug)",
    A4: "WeatherSeg-B0 (hardened B0 + B5 distill)",
    segformer_b5: "SegFormer-B5",
    mask2former_swin_l: "Mask2Former Swin-L",
    eomt_large: "EoMT-Large",
    ground_truth: "Ground truth",
  };

  const state = {
    bundle: null,
    manifest: null,
    scenes: [],
    sceneIndex: 0,
    condition: "fog",
    severity: 0,
    left: "A1",
    right: "A4",
    mode: "prediction",
    inputOnly: false,
    opacity: 1.0,
    split: 50,
    sortKey: null,
    sortDir: "desc",
    metric: "miou",
    sweepDetail: true,
    filter: "",
    galleryFilter: "all",
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      Object.entries(attrs).forEach(([k, v]) => {
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
        else if (v !== null && v !== undefined) node.setAttribute(k, v);
      });
    }
    (children || []).forEach((c) => {
      if (c === null || c === undefined) return;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    });
    return node;
  }

  function fmt(v, digits) {
    if (v === null || v === undefined || Number.isNaN(v)) return null;
    return Number(v).toFixed(digits === undefined ? 2 : digits);
  }

  function fmtSigned(v, digits) {
    if (v === null || v === undefined || Number.isNaN(v)) return null;
    const n = Number(v);
    return (n > 0 ? "+" : "") + n.toFixed(digits === undefined ? 2 : digits);
  }

  function pendingCell() {
    return el("span", { class: "pending-text", text: "pending" });
  }

  async function fetchJson(url) {
    try {
      const res = await fetch(url, { cache: "no-cache" });
      if (!res.ok) return null;
      return await res.json();
    } catch (err) {
      return null;
    }
  }

  function modelById(id) {
    return (state.bundle && state.bundle.models.find((m) => m.id === id)) || null;
  }

  // Gate text in results.json uses the ablation ID A4; show the display name instead.
  function displayText(text) {
    return String(text || "").replace(/\bA4\b/g, "WeatherSeg-B0");
  }

  function shortName(id) {
    return MODEL_SHORT[id] || id;
  }

  // ---------------------------------------------------------------- summary

  function renderSummary() {
    const root = $("summary");
    root.replaceChildren();
    const a1 = modelById("A1");
    const a4 = modelById("A4");
    const get = (m, path) => {
      let node = m;
      for (const k of path) {
        if (!node || node[k] === null || node[k] === undefined) return null;
        node = node[k];
      }
      return typeof node === "number" ? node : null;
    };
    const diff = (path) => {
      const x = get(a4, path);
      const y = get(a1, path);
      return x === null || y === null ? null : x - y;
    };
    const cards = [
      {
        label: "BDD100K low-light road IoU",
        value: diff(["bdd100k", "low_light", "road_iou"]),
        detail: "WeatherSeg-B0 vs released B0 (A1), darkest 20% of BDD100K val",
        highlight: true,
      },
      {
        label: "BDD100K overall mIoU",
        value: diff(["bdd100k", "overall", "miou"]),
        detail: "WeatherSeg-B0 vs A1, zero-shot BDD100K val",
      },
      {
        label: "BDD100K overall road IoU",
        value: diff(["bdd100k", "overall", "road_iou"]),
        detail: "WeatherSeg-B0 vs A1 (gate G2 target +3.0)",
      },
      {
        label: "Clean Cityscapes mIoU",
        value: diff(["clean_cityscapes", "miou"]),
        detail: "WeatherSeg-B0 vs A1 (gate G4 allows down to -1.5)",
      },
      {
        label: "Synthetic sweep mean mIoU",
        value: diff(["weather_sweep", "mean_miou"]),
        detail: "WeatherSeg-B0 vs A1 (gate G2 target +5.0)",
      },
    ];
    cards.forEach((c) => {
      const v = fmtSigned(c.value);
      root.appendChild(
        el("div", { class: "card" + (c.highlight ? " highlight" : "") }, [
          el("div", { class: "card-label", text: c.label }),
          v === null
            ? el("div", { class: "card-value pending-text", text: "pending" })
            : el("div", { class: "card-value", text: v }),
          el("div", { class: "card-detail", text: c.detail }),
        ])
      );
    });
  }

  // ---------------------------------------------------------------- scenes

  // The rendered manifest (schema_version 1) stores Cityscapes sweep samples as a flat
  // list keyed by scene, condition, and severity, plus a BDD100K sample list. Convert it
  // to the scene/frames layout the viewer uses.
  function renderedFrame(sample) {
    const files = sample.files || {};
    const metrics = {};
    Object.entries(sample.metrics || {}).forEach(([k, v]) => {
      metrics[k.toUpperCase()] = v;
    });
    return {
      image: files.rgb,
      ground_truth: files.gt,
      predictions: { A1: files.a1, A4: files.a4 },
      metrics,
    };
  }

  function scenesFromRenderedManifest(manifest) {
    const scenes = [];
    const sweep = manifest.sweep || {};
    (sweep.scenes || []).forEach((idx) => {
      const frames = {};
      let imageId = "";
      (sweep.samples || [])
        .filter((sample) => sample.scene_index === idx)
        .forEach((sample) => {
          imageId = sample.image_id || imageId;
          const frame = renderedFrame(sample);
          if (sample.condition === "clean") frames.clean = frame;
          else if (CONDITIONS.includes(sample.condition)) {
            const key = SEVERITY_ALIASES[sample.severity] || SEVERITY_ALIASES[sample.severity_level];
            if (!key) return;
            frames[sample.condition] = frames[sample.condition] || {};
            frames[sample.condition][key] = frame;
          }
        });
      scenes.push({
        id: "cs_" + idx,
        title: "Cityscapes val scene " + idx + (imageId ? " (" + imageId + ")" : ""),
        dataset: "cityscapes",
        gallery: null,
        note: "",
        slice: null,
        frames,
      });
    });
    ((manifest.bdd100k || {}).samples || []).forEach((sample) => {
      const failure = String(sample.category || "").includes("failure");
      const sliceLabel = sample.slice ? sample.slice.replace("_", "-") + " " : "";
      scenes.push({
        id: "bdd_" + sample.index,
        title: "BDD100K " + sliceLabel + "frame " + sample.index,
        dataset: "bdd100k",
        gallery: failure ? "failure" : "win",
        note: sample.note || "",
        slice: sample.slice || null,
        frames: { clean: renderedFrame(sample) },
      });
    });
    return scenes;
  }

  function normalizeManifest(manifest) {
    if (manifest && !Array.isArray(manifest.scenes) && (manifest.sweep || manifest.bdd100k)) {
      return scenesFromRenderedManifest(manifest);
    }
    const scenes = (manifest && Array.isArray(manifest.scenes) ? manifest.scenes : []).map((s, i) => {
      const frames = {};
      const raw = s.frames || s.variants || {};
      Object.entries(raw).forEach(([cond, value]) => {
        if (!value || typeof value !== "object") return;
        if (cond === "clean") {
          frames.clean = value;
          return;
        }
        if (CONDITIONS.includes(cond)) {
          frames[cond] = {};
          Object.entries(value).forEach(([sev, frame]) => {
            const key = SEVERITY_ALIASES[sev];
            if (key && key !== "clean") frames[cond][key] = frame;
          });
        }
      });
      if (!Object.keys(frames).length && (s.image || s.predictions)) {
        frames.clean = s;
      }
      return {
        id: s.id || "scene_" + i,
        title: s.title || s.id || "Scene " + (i + 1),
        dataset: s.dataset || (frames.fog || frames.night ? "cityscapes" : "bdd100k"),
        gallery: s.gallery || s.category || null,
        note: s.note || "",
        slice: s.slice || null,
        frames,
      };
    });
    return scenes;
  }

  function visibleScenes() {
    const ds = $("scene-dataset").value;
    return state.scenes.filter((s) => ds === "all" || s.dataset === ds);
  }

  function currentScene() {
    const list = visibleScenes();
    if (!list.length) return null;
    if (state.sceneIndex >= list.length) state.sceneIndex = 0;
    return list[state.sceneIndex];
  }

  function currentFrame(scene) {
    if (!scene) return null;
    if (scene.dataset !== "cityscapes" || state.severity === 0) {
      return scene.frames.clean || scene.frames[Object.keys(scene.frames)[0]] || null;
    }
    const sev = SEVERITIES[state.severity].key;
    return (scene.frames[state.condition] && scene.frames[state.condition][sev]) || null;
  }

  function assetUrl(path) {
    if (!path) return null;
    if (/^(https?:)?\//.test(path) || path.startsWith("assets/")) return path;
    return "assets/samples/" + path;
  }

  function populateSceneSelect() {
    const sel = $("scene-select");
    sel.replaceChildren();
    const list = visibleScenes();
    if (!list.length) {
      sel.appendChild(el("option", { value: "", text: "No sample scenes yet" }));
      sel.disabled = true;
      return;
    }
    sel.disabled = false;
    list.forEach((s, i) => {
      const tag = s.dataset === "bdd100k" ? "BDD100K" + (s.slice ? " / " + s.slice.replace("_", "-") : "") : "Cityscapes";
      sel.appendChild(el("option", { value: String(i), text: tag + ": " + s.title }));
    });
    sel.value = String(Math.min(state.sceneIndex, list.length - 1));
  }

  function renderedModelIds() {
    // Only offer models that have rendered predictions in the sample manifest.
    const ids = new Set();
    state.scenes.forEach((scene) => {
      Object.values(scene.frames).forEach((frame) => {
        const list = frame && frame.predictions ? [frame] : Object.values(frame || {});
        list.forEach((f) => Object.keys((f && f.predictions) || {}).forEach((k) => f.predictions[k] && ids.add(k)));
      });
    });
    return ids;
  }

  function populateModelSelects() {
    const available = renderedModelIds();
    const ids = ["A1", "A2", "A3", "A4", "segformer_b5", "mask2former_swin_l", "eomt_large"].filter(
      (m) => !available.size || available.has(m)
    );
    if (!ids.includes(state.left) && ids.length) state.left = ids[0];
    if (!ids.includes(state.right) && ids.length) state.right = ids[ids.length - 1];
    [["model-left", state.left], ["model-right", state.right]].forEach(([id, value]) => {
      const sel = $(id);
      sel.replaceChildren();
      ids.forEach((m) => sel.appendChild(el("option", { value: m, text: shortName(m) })));
      sel.value = value;
    });
  }

  function renderConditionPicker() {
    const root = $("condition-picker");
    root.replaceChildren();
    CONDITIONS.forEach((c) => {
      root.appendChild(
        el("button", {
          type: "button",
          role: "radio",
          "aria-checked": String(state.condition === c),
          class: state.condition === c ? "active" : "",
          text: c.charAt(0).toUpperCase() + c.slice(1),
          onclick: () => {
            state.condition = c;
            renderConditionPicker();
            renderCompare();
          },
        })
      );
    });
  }

  function layerContent(layer, frame, modelId, side) {
    layer.replaceChildren();
    if (!frame) return;
    const image = assetUrl(frame.image || frame.input);
    if (image) layer.appendChild(el("img", { src: image, alt: "Input frame" }));
    if (state.inputOnly) return;
    let overlay = null;
    let alt = "";
    if (state.mode === "ground_truth") {
      overlay = assetUrl(frame.ground_truth || frame.gt);
      alt = "Ground truth";
    } else if (state.mode === "error") {
      overlay = assetUrl(frame.errors && frame.errors[modelId]);
      alt = shortName(modelId) + " error map";
      if (!overlay && frame.predictions) {
        overlay = assetUrl(frame.predictions[modelId]);
        alt = shortName(modelId) + " prediction";
      }
    } else {
      overlay = assetUrl(frame.predictions && frame.predictions[modelId]);
      alt = shortName(modelId) + " prediction";
    }
    if (overlay) {
      const img = el("img", { class: "overlay", src: overlay, alt });
      img.style.opacity = String(state.opacity);
      layer.appendChild(img);
    } else if (image) {
      layer.appendChild(
        el("div", {
          class: "readout-meta",
          text: "",
        })
      );
    }
    void side;
  }

  function setSplit(pct) {
    state.split = Math.max(0, Math.min(100, pct));
    $("layer-left").style.clipPath = "inset(0 " + (100 - state.split) + "% 0 0)";
    $("divider").style.left = state.split + "%";
    $("divider").setAttribute("aria-valuenow", String(Math.round(state.split)));
  }

  function metricFor(frame, modelId) {
    if (!frame || !frame.metrics || !frame.metrics[modelId]) return null;
    return frame.metrics[modelId];
  }

  function renderReadout(scene, frame) {
    const root = $("frame-readout");
    root.replaceChildren();
    const sevLabel = SEVERITIES[state.severity].label;
    const condLabel =
      scene && scene.dataset === "cityscapes" && state.severity > 0
        ? state.condition.charAt(0).toUpperCase() + state.condition.slice(1) + ", " + sevLabel
        : scene && scene.dataset === "bdd100k"
          ? "BDD100K" + (scene.slice ? " (" + scene.slice.replace("_", " ") + ")" : "")
          : "Clean";
    root.appendChild(el("div", { class: "readout-meta", text: "Frame condition: " + condLabel }));
    [state.left, state.right].forEach((id, idx) => {
      const m = metricFor(frame, id);
      const block = el("div", { class: "readout-block" }, [
        el("h3", { text: (idx === 0 ? "Left: " : "Right: ") + shortName(id) }),
      ]);
      const rows = [
        ["Road IoU", m ? fmt(m.road_iou) : null],
        ["mIoU", m ? fmt(m.miou) : null],
      ];
      if (m && m.road_sidewalk_iou !== undefined) rows.push(["Road + sidewalk IoU", fmt(m.road_sidewalk_iou)]);
      rows.forEach(([label, value]) => {
        block.appendChild(
          el("div", { class: "readout-row" }, [
            el("span", { text: label }),
            value === null ? pendingCell() : el("span", { text: value }),
          ])
        );
      });
      root.appendChild(block);
    });
    const ml = metricFor(frame, state.left);
    const mr = metricFor(frame, state.right);
    if (ml && mr && ml.road_iou !== undefined && mr.road_iou !== undefined) {
      root.appendChild(
        el("div", { class: "readout-block" }, [
          el("h3", { text: "Right minus left" }),
          el("div", { class: "readout-row" }, [
            el("span", { text: "Road IoU" }),
            el("span", { text: fmtSigned(mr.road_iou - ml.road_iou) }),
          ]),
          el("div", { class: "readout-row" }, [
            el("span", { text: "mIoU" }),
            el("span", { text: fmtSigned(mr.miou - ml.miou) }),
          ]),
        ])
      );
    }
  }

  function renderCompare() {
    const scene = currentScene();
    const frame = currentFrame(scene);
    const empty = $("compare-empty");
    $("severity-output").textContent = SEVERITIES[state.severity].label;
    const weatherOn = !scene || scene.dataset === "cityscapes";
    $("severity-slider").disabled = !weatherOn;
    $("condition-picker").querySelectorAll("button").forEach((b) => {
      b.disabled = !weatherOn;
    });

    if (!state.scenes.length) {
      empty.hidden = false;
      empty.replaceChildren(
        el("div", {}, [
          el("strong", { text: "Sample scenes not rendered yet" }),
          el("span", {
            text: "Qualitative frames (inputs, ground truth, and A1/WeatherSeg-B0 predictions) will appear here once viewer/assets/samples/manifest.json and its images are added. The controls are wired up and need no code change.",
          }),
        ])
      );
    } else if (!frame) {
      empty.hidden = false;
      empty.replaceChildren(
        el("div", {}, [
          el("strong", { text: "No frame for this condition" }),
          el("span", { text: "This scene has no rendered image for the selected condition and severity." }),
        ])
      );
    } else {
      empty.hidden = true;
    }

    layerContent($("layer-left"), frame, state.left, "left");
    layerContent($("layer-right"), frame, state.right, "right");
    const modeSuffix =
      state.inputOnly ? " (input)" : state.mode === "ground_truth" ? " (ground truth)" : state.mode === "error" ? " (errors)" : "";
    $("tag-left").textContent = (state.mode === "ground_truth" && !state.inputOnly ? "Ground truth" : shortName(state.left)) + (state.mode === "ground_truth" ? "" : modeSuffix);
    $("tag-right").textContent = (state.mode === "ground_truth" && !state.inputOnly ? "Ground truth" : shortName(state.right)) + (state.mode === "ground_truth" ? "" : modeSuffix);
    renderReadout(scene, frame);
    $("scene-note").textContent = scene && scene.note ? scene.title + ": " + scene.note : "";
  }

  function renderLegend() {
    const root = $("class-legend");
    root.replaceChildren();
    CLASSES.forEach(([name, rgb], idx) => {
      const drivable = idx < 2;
      root.appendChild(
        el("span", { class: "legend-item" + (drivable ? " drivable" : "") }, [
          el("span", { class: "swatch", style: "background: rgb(" + rgb.join(",") + ")" }),
          name + (drivable ? " (drivable)" : ""),
        ])
      );
    });
  }

  function bindCompareControls() {
    $("scene-dataset").addEventListener("change", () => {
      state.sceneIndex = 0;
      populateSceneSelect();
      renderCompare();
    });
    $("scene-select").addEventListener("change", (e) => {
      state.sceneIndex = Number(e.target.value) || 0;
      renderCompare();
    });
    const step = (d) => {
      const n = visibleScenes().length;
      if (!n) return;
      state.sceneIndex = (state.sceneIndex + d + n) % n;
      $("scene-select").value = String(state.sceneIndex);
      renderCompare();
    };
    $("scene-prev").addEventListener("click", () => step(-1));
    $("scene-next").addEventListener("click", () => step(1));
    $("severity-slider").addEventListener("input", (e) => {
      state.severity = Number(e.target.value);
      renderCompare();
    });
    $("model-left").addEventListener("change", (e) => {
      state.left = e.target.value;
      renderCompare();
    });
    $("model-right").addEventListener("change", (e) => {
      state.right = e.target.value;
      renderCompare();
    });
    $("overlay-opacity").addEventListener("input", (e) => {
      state.opacity = Number(e.target.value) / 100;
      $("opacity-output").textContent = e.target.value + "%";
      renderCompare();
    });
    $("view-mode").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        state.mode = b.dataset.mode;
        $("view-mode").querySelectorAll("button").forEach((o) => {
          o.classList.toggle("active", o === b);
          o.setAttribute("aria-checked", String(o === b));
        });
        renderCompare();
      });
    });
    $("input-only").addEventListener("change", (e) => {
      state.inputOnly = e.target.checked;
      renderCompare();
    });

    const stage = $("compare-stage");
    const divider = $("divider");
    let dragging = false;
    const updateFromEvent = (ev) => {
      const rect = stage.getBoundingClientRect();
      if (!rect.width) return;
      setSplit(((ev.clientX - rect.left) / rect.width) * 100);
    };
    stage.addEventListener("pointerdown", (ev) => {
      dragging = true;
      stage.setPointerCapture(ev.pointerId);
      updateFromEvent(ev);
    });
    stage.addEventListener("pointermove", (ev) => {
      if (dragging) updateFromEvent(ev);
    });
    const stop = () => {
      dragging = false;
    };
    stage.addEventListener("pointerup", stop);
    stage.addEventListener("pointercancel", stop);
    divider.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowLeft") setSplit(state.split - 2);
      else if (ev.key === "ArrowRight") setSplit(state.split + 2);
      else if (ev.key === "Home") setSplit(0);
      else if (ev.key === "End") setSplit(100);
      else return;
      ev.preventDefault();
    });
    setSplit(50);
  }

  // ---------------------------------------------------------------- table

  function tableColumns() {
    const metric = state.metric;
    const cols = [
      { key: "label", label: "Model", group: "", text: true, get: (m) => m.label },
      { key: "params", label: "Params (M)", group: "", get: (m) => (m.params ? m.params / 1e6 : null), digits: 1 },
      { key: "clean", label: metric === "miou" ? "mIoU" : metric === "road_iou" ? "Road IoU" : "Road+sidewalk", group: "Clean Cityscapes", get: (m) => m.clean_cityscapes && m.clean_cityscapes[metric] },
    ];
    [
      ["overall", "BDD100K overall"],
      ["low_light", "BDD100K low-light"],
      ["daytime", "BDD100K daytime"],
    ].forEach(([slice, group]) => {
      cols.push({
        key: "bdd_" + slice,
        label: metric === "miou" ? "mIoU" : metric === "road_iou" ? "Road IoU" : "Road+sidewalk",
        group,
        get: (m) => m.bdd100k && m.bdd100k[slice] && m.bdd100k[slice][metric],
      });
    });
    cols.push({
      key: "sweep_mean",
      label: "Mean mIoU",
      group: "Weather sweep",
      get: (m) => m.weather_sweep && m.weather_sweep.mean_miou,
    });
    if (state.sweepDetail) {
      CONDITIONS.forEach((c) => {
        cols.push({
          key: "sweep_" + c,
          label: c.charAt(0).toUpperCase() + c.slice(1),
          group: "Sweep mean mIoU",
          get: (m) =>
            m.weather_sweep && m.weather_sweep.conditions[c] ? m.weather_sweep.conditions[c].mean_miou : null,
        });
      });
    }
    cols.push({
      key: "sweep_drop",
      label: "Rel. drop %",
      group: "Clean to sweep",
      get: (m) => m.weather_sweep_drop && m.weather_sweep_drop.relative_drop_pct,
      lowerBetter: true,
    });
    return cols;
  }

  function renderTable() {
    const table = $("results-table");
    table.replaceChildren();
    if (!state.bundle) {
      table.appendChild(el("tbody", {}, [el("tr", {}, [el("td", { text: "results.json could not be loaded." })])]));
      return;
    }
    const cols = tableColumns();
    const eff = state.bundle.efficiency || {};
    const thead = el("thead");
    const hr = el("tr");
    cols.forEach((c) => {
      const th = el("th", { scope: "col", "data-key": c.key }, [el("span", { class: "group", text: c.group || "\u00a0" }), c.label]);
      if (state.sortKey === c.key) th.setAttribute("aria-sort", state.sortDir === "asc" ? "ascending" : "descending");
      th.addEventListener("click", () => {
        if (state.sortKey === c.key) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        else {
          state.sortKey = c.key;
          state.sortDir = c.text ? "asc" : "desc";
        }
        renderTable();
      });
      hr.appendChild(th);
    });
    const extra = [
      ["onnx_size", "FP16 / INT8 MB", "ONNX size"],
      ["lat_gpu", "FP16 GPU p50 ms", "Latency"],
      ["lat_cpu", "INT8 CPU p50 ms", "Latency"],
    ];
    extra.forEach(([key, label, group]) => {
      hr.appendChild(el("th", { scope: "col", "data-key": key, class: "nosort" }, [el("span", { class: "group", text: group }), label]));
    });
    thead.appendChild(hr);
    table.appendChild(thead);

    let rows = state.bundle.models.slice();
    if (state.filter) {
      const f = state.filter.toLowerCase();
      rows = rows.filter((m) => (m.label + " " + m.id).toLowerCase().includes(f));
    }
    if (state.sortKey) {
      const col = cols.find((c) => c.key === state.sortKey);
      if (col) {
        rows.sort((a, b) => {
          const va = col.get(a);
          const vb = col.get(b);
          if (col.text) return state.sortDir === "asc" ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
          if (va === null || va === undefined) return 1;
          if (vb === null || vb === undefined) return -1;
          return state.sortDir === "asc" ? va - vb : vb - va;
        });
      }
    }
    const best = {};
    cols.forEach((c) => {
      if (c.text || c.key === "params") return;
      const vals = state.bundle.models.map((m) => c.get(m)).filter((v) => v !== null && v !== undefined);
      if (vals.length) best[c.key] = c.lowerBetter ? Math.min(...vals) : Math.max(...vals);
    });

    const tbody = el("tbody");
    rows.forEach((m) => {
      const tr = el("tr", { class: m.id === "A4" ? "row-a4" : "" });
      cols.forEach((c) => {
        const v = c.get(m);
        const td = el("td");
        if (c.text) td.textContent = v;
        else if (v === null || v === undefined) td.appendChild(pendingCell());
        else td.textContent = fmt(v, c.digits);
        if (best[c.key] !== undefined && v === best[c.key]) td.classList.add("best");
        tr.appendChild(td);
      });
      const lat = eff.latency || {};
      const sizes = eff.sizes_mb || {};
      if (m.id === "A4") {
        const size = [sizes.fp16_mb, sizes.int8_mb].map((x) => (x === null || x === undefined ? "pending" : fmt(x, 1)));
        tr.appendChild(el("td", { text: size.join(" / "), class: size.includes("pending") ? "pending" : "" }));
        [lat.onnx_gpu_fp16, lat.onnx_cpu_int8].forEach((entry) => {
          const td = el("td");
          if (entry && entry.p50_ms !== null && entry.p50_ms !== undefined) td.textContent = fmt(entry.p50_ms);
          else td.appendChild(pendingCell());
          tr.appendChild(td);
        });
      } else {
        for (let i = 0; i < 3; i += 1) tr.appendChild(el("td", { class: "readout-meta", text: "\u2013" }));
      }
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    const n = (state.bundle.protocol && state.bundle.protocol.sweep_images_per_cell) || [];
    $("table-footnote").textContent =
      "Best value per column is highlighted. Sweep condition columns average the mild, moderate, and severe cells." +
      (n.length ? " Synthetic sweep scored on n=" + n.join(", ") + " Cityscapes val images per cell." : "") +
      " ONNX size and latency are reported for WeatherSeg-B0, the exported model; other models show \u2013.";
  }

  function bindTableControls() {
    $("table-filter").addEventListener("input", (e) => {
      state.filter = e.target.value.trim();
      renderTable();
    });
    $("table-metric").addEventListener("change", (e) => {
      state.metric = e.target.value;
      renderTable();
    });
    $("table-sweep-detail").addEventListener("change", (e) => {
      state.sweepDetail = e.target.checked;
      renderTable();
    });
  }

  // ---------------------------------------------------------------- gallery

  function frameThumb(frame, key, caption) {
    let src = null;
    if (key === "image") src = frame.image || frame.input;
    else if (key === "ground_truth") src = frame.ground_truth || frame.gt;
    else src = frame.predictions && frame.predictions[key];
    const fig = el("figure");
    if (src) fig.appendChild(el("img", { src: assetUrl(src), alt: caption, loading: "lazy" }));
    fig.appendChild(el("figcaption", { text: caption }));
    return fig;
  }

  function renderGallery() {
    const root = $("gallery-grid");
    root.replaceChildren();
    const items = state.scenes.filter((s) => s.gallery === "win" || s.gallery === "failure");
    const shown = items.filter((s) => state.galleryFilter === "all" || s.gallery === state.galleryFilter);
    if (!items.length) {
      root.appendChild(
        el("div", { class: "gallery-empty" }, [
          el("strong", { text: "Gallery samples not rendered yet." }),
          el("p", {
            text: "Once viewer/assets/samples/manifest.json lists scenes tagged \"win\" or \"failure\", BDD100K low-light wins and WeatherSeg-B0 failure cases appear here with their notes.",
          }),
        ])
      );
      return;
    }
    if (!shown.length) {
      root.appendChild(el("div", { class: "gallery-empty", text: "No scenes match this filter." }));
      return;
    }
    shown.forEach((s) => {
      const frame = s.frames.clean || Object.values(s.frames)[0];
      const card = el("article", { class: "gallery-card", tabindex: "0", role: "button" }, [
        el("div", { class: "gallery-images" }, [
          frameThumb(frame, "image", "Input"),
          frameThumb(frame, "A1", "A1"),
          frameThumb(frame, "A4", "WeatherSeg-B0"),
        ]),
        el("div", { class: "gallery-body" }, [
          el("span", { class: "badge " + s.gallery, text: s.gallery === "win" ? "Low-light win" : "Failure case" }),
          el("h3", { text: s.title }),
          el("p", { text: s.note || "" }),
        ]),
      ]);
      const open = () => {
        $("scene-dataset").value = "all";
        state.sceneIndex = state.scenes.indexOf(s);
        populateSceneSelect();
        $("scene-select").value = String(state.sceneIndex);
        renderCompare();
        $("compare").scrollIntoView({ behavior: "smooth" });
      };
      card.addEventListener("click", open);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      });
      root.appendChild(card);
    });
  }

  function bindGalleryControls() {
    $("gallery-filter").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        state.galleryFilter = b.dataset.filter;
        $("gallery-filter").querySelectorAll("button").forEach((o) => o.classList.toggle("active", o === b));
        renderGallery();
      });
    });
  }

  // ---------------------------------------------------------------- gates

  function renderGates() {
    const summary = $("gate-summary");
    const table = $("gates-table");
    summary.replaceChildren();
    table.replaceChildren();
    if (!state.bundle) return;
    const counts = {};
    state.bundle.gates.forEach((g) => {
      counts[g.status] = (counts[g.status] || 0) + 1;
    });
    ["pass", "fail", "pending", "manual"].forEach((s) => {
      if (!counts[s]) return;
      summary.appendChild(el("span", { class: "status " + s, text: counts[s] + " " + s }));
    });
    const thead = el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "Gate" }),
        el("th", { text: "Criterion" }),
        el("th", { text: "Status" }),
        el("th", { text: "Measured" }),
      ]),
    ]);
    thead.querySelectorAll("th").forEach((th) => {
      th.style.cursor = "default";
    });
    table.appendChild(thead);
    const tbody = el("tbody");
    state.bundle.gates.forEach((g) => {
      const checks = el("ul", { class: "check-list" });
      (g.checks || []).forEach((c) => {
        const mark = c.passed === true ? "pass" : c.passed === false ? "fail" : "pending";
        const val = c.value === null || c.value === undefined ? "pending" : String(c.value);
        checks.appendChild(
          el("li", { class: mark, text: displayText(c.name) + ": " + val + " (requires " + c.op + " " + c.threshold + (c.unit ? " " + c.unit : "") + ")" })
        );
      });
      tbody.appendChild(
        el("tr", {}, [
          el("td", { class: "gate-id", text: g.id }),
          el("td", { text: displayText(g.title) }),
          el("td", {}, [el("span", { class: "status " + g.status, text: g.status })]),
          el("td", {}, [displayText(g.detail), (g.checks || []).length ? checks : null]),
        ])
      );
    });
    table.appendChild(tbody);
  }

  function renderCharts() {
    const root = $("charts");
    root.replaceChildren();
    [
      ["pareto_bdd100k", "Parameter count vs zero-shot BDD100K accuracy"],
      ["ablation_progression", "Ablation progression A1 to WeatherSeg-B0"],
      ["weather_severity_curves", "Synthetic weather severity curves"],
      ["latency_tradeoff", "Latency and FPS: PyTorch vs ONNX Runtime"],
    ].forEach(([name, caption]) => {
      const img = el("img", { src: "assets/charts/" + name + ".png", alt: caption, loading: "lazy" });
      const fig = el("figure", {}, [img, el("figcaption", { text: caption })]);
      img.addEventListener("error", () => {
        fig.replaceChildren(el("div", { class: "placeholder", text: caption + ": figure not generated yet." }));
      });
      root.appendChild(fig);
    });
  }

  function renderLatency() {
    const table = $("latency-table");
    table.replaceChildren();
    const eff = (state.bundle && state.bundle.efficiency) || {};
    const lat = eff.latency || {};
    const thead = el("thead", {}, [
      el("tr", {}, ["Runtime", "Device", "p50 (ms)", "p95 (ms)", "FPS", "Size (MB)", "Hardware"].map((h) => el("th", { text: h }))),
    ]);
    thead.querySelectorAll("th").forEach((th) => {
      th.style.cursor = "default";
    });
    table.appendChild(thead);
    const tbody = el("tbody");
    [
      ["pytorch_gpu_fp32", "PyTorch FP32", "GPU"],
      ["onnx_gpu_fp16", "ONNX Runtime FP16", "GPU"],
      ["pytorch_cpu_fp32", "PyTorch FP32", "CPU"],
      ["onnx_cpu_int8", "ONNX Runtime INT8", "CPU"],
    ].forEach(([key, name, dev]) => {
      const e = lat[key];
      const tr = el("tr", {}, [el("td", { text: name }), el("td", { text: dev })]);
      [["p50_ms", 2], ["p95_ms", 2], ["fps", 1], ["model_size_mb", 2]].forEach(([k, d]) => {
        const td = el("td");
        if (e && e[k] !== null && e[k] !== undefined) td.textContent = fmt(e[k], d);
        else if (k === "model_size_mb" && e) td.textContent = "\u2013";
        else td.appendChild(pendingCell());
        tr.appendChild(td);
      });
      const hw = el("td");
      if (e && e.device) hw.textContent = e.device + (e.num_threads ? " (" + e.num_threads + " threads)" : "");
      else hw.appendChild(pendingCell());
      tr.appendChild(hw);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
  }

  // ---------------------------------------------------------------- init

  async function init() {
    const [bundle, manifest] = await Promise.all([
      fetchJson("data/results.json"),
      fetchJson("assets/samples/manifest.json"),
    ]);
    state.bundle = bundle;
    state.manifest = manifest;
    state.scenes = normalizeManifest(manifest);

    renderLegend();
    populateModelSelects();
    renderConditionPicker();
    populateSceneSelect();
    bindCompareControls();
    bindTableControls();
    bindGalleryControls();
    renderSummary();
    renderCompare();
    renderTable();
    renderGallery();
    renderGates();
    renderCharts();
    renderLatency();

    const meta = [];
    if (bundle && bundle.generated_at) meta.push("Results bundle generated " + bundle.generated_at + ".");
    if (bundle && bundle.pending && bundle.pending.length) meta.push("Pending inputs: " + bundle.pending.join(", ") + ".");
    if (!bundle) meta.push("viewer/data/results.json is missing; run scripts/build_results_bundle.py.");
    $("footer-meta").textContent = meta.join(" ");
    document.body.setAttribute("data-viewer-ready", "true");
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
