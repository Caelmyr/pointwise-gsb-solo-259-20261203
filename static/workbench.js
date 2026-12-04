"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  catalog: [], examples: [], originals: [], cache: new Map(), mode: "absolute",
  primary: null, result: null, image: null, busy: false, lastNotice: null,
  hallPackages: [], hallSha: null, hallSignedUse: "lab_transfer",
};
const symbol = {originals:"▤", transfer:"↔", "hall-handover":"📋", reciprocity:"↺", chamber:"◉", contact:"⊙", reach:"◎",
  differential:"±", absolute:"▦", spectral:"≋", return:"⇄", scope:"∿", markers:"◇",
  "repeat-audit":"⋯", "source-rank":"⊞", noise:"≀", timing:"◴", "terminal-operator":"⊞", "contact-impact":"▽", "source-check":"⊡", "prior-check":"≈", "reference-coupon":"⧉"};
const images = {
  voltage_adc:["Voltage acquisition","Native voltage ADC · source × electrode","change"],
  current_adc:["Current acquisition","Native current ADC · source × electrode","change"],
  conductance_s:["Sheet conductance","S per square · physical survey","sigma"],
  susceptance_s:["Sheet susceptance","S per square at the selected frequency","beta"],
  susceptance_at_1khz_s:["Susceptance at 1 kHz","S per square · fitted dispersive component","beta"],
  source_reach_relative:["Electrical source reach","Relative whitened sensitivity","sigma"],
  actual_reach_relative:["Matched source reach","Relative paired electrical sensitivity","sigma"],
  conductance_change_s:["Conductance change","S per square relative to the independent reference","change"],
  susceptance_change_s:["Susceptance change","S per square relative to the independent reference","change"],
  real_change_s:["Return conductance difference","S per square · return minus first visit","change"],
  primary_s:["First visit","S per square · common electrical support","sigma"],
  return_s:["Independent return","S per square · common electrical support","sigma"],
  imaginary_change_s:["Return susceptance difference","S per square · return minus first visit","change"],
  potential_image:["Sheet electric potential","Volts for 1 A of actual normalized excitation","change"],
  density_image:["Sheet current density","A/mm for 1 A of actual normalized excitation","sigma"],
  available_source_reach:["Observed spatial source reach","Relative sensitivity from actual recorded drives","sigma"],
  linear_resolution_kernel:["Local resolution kernel","Response to a unit contrast at the selected site","change"],
  image_uncertainty:["Contact-driven conductance uncertainty","1σ in S per square · measured contact standard errors","sigma"],
  reactive_uncertainty:["Contact-driven susceptance uncertainty","1σ in S per square · measured contact standard errors","beta"],
  terminal_response_raster:["Observed terminal response","In-phase ohms · only supported boundary operator entries","change"],
  raw_pixels:["Independent survey camera","Native camera ADC · calibrated survey datum","raw"],
};
const palettes = {
  sigma:[[17,47,58],[31,83,88],[53,129,108],[115,179,126],[196,219,144],[247,230,157]],
  beta:[[32,37,70],[58,57,110],[84,83,147],[142,116,178],[218,188,203],[249,229,195]],
  change:[[47,72,139],[86,128,170],[170,204,215],[239,242,231],[244,183,118],[209,105,55],[148,46,54]],
  raw:[[20,41,48],[59,84,102],[94,126,143],[171,190,193],[241,242,220]]
};

function node(tag, content, klass) {
  const el = document.createElement(tag);
  if (content !== undefined && content !== null) el.textContent = content;
  if (klass) el.className = klass;
  return el;
}
function button(label, action, klass = "flat") {
  const el = node("button",label,klass);
  el.type = "button";
  el.addEventListener("click",action);
  return el;
}
function notify(value) {
  $("notice").textContent = value;
  clearTimeout(state.lastNotice);
  if (value) state.lastNotice = setTimeout(() => {$("notice").textContent = "";},6200);
}
function empty(el, children = []) { el.replaceChildren(...children); }
function pretty(value, places = 3) {
  if (value === null || value === undefined) return "Unavailable";
  if (Array.isArray(value)) return value.map(v => pretty(v,places)).join(" / ");
  if (typeof value !== "number") return String(value);
  if (value === 0) return "0";
  if (Math.abs(value) < 0.001 || Math.abs(value) > 99999) return value.toExponential(3);
  return Intl.NumberFormat("en",{maximumFractionDigits:places}).format(value);
}
function currentTool() { return state.catalog.find(mode => mode.id === state.mode); }
async function api(path, init = {}) {
  const reply = await fetch(path,init);
  if (!reply.ok) {
    const failure = await reply.json().catch(() => ({}));
    throw new Error(failure.error || `The instrument request returned HTTP ${reply.status}.`);
  }
  return reply.json();
}
function send(path, body) {
  return api(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
}
async function knownOriginal(id) {
  if (!state.cache.has(id)) state.cache.set(id,await api("/api/originals/"+id));
  return state.cache.get(id);
}
async function refreshOriginals() { state.originals = (await api("/api/originals")).originals; }
async function sample(name) {
  const loaded = await send("/api/examples/"+name,{});
  const data = loaded.original;
  state.cache.set(data.id,data);
  await refreshOriginals();
  return data;
}
function drawNav() {
  for (const [id,list] of [["mode-nav",state.catalog.filter(mode => !mode.extra)],["extra-nav",state.catalog.filter(mode => mode.extra)]]) {
    const controls = list.map(mode => {
      const control = button("",() => chooseMode(mode.id),"nav-button");
      control.append(node("span",symbol[mode.id] || "·"),node("strong",mode.label));
      if (state.mode === mode.id) control.setAttribute("aria-current","true");
      return control;
    });
    empty($(id),controls);
  }
}
function sourceInfo() {
  const here = state.primary;
  $("source-title").textContent = here?.title || "Choose original data";
  $("source-detail").textContent = here ? `${here.electrodes.length} electrodes · ${here.sources.length} actual drives · ${here.frequencies.length} frequencies` : "";
  $("origin").textContent = here?.kind === "Synthetic inert electrical sheet" ? "Synthetic teaching acquisition" : here?.kind || "No original open";
}
function selectBox(label,id,choices,value) {
  const wrap = node("label",label);
  const control = node("select");
  control.id = id;
  for (const [key,text] of choices) {
    const option = node("option",text);
    option.value = key;
    control.append(option);
  }
  if (value !== undefined && value !== null) control.value = value;
  if (control.selectedIndex < 0) control.selectedIndex = 0;
  wrap.append(control);
  return wrap;
}
function inputBox(label,id,type,value,attr = {}) {
  const wrap = node("label",label);
  const control = node("input");
  control.id = id;
  control.type = type;
  if (value !== undefined && value !== null) control.value = value;
  Object.entries(attr).forEach(([key,val]) => control.setAttribute(key,val));
  wrap.append(control);
  return wrap;
}
function two(...items) {
  const wrap = node("div",null,"paired");
  wrap.append(...items);
  return wrap;
}
function extras(title, actions) {
  const details = node("details",null,"options-more");
  const body = node("div",null,"expanded-fields");
  body.append(...actions);
  details.append(node("summary",title),body);
  return details;
}
function sourceOptions(reference) {
  const candidates = state.originals.filter(row => row.id !== state.primary?.id).map(row => [row.id,row.title]);
  const emptyText = reference.includes("(optional)") ? "Use this visit's contacts" : "Choose independent original";
  return [["",emptyText],...candidates];
}
function formSettings(values = {}, secondary = null) {
  const mode = currentTool();
  if (!mode) return;
  const here = state.primary;
  $("page-title").textContent = mode.label;
  $("operation-description").textContent = mode.instruction;
  $("option-summary").textContent = mode.secondary_source_role ?
    `Use the source at left and its ${mode.secondary_source_role}.` : "Use the retained physical observations.";
  if (mode.id === "hall-handover") {
    renderHallForm(values);
    $("calculate").textContent = "Read handover sheet";
    return;
  }
  const form = [];
  if (mode.secondary_source_role) {
    const ref = mode.secondary_source_role;
    form.push(selectBox(ref.charAt(0).toUpperCase()+ref.slice(1),"setting-secondary",sourceOptions(ref),secondary));
    const name = ["contact","chamber","absolute","differential"].includes(mode.id) ? "blank-reference" : "independent-return";
    const suggestion = name === "blank-reference" ? "Load independent blank" : "Load teaching return";
    form.push(button(suggestion,async () => {
      try {
        const now = readSettings(false);
        const loaded = await sample(name);
        formSettings(now,loaded.id);
        notify("Independent teaching original opened as the comparison source.");
      } catch (error) { notify(error.message); }
    }));
  }
  if (mode.settings.includes("band"))
    form.push(selectBox("Measured frequency","setting-band",(here?.frequencies || []).map(row => [row.id,`${pretty(row.actual_hz)} Hz${row.held ? " · spectral holdout" : ""}`]),values.band));
  if (mode.settings.includes("shot"))
    form.push(selectBox("Recorded source","setting-shot",(here?.sources || []).map(row => [row.id,`${row.id} · ${row.drive_contacts.map(i => here.electrodes[i]).join(" → ")}`]),values.shot));
  if (mode.settings.includes("repeat"))
    form.push(two(
      inputBox("Repeat index","setting-repeat","number",values.repeat ?? 0,{min:0,max:Math.max(0,(here?.shape[2] || 1)-1),step:1}),
      selectBox("Native component","setting-component",[["I","I · in-phase"],["Q","Q · quadrature"]],values.component)
    ));
  if (mode.settings.includes("field_component"))
    form.push(selectBox("Potential component","setting-field_component",[["amplitude","Magnitude"],["in-phase","In phase"],["quadrature","Quadrature"]],values.field_component));
  if (mode.settings.includes("solve")) {
    const prior = values.solve || {};
    form.push(two(inputBox("Smoothing","setting-smoothing","number",prior.prior_strength ?? .22,{min:.002,max:12,step:.001}),
                 inputBox("Updates","setting-iterations","number",prior.iterations ?? 4,{min:1,max:12,step:1})));
    const bounds = [
      selectBox("Electrical model","setting-solve-component",[["complex","Conductance + susceptance"],["conductive-only","Conductance only"]],prior.component),
      two(inputBox("Image width (px)","setting-raster-width","number",prior.raster_width ?? 84,{min:30,max:220,step:1}),
        inputBox("Minimum repeats","setting-minimum","number",prior.minimum_repeats ?? 2,{min:1,max:40,step:1})),
      inputBox("Region xmin, ymin, xmax, ymax (mm)","setting-region","text",prior.region ? [prior.region.x_min_mm,prior.region.y_min_mm,prior.region.x_max_mm,prior.region.y_max_mm].join(",") : ""),
      inputBox("Training source IDs (comma separated)","setting-source-ids","text",prior.training_sources?.join(",") || ""),
    ];
    if (mode.id === "differential") bounds.pop();
    else bounds.push(selectBox("Pickup uncertainty","setting-noise",[["pair-covariance","Individual I/Q covariance"],["recorded-correlated","Shared pickup correlation"]],prior.noise_model));
    if (mode.id === "spectral") bounds.shift();
    if (mode.id === "absolute") {
      bounds.push(inputBox("Area polygon (x,y; x,y; …)","setting-area","text",values.metrology?.region_polygon_mm?.map(pair => pair.join(",")).join("; ") || ""));
      bounds.push(inputBox("Connected conductance threshold (S per square)","setting-threshold","number",values.metrology?.threshold?.threshold_s ?? "",{step:"any"}));
      bounds.push(inputBox("Section endpoints (x,y; x,y)","setting-transect","text",values.metrology?.line_mm?.map(pair => pair.join(",")).join("; ") || ""));
    }
    form.push(extras("Physical scope and image settings",bounds));
  }
  if (mode.settings.includes("position")) {
    const point = values.position || [0,0];
    form.push(two(inputBox("Target x (mm)","setting-x","number",point[0],{step:"any"}),inputBox("Target y (mm)","setting-y","number",point[1],{step:"any"})));
    form.push(selectBox("Contrast","setting-contrast",[["conductance","Conductance"],["susceptance","Susceptance"]],values.contrast));
  }
  const simple = [
    ["contact_prior","Contact measurement weight",1,.2,10,.05],["width","Image width (px)",84,30,220,1],
    ["harmonics","Waveform harmonics",3,1,8,1],["phase_bound","Phase tolerance (°)",2.5,.01,120,.01],
    ["support_cutoff","Required supported energy",.985,.7,1,.001],["terminal","Electrode index",0,0,Math.max(0,(here?.electrodes?.length || 1)-1),1],
    ["confidence","Confidence probability",.95,.3,.999,.001],["tolerance_s","Image comparison tolerance (S/sq)",.16,.001,10,.001],
    ["coupon_tolerance","Coupon tolerance (S/sq)",.018,.000001,1000,.001],["marker_radius","Marker aperture (mm)",3.9,.15,25,.05],
    ["marker_snr","Minimum marker SNR",4.5,2,30,.1],["repeat_threshold","False discovery rate",.05,.001,.25,.001],
  ];
  for (const [key,title,initial,min,max,step] of simple) {
    if (mode.settings.includes(key)) form.push(inputBox(title,"setting-"+key,"number",values[key] ?? initial,{min,max,step}));
  }
  if (mode.settings.includes("operator_kind"))
    form.push(selectBox("Boundary response model","setting-operator_kind",[["reciprocal","Reciprocal"],["independent-complex","Independent complex"]],values.operator_kind));
  if (mode.settings.includes("excluded_sources"))
    form.push(inputBox("Withheld source IDs (comma-separated)","setting-excluded_sources","text",(values.excluded_sources || [here?.sources.find(s => s.role === "training")?.id || ""]).join(",")));
  if (mode.settings.includes("smoothing_scales"))
    form.push(inputBox("Compared smoothing (comma-separated)","setting-smoothing_scales","text",(values.smoothing_scales || [.11,.22,.51]).join(",")));
  if (mode.settings.includes("source_role"))
    form.push(selectBox("Source role","setting-source_role",[["training","Training"],["held","Held"],["audit","Audit"]],values.source_role));
  if (mode.settings.includes("return_scope")) {
    const scope = values.return_scope || {};
    form.push(extras("Independent comparison limits",[
      inputBox("Local difference (S per square)","setting-local","number",scope.local_difference_s ?? .16,{min:.001,max:50,step:.001}),
      inputBox("Minimum common source reach","setting-reach","number",scope.min_relative_reach ?? .13,{min:0,max:.95,step:.001}),
      inputBox("Maximum cross-visit standard errors","setting-cross","number",scope.cross_standard_error ?? 4.5,{min:1,max:12,step:.1}),
    ]));
  }
  if (mode.id === "transfer") {
    form.push(node("p","Thermoelectric EMF must be removed before reading the Hall response. Open the 检具交接单 to combine the ±field native ports, same-pickup thermal reading, bridge calibration, lock angle and reception edges.","hall-hint"));
    form.push(button("Add 检具交接单 · Fixture handover sheet", () => chooseMode("hall-handover"), "flat hall-jump"));
  }
  empty($("physical-settings"),form);
  $("calculate").textContent = mode.available_images.length ? "Calculate image" : "Read measurement";
}
function value(id) { return $("setting-"+id)?.value; }
function positions(el) {
  if (!el || !el.trim()) return null;
  const parsed = el.split(";").map(pair => pair.split(",").map(v => Number(v.trim())));
  if (parsed.some(pair => pair.length !== 2 || pair.some(v => !Number.isFinite(v)))) throw Error("Enter physical x,y pairs separated by semicolons.");
  return parsed;
}
function readSettings(validate = true) {
  const mode = currentTool();
  const rows = {};
  for (const key of ["band","shot","component","field_component","contrast","source_role","operator_kind"])
    if (mode.settings.includes(key) && value(key)) rows[key] = value(key);
  for (const key of ["repeat","width","contact_prior","harmonics","marker_radius","marker_snr","repeat_threshold","phase_bound","support_cutoff","terminal","confidence","tolerance_s","coupon_tolerance"])
    if (mode.settings.includes(key) && value(key) !== undefined) rows[key] = Number(value(key));
  if (mode.settings.includes("position")) rows.position = [Number(value("x")),Number(value("y"))];
  if (mode.settings.includes("solve")) {
    rows.solve = {prior_strength:Number(value("smoothing")),iterations:Number(value("iterations")),
      raster_width:Number(value("raster-width")),minimum_repeats:Number(value("minimum")),
      component:value("solve-component") || "complex",noise_model:value("noise") || "pair-covariance"};
    if (value("region")?.trim()) {
      const [xmin,ymin,xmax,ymax,...other] = value("region").split(",").map(i => Number(i.trim()));
      if (other.length || ![xmin,ymin,xmax,ymax].every(Number.isFinite)) throw Error("Enter four finite coordinates for the reconstruction region.");
      rows.solve.region = {x_min_mm:xmin,y_min_mm:ymin,x_max_mm:xmax,y_max_mm:ymax};
    }
    if (value("source-ids")?.trim()) rows.solve.training_sources = value("source-ids").split(",").map(id => id.trim()).filter(Boolean);
  }
  if (mode.settings.includes("metrology")) {
    const area = positions(value("area")), section = positions(value("transect"));
    const threshold = value("threshold") === "" ? null : {threshold_s:Number(value("threshold"))};
    if (area || section || threshold) rows.metrology = {region_polygon_mm:area,line_mm:section,threshold};
  }
  if (mode.settings.includes("excluded_sources"))
    rows.excluded_sources = value("excluded_sources").split(",").map(item => item.trim()).filter(Boolean);
  if (mode.settings.includes("smoothing_scales"))
    rows.smoothing_scales = value("smoothing_scales").split(",").map(item => Number(item.trim()));
  if (mode.settings.includes("return_scope")) rows.return_scope = {
    local_difference_s:Number(value("local")),min_relative_reach:Number(value("reach")),cross_standard_error:Number(value("cross"))
  };
  return rows;
}
function waitMessage(text) {
  $("visual-title").textContent = currentTool()?.label || "Measurement";
  $("visual-unit").textContent = "Original electrical observations";
  empty($("switcher")); empty($("visual-stage"),[node("div",text,"empty")]);
  empty($("result-footer")); empty($("checks"),[node("p",text)]); empty($("result-detail"));
}
function chooseMode(id) {
  if (state.busy) return;
  state.mode = id; state.result = null; state.image = null;
  if (location.pathname.startsWith("/saved/")) history.replaceState(null,"","/");
  drawNav(); formSettings();
  waitMessage("Choose settings and run this measurement.");
}
async function setOriginal(original, runNow = false) {
  state.primary = original;
  $("source-dialog").close();
  sourceInfo();
  chooseMode("absolute");
  if (runNow) await calculate();
}
async function calculate(event) {
  event?.preventDefault();
  if (state.busy) return;
  if (state.mode === "hall-handover") return calculateHall();
  if (!state.primary) return;
  try {
    const tool = currentTool();
    const secondary = value("secondary") || null;
    if (tool.secondary_source_role && !tool.secondary_source_role.includes("(optional)") && !secondary)
      throw Error("Choose a separately retained comparison original.");
    const s = readSettings();
    state.busy = true; $("calculate").disabled = true;
    const result = await send("/api/calculate",{operation:state.mode,primary:state.primary.id,secondary,settings:s});
    showResult(result);
  } catch (error) {
    notify(error.message);
    if (!state.result) waitMessage(error.message);
  } finally {
    state.busy = false; $("calculate").disabled = false;
  }
}
function blend(amount,palette) {
  const lookup = palettes[palette];
  const r = Math.max(0,Math.min(1,amount))*(lookup.length-1);
  const left = Math.floor(r),right = Math.min(left+1,lookup.length-1);
  return lookup[left].map((one,i) => Math.round(one+(lookup[right][i]-one)*(r-left)));
}
function imageCanvas(data, selected, info) {
  const canvas = node("canvas"); canvas.width = 852; canvas.height = 610;
  canvas.setAttribute("role","img"); canvas.setAttribute("aria-label",info[0]+" with actual measurement support");
  const graphic = canvas.getContext("2d"), grid = data.image, mask = data.support;
  const extent = {x: data.x_mm, y:data.y_mm};
  const geospatial = Array.isArray(extent.x) && Array.isArray(extent.y);
  const height = grid.length, width = grid[0].length;
  const shade = [];
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (mask[y][x]) shade.push(grid[y][x]);
  const order = shade.sort((a,b) => a-b);
  let low = order[Math.floor(order.length*.01)] ?? 0;
  let high = order[Math.floor((order.length-1)*.99)] ?? 1;
  if (info[2] === "change") { const span = Math.max(Math.abs(low),Math.abs(high),1e-9); low = -span; high = span; }
  if (high <= low) { high = low+1; }
  const xMin = geospatial ? Math.min(...extent.x) : 0, xMax = geospatial ? Math.max(...extent.x) : width;
  const yMin = geospatial ? Math.min(...extent.y) : 0, yMax = geospatial ? Math.max(...extent.y) : height;
  const geomRatio = geospatial ? (xMax-xMin)/(yMax-yMin) : width/height;
  const w = Math.min(585,482*geomRatio),h = Math.min(482,w/geomRatio),left = 80+(585-w)/2,top = 35+(482-h)/2;
  graphic.fillStyle = "#eaf0e8";graphic.fillRect(0,0,852,610);
  graphic.fillStyle = "#dbe5dd";graphic.fillRect(left,top,w,h);
  const raw = node("canvas"); raw.width = width; raw.height = height;
  const secondary = raw.getContext("2d"), px = secondary.createImageData(width,height);
  const reverseY = geospatial && extent.y[0] < extent.y.at(-1);
  const reverseX = geospatial && extent.x[0] > extent.x.at(-1);
  const dx = geospatial ? (xMax-xMin)/(width-1) : 0;
  const dy = geospatial ? (yMax-yMin)/(height-1) : 0;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    if (!mask[y][x]) continue;
    const target = ((reverseY ? height-1-y : y)*width+(reverseX ? width-1-x : x))*4;
    const color = blend((grid[y][x]-low)/(high-low),info[2]);
    px.data[target] = color[0];px.data[target+1] = color[1];px.data[target+2] = color[2];px.data[target+3] = 255;
  }
  secondary.putImageData(px,0,0);
  graphic.imageSmoothingEnabled = false; graphic.drawImage(raw,left,top,w,h);
  graphic.strokeStyle = "#a2b5a8"; graphic.lineWidth = 1; graphic.strokeRect(left+.5,top+.5,w,h);
  graphic.font = "13px ui-monospace, monospace";graphic.fillStyle = "#38524a";graphic.textAlign = "center";
  for (let i = 0;i <= 4;i++) {
    const at = i/4;
    const x = left+w*at;
    const y = top+h*(1-at);
    const xValue = geospatial ? pretty(xMin-dx/2+at*(xMax-xMin+dx),1) : (data.terminal_labels?.[Math.min(width-1,Math.floor(at*width))] || "");
    const yValue = geospatial ? pretty(yMin-dy/2+at*(yMax-yMin+dy),1) : (data.source_labels?.[Math.min(height-1,Math.floor((1-at)*height))] || "");
    graphic.fillText(xValue,x,top+h+20);
    graphic.textAlign = "right"; graphic.fillText(yValue,left-9,y+5);graphic.textAlign = "center";
    graphic.beginPath();graphic.moveTo(x,top+h);graphic.lineTo(x,top+h+6);graphic.moveTo(left-5,y);graphic.lineTo(left,y);graphic.stroke();
  }
  const xMap = x => left+w*(x-xMin+dx/2)/(xMax-xMin+dx);
  const yMap = y => top+h*(yMax+dy/2-y)/(yMax-yMin+dy);
  const scene = state.result.report.survey_overlay || state.primary?.survey_overlay;
  if (geospatial && scene && selected !== "raw_pixels") {
    graphic.strokeStyle = "#ddebd588";
    graphic.beginPath();
    for (const [a,b] of scene.boundary_segments_mm) {
      graphic.moveTo(xMap(a[0]),yMap(a[1]));graphic.lineTo(xMap(b[0]),yMap(b[1]));
    }
    graphic.stroke();
    const [centerX,centerY] = [(xMin+xMax)/2,(yMin+yMax)/2];
    for (const target of scene.terminal_marks) {
      const [x,y] = target.center_mm;
      const coord = [xMap(x),yMap(y)],padding = Math.hypot(x-centerX,y-centerY) || 1;
      graphic.fillStyle = "#edf4e3"; graphic.beginPath(); graphic.arc(coord[0],coord[1],3,0,2*Math.PI); graphic.fill();
      graphic.fillStyle = "#315a4d";graphic.font = "bold 11px ui-monospace,monospace";
      graphic.fillText(target.name,coord[0]+19*(x-centerX)/padding,coord[1]-13*(y-centerY)/padding+4);
    }
  }
  if (geospatial) {
    graphic.font = "bold 14px system-ui";graphic.fillStyle = "#38524a";
    graphic.fillText("x (mm)",left+w/2,top+h+48);
    graphic.save();graphic.translate(21,top+h/2);graphic.rotate(-Math.PI/2);graphic.fillText("y (mm)",0,0);graphic.restore();
  }
  for (let i = 0;i <= h;i++) {
    const color = blend(1-i/h,info[2]);graphic.fillStyle = `rgb(${color.join(",")})`;graphic.fillRect(712,top+i,17,2);
  }
  graphic.textAlign = "left";graphic.font = "13px ui-monospace,monospace";graphic.fillStyle = "#38524a";
  for (let i = 0;i <= 4;i++) graphic.fillText(pretty(high-i*(high-low)/4),741,top+i*h/4+4);
  const coord = node("p","Move over the map to read a physical pixel.","kbd-coord");
  canvas.addEventListener("pointermove",evt => {
    const region = canvas.getBoundingClientRect(), px = (evt.clientX-region.left)*canvas.width/region.width, py = (evt.clientY-region.top)*canvas.height/region.height;
    if (px < left || px >= left+w || py < top || py >= top+h) return;
    const col = Math.floor((px-left)/w*width),line = Math.floor((py-top)/h*height);
    const x = reverseX ? width-1-col : col,y = reverseY ? height-1-line : line;
    const at = geospatial ? `${pretty(extent.x[x],2)} mm, ${pretty(extent.y[y],2)} mm` : `${data.source_labels[y]}, ${data.terminal_labels[x]}`;
    coord.textContent = `${at} · ${mask[y][x] ? pretty(grid[y][x],5) : "unsupported observation"}`;
  });
  return [canvas,coord];
}
function dataTable(title,headers,rows) {
  const wrap = node("div",null,"data-card"), table = node("table"), thead = node("thead"), body = node("tbody");
  const header = node("tr"); headers.forEach(value => header.append(node("th",value)));thead.append(header);
  for (const columns of rows) {
    const line = node("tr");columns.forEach(value => line.append(node("td",pretty(value,5))));
    body.append(line);
  }
  table.append(thead,body);
  wrap.append(node("h3",title),table);
  return wrap;
}
function rowsForReport(r) {
  const detail = [];
  if (r.physical_transfer_pairs)
    detail.push(dataTable("Observed complex transfers",["Pickup","I / Q (Ω)","Standard error (Ω)","Phase (°)","Repeats"],r.physical_transfer_pairs.map(row => [row.pickup.join(" → "),row.transfer_ohms,row.standard_error_ohms,row.phase_degrees,row.support_repeats])));
  if (r.jointly_supported_count !== undefined)
    detail.push(dataTable("Independent reciprocal measurements",["Forward","Reverse","Residual (Ω)","Std. error units","Status"],r.rows.slice(0,28).map(row => [row.from_source,row.reverse_source,row.signed_difference_ohms,row.joint_standardized_difference,row.status])));
  if (r.finite_boundary_flux)
    detail.push(dataTable("Electrical current across the finite contacts",["Electrode","Measured I / Q (A/A)","Modeled I / Q (A/A)","Edge exchange (A/A)"],r.finite_boundary_flux.terminal_profiles.map(row => [row.terminal,row.actual_source_IQ_a_per_normalized_a,row.finite_model_return_IQ_a_per_normalized_a,row.both_direction_in_phase_exchange_a_per_normalized_a])));
  if (r.contact_result)
    detail.push(dataTable("Finite contact impedance",["Terminal","I / Q (Ω·mm)","Standard error","Supported"],r.contact_result.physical_terminal_contacts.map(row => [row.electrode,row.actual_ohm_mm,row.standard_ohm_mm,row.source_supported])));
  if (r.log)
    detail.push(dataTable("Physical nonlinear updates",["Update","Previous RMS (Ω)","Accepted step","Objective after"],r.log.map(row => [row.iteration,row.physical_training_RMS_ohms,row.accepted_step_scale,row.objective_after])));
  if (r.frequencies_used)
    detail.push(dataTable("Observed frequency bands",["Frequency (Hz)","Physical role","RMS (Ω)","Qualification"],[...r.frequencies_used,...r.independent_frequencies].map(row => [row.frequency.actual_hz,row.role,row.residuals.complex_RMS_ohms,row.qualification])));
  if (r.sample)
    detail.push(dataTable("Selected native ADC repeat",["Electrode","Voltage ADC I / Q","Current ADC I / Q","Voltage supported","Current supported"],r.sample.electrodes.map((name,i) => [name,r.sample.voltages_adc[i],r.sample.currents_adc[i],r.sample.voltage_support[i],r.sample.current_support[i]])));
  if (r.markers)
    detail.push(dataTable("Independent marker centers",["Terminal","Native survey (mm)","Camera (mm)","Mesh offset (mm)"],r.markers.map(row => [row.electrode,row.native_survey_mm,row.camera_xy_mm,row.camera_to_mesh_distance_mm])));
  if (r.actual_supported_rank !== undefined)
    detail.push(dataTable("Current source support",["Rank","Excitations"],[[r.actual_supported_rank,r.active_source_count]]));
  if (r.physical_area_calculation)
    detail.push(dataTable("Measured physical area",["Survey supported (mm²)","Mean conductance (S/sq)","Cell count"],[[r.physical_area_calculation.actual_supported_area_mm2,r.physical_area_calculation.conductance?.weighted_average_s,r.physical_area_calculation.supported_mesh_cells]]));
  if (r.connected_conductive_regions?.regions.length)
    detail.push(dataTable("Connected regions above threshold",["Region","Area (mm²)","Center (mm)","Mean (S/sq)"],r.connected_conductive_regions.regions.map(row => [row.region_index,row.region_area_mm2,row.centroid_mm,row.mean_value_s])));
  if (r.physical_transect)
    detail.push(dataTable("Supported physical section",["Start (mm)","End (mm)","Conductance and susceptance (S/sq)","Status"],r.physical_transect.segments.slice(0,35).map(row => [row.from_mm,row.through_mm,row.admittance_s,row.status])));
  return detail;
}
function keyChecks(r) {
  const common = [];
  const push = (title,value) => { if (value !== undefined && value !== null) common.push([title,value]); };
  push("Actual band",r.frequency?.actual_hz ? `${pretty(r.frequency.actual_hz)} Hz` : r.actual_frequency_hz ? `${pretty(r.actual_frequency_hz)} Hz` : undefined);
  push("Conductance range (S/sq)",r.basis_summary?.conductivity_range_s_per_square);
  push("Training RMS (Ω)",r.training?.complex_RMS_ohms);
  push("Independent drive RMS (Ω)",r.held?.complex_RMS_ohms);
  push("Held drive check",r.held?.status);
  push("Supported area (mm²)",r.basis_summary?.supported_area_mm2);
  push("True supported pickups",r.supported_pair_count);
  push("Reciprocal pairs",r.jointly_supported_count);
  push("Consistent pairs",r.consistent_count);
  push("Circuit closure (A)",r.maximum_current_closure_a);
  push("Power closure",r.complex_power?.relative_power_closure);
  push("Contact calibration RMS (Ω)",r.calibrated_held_error?.complex_RMS_ohms);
  push("Reference accepted",r.adopted);
  push("Local resolution diameter (mm)",r.spatial_result?.area_equivalent_half_peak_diameter_mm);
  push("Adjoint check",r.independent_numerical_adjoint_check?.relative_adjoint_error);
  push("Matched physical pairs",r.training_matches?.common_pair_count);
  push("Paired holdout",r.independent_held?.status);
  push("Frequency holdout",r.qualification);
  push("Cross-visit decision",r.status);
  push("Common image scope (mm²)",r.summary?.common_image_mm2);
  push("Cross-visit standard errors",r.final_cross_electrical_status?.largest_cross_whitened_error);
  push("Acquisition repeat supported",r.sample?.accepted);
  push("Voltage clock (s)",r.sample?.voltage_clock_s);
  push("Current clock (s)",r.sample?.current_clock_s);
  push("Camera markers",r.estimated_camera_marker_count);
  push("Actual source rank",r.actual_supported_rank);
  push("Drift observations",r.picked_up_drift_count);
  push("Scope I/Q transfer (Ω)",r.actual_scope_transfer_ohms);
  push("Contact uncertainty (S/sq)",r.contact_only_area_weighted_one_sigma_s);
  push("Geometric operator rank",r.physical_whitened_rank);
  push("Actual source pairs",r.matched_phase_pickup_count);
  push("Clock phase standard error (°)",r.std_phase_due_to_clock_uncertainty_deg);
  push("Shared pickup blocks",r.same_acquisition_covariance_block_count);
  push("Withheld source observations",r.source_selection?.measured_unseen_pickup_count);
  push("Smallest measured held residual at smoothing",r.lowest_held_residual_prior);
  push("Coupon reading (S/sq)",r.measured_real_imag_s_per_square);
  return common.map(([label,result]) => {
    const line = node("div",null,"check-row");line.append(node("span",label),node("b",pretty(result)));return line;
  });
}
function visualContent() {
  const data = state.result.report;
  const available = currentTool().available_images.filter(key => data[key]?.image || data.raster?.[key]);
  if (available.length) {
    if (!available.includes(state.image)) state.image = available[0];
    const config = images[state.image];
    $("visual-title").textContent = config[0];$("visual-unit").textContent = config[1];
    const raw = data[state.image] || {...data.raster,image:data.raster[state.image]};
    const pictures = imageCanvas(raw,state.image,config);
    empty($("visual-stage"),pictures);
    if (available.length > 1) {
      const switchImage = selectBox("","image-component",available.map(key => [key,images[key][0]]),state.image);
      switchImage.querySelector("select").setAttribute("aria-label","Displayed physical quantity");
      switchImage.querySelector("select").addEventListener("change",evt => {state.image=evt.target.value;visualContent();actionBar();});
      empty($("switcher"),[switchImage]);
    } else empty($("switcher"));
  } else {
    $("visual-title").textContent = data.method_label;$("visual-unit").textContent = "Independent recorded observations";
    const details = rowsForReport(data);
    empty($("visual-stage"),details.length ? [details[0]] : [node("div","The measurement receipt and observed checks are below.","empty")]);
    empty($("switcher"));
  }
}
function evidenceLink(label,path) {
  const link = node("a",label);link.href = path;link.download = "";return link;
}
function actionBar() {
  const record = state.result.record, path = "/api/results/"+record.id;
  const fragment = [];
  const imageOk = state.image && !["voltage_adc","current_adc","terminal_response_raster"].includes(state.image);
  if (imageOk) fragment.push(evidenceLink("Download map",path+"/map.png?image="+encodeURIComponent(state.image)));
  if (record.saved) {
    fragment.push(evidenceLink("Download evidence",path+"/evidence.zip"+(imageOk ? "?image="+encodeURIComponent(state.image) : "")));
    fragment.push(button("Recalculate",recalculate));
  }
  fragment.push(node("span",null,"spacer"));
  if (record.saved) fragment.push(node("span","Saved · "+record.report_sha256.slice(0,10),"kbd-coord"));
  else fragment.push(button("Save result",() => {
    $("result-name").value = currentTool().label+" · "+state.primary.visit;
    $("result-notes").value = "";$("label-dialog").showModal();$("result-name").select();
  }));
  empty($("result-footer"),fragment);
}
function showResult(outcome) {
  state.result = outcome;state.image = null;
  if (outcome.report.method_id === "hall-handover") { showHallResult(outcome); actionBar(); return; }
  visualContent();actionBar();
  empty($("checks"),keyChecks(outcome.report));
  const data = rowsForReport(outcome.report);
  if (!state.image && data.length) data.shift();
  const raw = node("details",null,"data-card");
  const exact = node("pre","Open for the calculation record and original identities.");
  raw.addEventListener("toggle",() => {
    if (raw.open) exact.textContent = JSON.stringify({calculation:outcome.record,source_evidence:outcome.report.original_evidence},null,2);
  });
  raw.append(node("summary","Originals and reproducibility"),exact);
  data.push(raw);
  empty($("result-detail"),data);
}
async function saveControl(event) {
  event.preventDefault();
  try {
    const id = state.result.record.id;
    const saved = await send(`/api/results/${id}/save`,{name:$("result-name").value,notes:$("result-notes").value});
    $("label-dialog").close();
    state.result = saved;actionBar();
    history.replaceState(null,"","/saved/"+id);notify("Measurement saved with its exact original sources.");
  } catch (error) { notify(error.message); }
}
async function recalculate() {
  if (state.busy) return;
  try {
    state.busy = true;
    const outcome = await send("/api/results/"+state.result.record.id+"/recalculate",{});
    showResult(outcome);
    const verification = outcome.recalculation;
    notify(verification.identical ? "Recalculated from retained originals · identical evidence digest." : "Recalculated result differs from the saved evidence digest.");
  } catch (error) { notify(error.message); }
  finally { state.busy = false; }
}
async function loadSaved(id) {
  const result = await api("/api/results/"+id);
  state.primary = await knownOriginal(result.record.source_ids[0]);
  sourceInfo();state.mode = result.record.mode;drawNav();
  formSettings(result.record.calculation.settings,result.record.calculation.secondary);
  showResult(result);
  history.replaceState(null,"","/saved/"+id);
}
async function savedLibrary() {
  try {
    const records = (await api("/api/results")).saved;
    const list = records.map(item => {
      const control = button(item.display_label,async () => {
        try { await loadSaved(item.id);$("saved-dialog").close(); }
        catch (error) { notify(error.message); }
      },"saved-item");
      control.append(node("small",item.saved_at+" · "+item.report_sha.slice(0,14)));
      return control;
    });
    empty($("saved-list"),list.length ? list : [node("p","No saved physical measurements.")]);
    $("saved-dialog").showModal();
  } catch (error) { notify(error.message); }
}
async function openSources() {
  try {
    await refreshOriginals();
    const samples = state.examples.map(item => button(item.label,async () => {
      try { await setOriginal(await sample(item.name),true); }
      catch (error) { notify(error.message); }
    },"sample-item"));
    const owner = state.originals.map(item => {
      const control = button(item.title,async () => {
        try { await setOriginal(await knownOriginal(item.id),true); }
        catch (error) { notify(error.message); }
      },"saved-item");
      control.append(node("small",item.visit+" · "+item.sha.slice(0,12)));
      return control;
    });
    empty($("sample-list"),samples);
    empty($("retained-list"),owner);
    $("source-dialog").showModal();
  } catch (error) { notify(error.message); }
}
async function uploadFile(event) {
  const input = event.target, file = input.files[0];
  if (!file) return;
  try {
    const form = new FormData();form.append("original",file);
    const response = await api("/api/originals",{method:"POST",body:form});
    state.cache.set(response.original.id,response.original);
    await refreshOriginals();await setOriginal(response.original,true);
  } catch (error) { notify(error.message); }
  finally { input.value = ""; }
}
async function verifyFile(event) {
  const input = event.target, file = input.files[0];
  if (!file) return;
  try {
    const form = new FormData();
    form.append("evidence",file);
    if ($("replay-evidence").checked) form.append("replay","true");
    $("evidence-verification").textContent = "Checking original hashes and physical support…";
    const inspected = await api("/api/evidence/verify",{method:"POST",body:form});
    $("evidence-verification").textContent = JSON.stringify({bundle:inspected.bundle_sha256,
      originals:inspected.independently_verified_originals, spatial:inspected.exact_spatial_export,
      recalculation:inspected.recalculation},null,2);
    await refreshOriginals();
  } catch (error) { $("evidence-verification").textContent = error.message; }
  finally { input.value = ""; }
}
// ---------------------------------------------------------------- Hall handover sheet
const HALL_GATE_LABELS = {
  locked_angles: "锁角全部闭合且角码有效",
  same_field_joint_check: "同场相对变化 ≤ 0.004，可联合约束",
  at_least_two_tilt_sessions_with_matched_codes: "≥2 个倾位有 ≥4 份匹配电码+热码",
  matched_electric_thermal_codes: "每个方向 ≥4 份匹配受支持电码与热码",
  timing_within_2ms: "资料与内层原包匹配时差 ≤ 2 ms",
  independent_thermal_reading: "同一拾取点独立温差可读",
  narrow_bound_lower_ge_0_31: "窄界下界 ≥ 0.31 Ω/T",
  narrow_bound_width_le_0_031: "窄界总宽 ≤ 0.031 Ω/T",
  two_field_polarities: "两个实际外场极性",
  four_groups_times_24_cycles: "四组实体接线 × 每组 24 周期齐全",
  all_receiver_edges_supported: "两极四组每次接收端边沿均受支持",
  no_supported_edge_below_adc_floor: "无“支持且 ADC<500”的未走到边沿",
  cadence_7_8_to_8_2_hz: "原沿节拍在 7.8–8.2 Hz",
  clamp_locked_above_500: "受证时段夹具闭合原码 > 500",
  intrinsic_coefficient_lower_ge_0_28: "实际本征系数保守下界 ≥ 0.28 Ω/T",
};
function hallVerdictClass(v) {
  return v === "accept" ? "hall-accept" : v === "reject" ? "hall-reject" : "hall-supplement";
}
function hallGateList(gates) {
  const wrap = node("div", null, "hall-gates");
  for (const [key, ok] of Object.entries(gates || {})) {
    const row = node("div", null, "hall-gate " + (ok ? "ok" : "bad"));
    row.append(node("span", null, ok ? "✓" : "✗"), node("span", HALL_GATE_LABELS[key] || key));
    wrap.append(row);
  }
  return wrap;
}
function renderHallForm(values = {}) {
  const wrap = node("div", null, "hall-form");
  wrap.append(node("p", "Upload the outer hall-transfer ZIP (pilot-fixture or receipts-C*.zip). Its inner native ±field packages are retained as ordinary OhmSection originals; the CSVs carry the independent thermal, bridge calibration, lock angle, same-field monitor and receiver-edge evidence.", "hall-intro"));
  const upload = node("label", "Import hall-transfer package");
  const file = node("input");
  file.type = "file"; file.accept = ".zip,application/zip";
  file.id = "hall-file";
  file.addEventListener("change", uploadHallFile);
  upload.append(file);
  const status = node("p", "", "hall-upload-status"); status.id = "hall-upload-status";
  wrap.append(upload, status);
  const choices = (state.hallPackages || []).map(hp => [hp.hall_sha256, `${hp.notice?.package || hp.filename} · ${hp.filename}`]);
  const pkgSelect = selectBox("Retained hall-transfer package", "hall-package-select",
    choices.length ? choices : [["", "Upload a hall ZIP first"]], values.hall_sha256 || state.hallSha || "");
  wrap.append(pkgSelect);
  const signed = values.signed_use || state.hallSignedUse || "lab_transfer";
  wrap.append(selectBox("Signed usage to re-judge against", "hall-signed-use", [
    ["auto", "Auto · engine selects the issuable sheet"],
    ["lab_transfer", "Lab · traceable narrow bound (≥0.31, width ≤0.031)"],
    ["mount_polarity", "Install · in-situ quick-swap polarity (≥0.28 + edges)"],
  ], signed));
  wrap.append(node("p", "The sheet subtracts this run's thermoelectric EMF with the open-circuit ruler, projects Bz·cosθ+Bx·sinθ with the lock angle and same-field check, and classifies each return as 当次可接 / 确实不符退回 / 原证不足待补.", "hall-intro"));
  empty($("physical-settings"), [wrap]);
  refreshHallPackages(values.hall_sha256 || state.hallSha);
}
async function refreshHallPackages(selectSha) {
  try {
    const data = await api("/api/hall/packages");
    state.hallPackages = data.hall_packages || [];
    const select = $("hall-package-select");
    if (!select) return;
    const previous = selectSha || state.hallSha || select.value;
    select.replaceChildren();
    if (!state.hallPackages.length) {
      select.append(node("option", "Upload a hall ZIP first"));
      select.value = "";
      state.hallSha = null;
      return;
    }
    for (const hp of state.hallPackages) {
      const option = node("option", `${hp.notice?.package || ""} · ${hp.filename}`);
      option.value = hp.hall_sha256;
      select.append(option);
    }
    select.value = state.hallPackages.some(h => h.hall_sha256 === previous) ? previous : state.hallPackages[0].hall_sha256;
    state.hallSha = select.value;
    select.addEventListener("change", () => { state.hallSha = select.value; syncHallAnchor(); });
    await syncHallAnchor();
  } catch (error) { notify(error.message); }
}
async function syncHallAnchor(anchorId) {
  const sha = state.hallSha;
  const hp = (state.hallPackages || []).find(h => h.hall_sha256 === sha);
  const id = anchorId || hp?.anchor_primary;
  if (!id) return;
  try { state.primary = await knownOriginal(id); sourceInfo(); } catch (error) { /* anchor optional until calculate */ }
}
async function uploadHallFile(event) {
  const input = event.target, file = input.files[0];
  if (!file) return;
  const status = $("hall-upload-status");
  if (status) status.textContent = "Retaining outer package and its inner native ZIPs…";
  try {
    const form = new FormData(); form.append("package", file);
    const loaded = await api("/api/hall/packages", { method: "POST", body: form });
    const hp = loaded.hall_package;
    state.hallPackages = (await api("/api/hall/packages")).hall_packages;
    await refreshHallPackages(hp.hall_sha256);
    state.hallSha = hp.hall_sha256;
    await syncHallAnchor(hp.anchor_primary);
    if (status) status.textContent = `Retained ${hp.filename} · ${Object.keys(hp.inner || {}).length} inner native packages · anchor ${hp.anchor_primary?.slice(0, 18)}…`;
    notify("Hall handover package retained with its exact originals.");
  } catch (error) {
    if (status) status.textContent = "";
    notify(error.message);
  } finally { input.value = ""; }
}
async function calculateHall() {
  const sha = $("hall-package-select")?.value || state.hallSha;
  if (!sha) { notify("Choose or upload a hall-transfer package first."); return; }
  const signed = $("hall-signed-use")?.value || "auto";
  state.hallSha = sha; state.hallSignedUse = signed;
  const hp = (state.hallPackages || []).find(h => h.hall_sha256 === sha);
  if (hp?.anchor_primary) { state.primary = await knownOriginal(hp.anchor_primary); sourceInfo(); }
  if (!state.primary) { notify("The retained package has no inner native anchor original."); return; }
  try {
    state.busy = true; $("calculate").disabled = true;
    const result = await send("/api/calculate", {
      operation: "hall-handover", primary: state.primary.id, secondary: null,
      settings: { hall_sha256: sha, signed_use: signed },
    });
    showResult(result);
  } catch (error) { notify(error.message); }
  finally { state.busy = false; $("calculate").disabled = false; }
}
function hallCheckRows(r) {
  const v = r.receipt_verdict, c = r.coefficient;
  const fit = c.lab_joint_fit || c.all_mounts_fit;
  const rows = [];
  const push = (label, value) => { if (value !== undefined && value !== null) rows.push([label, value]); };
  push("Selected issuance", r.selected_label || "No track passes");
  push("Receipt decision", `${v.verdict_label} (${v.verdict})`);
  if (fit) {
    push("Corrected transverse K", `${pretty(fit.K_omega_per_t, 4)} Ω/T`);
    push("Common Bx/Bz fit", pretty(fit.r_bx_over_bz, 3));
    push("Joint fit mounts", fit.mounts_used.join(", "));
  }
  if (c.lab_conservative) push("Lab conservative range", `${pretty(c.lab_conservative.k_low, 4)} – ${pretty(c.lab_conservative.k_high, 4)} Ω/T (width ${pretty(c.lab_conservative.width, 4)})`);
  if (c.mount_conservative) push("Mount worst-case range", `${pretty(c.mount_conservative.k_low, 4)} – ${pretty(c.mount_conservative.k_high, 4)} Ω/T over Bx/Bz ±0.30`);
  push("Same-field check", r.same_field.joint_constraint_allowed ? `pass · deviation ${r.same_field.max_code_deviation} codes` : `blocked · ${r.same_field.reason}`);
  push("Installed receiver edges", r.sessions.installed.edge_status);
  push("Max record match dt", `${pretty(Math.max(...Object.values(r.sessions).map(s => s.timing_max_abs_dt_ms)), 2)} ms (gate 2 ms)`);
  push("Station window", `${pretty(r.package.station_window_s, 0)} s`);
  const line = node("div", null, "check-list");
  for (const [label, value] of rows) {
    const row = node("div", null, "check-row");
    row.append(node("span", label), node("b", value));
    line.append(row);
  }
  return line;
}
function hallFindings(title, items, klass) {
  if (!items || !items.length) return null;
  const card = node("div", null, `hall-findings ${klass}`);
  card.append(node("h3", title));
  for (const item of items) card.append(node("p", "• " + item));
  return card;
}
function showHallResult(outcome) {
  const r = outcome.report, v = r.receipt_verdict;
  $("visual-title").textContent = "检具交接单 · Fixture handover";
  $("visual-unit").textContent = `${r.package.notice.specimen} · ${r.package.notice.package} · ${r.package.filename}`;
  empty($("switcher"));
  const sheet = node("div", null, "hall-sheet");

  const banner = node("div", null, `hall-banner ${hallVerdictClass(v.verdict)}`);
  const bLeft = node("div");
  bLeft.append(node("div", `收件判定 · ${v.verdict_label}`, "hall-banner-verdict"));
  bLeft.append(node("div", `${r.package.notice.specimen} · visit ${r.package.notice.visit} · package ${r.package.notice.package} · station ${pretty(r.package.station_window_s, 0)} s`, "hall-banner-meta"));
  const bRight = node("div");
  bRight.append(node("div", r.selected_label ? `本次选定签发单：${r.selected_label}` : "没有轨道通过全部签发门", "hall-banner-sheet"));
  bRight.append(node("div", `Engine verdict: ${v.verdict}`, "hall-banner-meta"));
  banner.append(bLeft, bRight);
  sheet.append(banner);

  const certs = node("div", null, "hall-certs");
  certs.append(hallCertCard("lab_transfer", r), hallCertCard("mount_polarity", r));
  sheet.append(certs);

  const field = node("div", null, "hall-fieldcard data-card");
  field.append(node("h3", "True field at the coupon vs axial probe"));
  const fit = r.coefficient.lab_joint_fit || r.coefficient.all_mounts_fit;
  const fieldLines = [];
  if (fit) fieldLines.push(`Thermoelectric-corrected joint fit over ${fit.mounts_used.join("/")}: K = ${pretty(fit.K_omega_per_t, 4)} Ω/T, common Bx/Bz = ${pretty(fit.r_bx_over_bz, 3)} (residual SD ${pretty(fit.residual_sd_ohm, 2)} Ω)`);
  fieldLines.push(`Axial probe reads |Bz| ≈ ${pretty(r.sessions.low.bz_abs_t, 4)} T on both field polarities; normal field uses Bn = Bz·cosθ + Bx·sinθ with signed lock angle θ.`);
  fieldLines.push(`Same-field monitor: ${r.same_field.available ? `deviation ${r.same_field.max_code_deviation} counts → ratio bound ${pretty(r.same_field.ratio_change_bound, 5)} (gate ${r.same_field.gate}); joint constraint ${r.same_field.joint_constraint_allowed ? "allowed" : "forbidden"}.` : "file absent."}`);
  fieldLines.push(`Independent clock gates: ${r.clock_gates.available ? (r.clock_gates.independent_clock_corroboration ? "K1/K2 clamp-ready and Q1/Q2 opposite-field settled events corroborated" : "settled gate events incomplete") + ` · span ${pretty(r.clock_gates.clock_span_s, 1)} s` : "absent."}`);
  for (const line of fieldLines) field.append(node("p", line, "hall-fieldline"));
  sheet.append(field);

  const rejectCard = hallFindings("Provable non-conformance · 退回依据", v.reject_findings, "hall-reject-card");
  const supplementCard = hallFindings("Missing / unsupported evidence · 待补依据", v.supplement_findings, "hall-supplement-card");
  const gapCard = hallFindings("Remaining-evidence notes", v.evidence_gaps, "hall-gap-card");
  for (const card of [rejectCard, supplementCard, gapCard]) if (card) sheet.append(card);
  sheet.append(node("p", `Decision basis: ${v.acceptance_basis}.`, "hall-basis"));

  empty($("visual-stage"), [sheet]);
  empty($("checks"), [hallCheckRows(r)]);

  const detail = [];
  detail.push(dataTable("Mount evidence · lock angle, corrected response and timing",
    ["Mount", "θ (°)", "Clamp lock", "Edge status", "Cadence", "Sufficient blocks", "h corrected odd (Ω)", "|Bz| (T)", "Max dt (ms)"],
    ["low", "near", "high", "installed"].map(m => {
      const s = r.sessions[m];
      return [m, pretty(s.angle_deg, 2), s.lock_ok ? "closed >500" : "NOT LOCKED", s.edge_status,
        s.cadence_ok ? "qualified" : "OUT OF BAND", `${s.usable_blocks.length} of 2 (thermal ${s.thermal_supported_rows}/${s.thermal_rows})`,
        pretty(s.h_corrected_odd_ohm, 5), pretty(s.bz_abs_t, 4), pretty(s.timing_max_abs_dt_ms, 2)];
    })));
  const instCells = Object.entries(r.sessions.installed.cells).map(([cell, c]) =>
    [cell, c.edge_count, c.cycles_complete ? "complete" : "INCOMPLETE", c.supported, c.unsupported,
     c.supported_low_adc_lt_500, pretty(c.cadence_hz, 3)]);
  detail.push(dataTable("Installed receiver edge cells · two polarities × four groups × 24 cycles",
    ["Cell (slot/coil)", "Edges", "Cycles 0–23", "Supported", "Unsupported", "Supported ADC<500", "Cadence (Hz)"], instCells));
  detail.push(dataTable("Bridge calibration rulers (least-squares fits)",
    ["Ruler file", "Thermopile (ADU/K)", "Open transverse (ADU/K)", "Magnet probe (ADU/T)", "Thermopile residual SD"],
    ["settled", "cycling"].filter(k => r.calibration[k]).map(k => {
      const c = r.calibration[k];
      return [k, pretty(c.thermopile_adu_per_K, 1), pretty(c.open_transverse_adu_per_K, 1),
        pretty(c.magnet_adu_per_T, 1), pretty(c.thermopile_residual_sd_adu, 1)];
    })));
  const raw = node("details", null, "data-card");
  const exact = node("pre", "Open for the calculation record, retained identities and verdict.");
  raw.append(node("summary", "Originals, calculation record and reproducibility"), exact);
  raw.addEventListener("toggle", () => {
    if (raw.open) exact.textContent = JSON.stringify({
      calculation: outcome.record?.calculation || outcome.record,
      report_identities: r.original_evidence || {package: r.package, sessions: Object.fromEntries(Object.entries(r.sessions).map(([m, s]) => [m, s.inner_archives]))},
      receipt_verdict: v,
    }, null, 2);
  });
  detail.push(raw);
  empty($("result-detail"), detail);
}
function hallCertCard(track, r) {
  const t = r.certificates[track];
  const card = node("section", null, "hall-cert " + (t.eligible ? "eligible" : "blocked"));
  const head = node("header", null, "hall-cert-head");
  head.append(node("h3", t.label), node("span", t.eligible ? "Gates pass · 可签发" : "Gates fail · 不可签"));
  card.append(head);
  if (t.coefficient_range_omega_t)
    card.append(node("p", `Conservative range: ${pretty(t.coefficient_range_omega_t[0], 4)} – ${pretty(t.coefficient_range_omega_t[1], 4)} Ω/T`));
  if (t.point_k_omega_t !== null && t.point_k_omega_t !== undefined)
    card.append(node("p", `Point K ≈ ${pretty(t.point_k_omega_t, 4)} Ω/T${t.fitted_r_bx_bz !== undefined && t.fitted_r_bx_bz !== null ? ` · fitted Bx/Bz ≈ ${pretty(t.fitted_r_bx_bz, 3)}` : ""}`));
  if (track === "mount_polarity")
    card.append(node("p", `Installed lock angle θ = ${pretty(t.installed_angle_deg, 2)}° · edge status: ${t.edge_status} · max match dt ${pretty(t.timing_max_dt_ms, 2)} ms`));
  if (track === "lab_transfer")
    card.append(node("p", `Tilt positions used: ${(t.mounts_used || []).join(", ")} · acquisition span ${pretty(t.acquisition_span_s, 1)} s`));
  card.append(hallGateList(t.gates));
  return card;
}
async function boot() {
  $("settings-form").addEventListener("submit",calculate);
  $("save-form").addEventListener("submit",saveControl);
  $("open-sources").addEventListener("click",openSources);
  $("open-saved").addEventListener("click",savedLibrary);
  $("original-file").addEventListener("change",uploadFile);
  $("evidence-file").addEventListener("change",verifyFile);
  try {
    const dashboard = await api("/api/workbench");
    state.catalog = [...dashboard.operations.core,...dashboard.operations.additional.map(item => ({...item,extra:true}))];
    state.examples = dashboard.teaching_examples;
    await refreshOriginals();
    const deep = location.pathname.match(/^\/saved\/(section-[a-f0-9]{32})$/);
    if (deep) await loadSaved(deep[1]);
    else {
      state.primary = await sample("working-sheet");
      sourceInfo();drawNav();formSettings();await calculate();
    }
  } catch (error) {
    sourceInfo();drawNav();formSettings();waitMessage(error.message);notify(error.message);
  }
}
boot();
