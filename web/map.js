"use strict";

const byId = (id) => document.getElementById(id);
const dataset = JSON.parse(byId("dataset").textContent);
const campus = JSON.parse(byId("basemap").textContent);
const map = L.map("map", { zoomSnap: 0.25, maxZoom: 21 });
map.attributionControl.setPrefix(false);
map.attributionControl.addAttribution(
  'Basemap © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
);
L.control.scale({ imperial: false }).addTo(map);

for (const [name, order] of Object.entries({ labels: 405, links: 410, headings: 420, points: 430, photos: 440, predictions: 450 })) {
  map.createPane(name).style.zIndex = order;
}

const baseStyles = {
  park: { weight: 1, color: "#c9dac4", fillColor: "#dce8d4", fillOpacity: 0.95 },
  building: { weight: 0.8, color: "#cbd2cd", fillColor: "#dde3dd", fillOpacity: 0.98 },
  road: { weight: 7, color: "#ffffff", opacity: 0.94 },
  path: { weight: 2, color: "#fcfdfa", opacity: 0.85 },
};
L.geoJSON(campus, {
  filter: (feature) => feature.properties.kind !== "label",
  interactive: false,
  style: (feature) => baseStyles[feature.properties.kind],
}).addTo(map);

const labels = L.geoJSON(campus, {
  filter: (feature) => feature.properties.kind === "label",
  pointToLayer(feature, location) {
    const label = document.createElement("span");
    label.textContent = feature.properties.name;
    const icon = L.divIcon({ className: "street-name", iconSize: [0, 0], html: label });
    return L.marker(location, { icon, pane: "labels", interactive: false, keyboard: false });
  },
}).addTo(map);

const observedKeys = ["train", "validation", "test", "excluded"];
const comparisonKeys = ["test", "validation"];
const controls = Object.fromEntries(
  [...observedKeys, "predictions", "heading"].map((key) => [key, byId(key)])
);
const layers = Object.fromEntries(
  [...observedKeys, "heading", "selection", "testLinks"].map((key) => [key, L.layerGroup()])
);
const comparisons = Object.fromEntries(comparisonKeys.map((key) => [key, {
  photos: dataset[key],
  observed: new Map(),
  predictions: new Map(),
  overlay: L.layerGroup(),
}]));
const photoButtons = new Map();
let activeSplit = dataset.test.length ? "test" : "validation";
let selected = null;

const basename = (path) => path.split("/").at(-1);
const coords = (point) => point.map((value) => value.toFixed(6)).join(", ");
const meters = (value) => `${value.toFixed(1)} m`;
const degrees = (value) => `${value.toFixed(1)}°`;
const errorStyle = { weight: 1.5, color: "#5141b4", dashArray: "4 5", opacity: 0.52 };

function details(title, entries) {
  const container = document.createElement("div");
  container.className = "popup-detail";
  const heading = document.createElement("strong");
  heading.textContent = title;
  const list = document.createElement("dl");
  for (const [label, value] of entries) {
    const term = document.createElement("dt");
    term.textContent = label;
    const description = document.createElement("dd");
    description.textContent = value;
    list.append(term, description);
  }
  container.append(heading, list);
  return container;
}

function marker(point, type, pane, title) {
  const dot = document.createElement("span");
  dot.setAttribute("aria-hidden", "true");
  return L.marker(point, {
    pane, title,
    icon: L.divIcon({ className: `map-marker ${type}`, html: dot, iconSize: [20, 20] }),
  });
}

function headingArrow(point, heading, style = "") {
  const arrow = document.createElement("i");
  arrow.style.transform = `rotate(${heading}deg)`;
  const icon = L.divIcon({
    className: `heading-icon ${style}`, html: arrow, iconSize: [9, 22], iconAnchor: [4.5, 22],
  });
  return L.marker(point, { pane: "headings", icon, interactive: false, keyboard: false });
}

function byPosition(points) {
  const groups = new Map();
  for (const item of points) {
    const key = item.point.join(",");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  return groups.values();
}

for (const frames of byPosition(dataset.train)) {
  const { point } = frames[0];
  const title = frames.length === 1 ? basename(frames[0].image) : `${frames.length} training images`;
  const fields = [["GPS", coords(point)]];
  for (const frame of frames) {
    const name = basename(frame.image);
    if (frame.heading !== null) {
      fields.push([frames.length === 1 ? "Heading" : name, `${degrees(frame.heading)} true`]);
      headingArrow(point, frame.heading).addTo(layers.heading);
    } else if (frames.length > 1) {
      fields.push([name, "—"]);
    }
  }
  marker(point, "train", "points", title).bindPopup(details(title, fields)).addTo(layers.train);
}

for (const images of byPosition(dataset.excluded)) {
  const {point, reason, detail} = images[0];
  const title = images.length === 1 ? basename(images[0].image) : `${images.length} excluded images`;
  const fields = [["GPS", coords(point)], ["Reason", reason.replaceAll("_", " ")], ["Review", detail]];
  marker(point, "excluded", "photos", title).bindPopup(details(title, fields)).addTo(layers.excluded);
}

function observedPopup(split, photos) {
  const { point, heading } = photos[0];
  const title = photos.length === 1 ? basename(photos[0].image) : `${photos.length} ${split} images`;
  const fields = [["GPS", coords(point)]];
  if (photos.length === 1 && heading != null) fields.push(["Measured heading", degrees(heading)]);
  const popup = details(title, fields);
  const list = document.createElement("ul");
  list.className = "popup-images";
  for (const photo of photos) {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = photos.length === 1 ? "Inspect image" : basename(photo.image);
    button.addEventListener("click", () => focusPhoto(split, photo));
    row.append(button);
    list.append(row);
  }
  popup.append(list);
  return popup;
}

function predictionPopup(photo) {
  const fields = [
    ["Measured GPS", coords(photo.point)], ["Predicted GPS", coords(photo.prediction)],
    ["Location error", meters(photo.error)],
  ];
  if (photo.predicted_heading != null) {
    fields.push(
      ["Measured heading", `${degrees(photo.heading)} true`],
      ["Predicted heading", `${degrees(photo.predicted_heading)} true`],
      ["Heading error", degrees(photo.heading_error)]
    );
  }
  return details(basename(photo.image), fields);
}

for (const [split, group] of Object.entries(comparisons)) {
  for (const photos of byPosition(group.photos)) {
    const { point, image } = photos[0];
    const pin = marker(point, split, "photos", basename(image))
      .bindPopup(observedPopup(split, photos))
      .addTo(layers[split]);
    for (const photo of photos) group.observed.set(photo.image, pin);
  }
  for (const photo of group.photos) {
    if (!photo.prediction) continue;
    const type = split === "validation" ? "predictions quiet" : "predictions";
    const pin = marker(photo.prediction, type, "predictions", `Prediction for ${basename(photo.image)}`)
      .bindPopup(predictionPopup(photo))
      .addTo(group.overlay);
    pin.on("click", () => {
      selected = photo;
      updateSelection();
    });
    group.predictions.set(photo.image, pin);
    if (split === "test") {
      L.polyline([photo.point, photo.prediction], {
        ...errorStyle, pane: "links", interactive: false,
      }).addTo(layers.testLinks);
    }
  }
}

function renderPhotoList() {
  const list = byId("photo-list");
  list.replaceChildren();
  photoButtons.clear();
  const photos = comparisons[activeSplit].photos;
  const sorted = activeSplit === "validation"
    ? [...photos].sort((a, b) => (b.error ?? -1) - (a.error ?? -1))
    : photos;
  for (const photo of sorted) {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.title = photo.image;
    const label = document.createElement("span");
    label.className = "photo-label";
    const filename = document.createElement("span");
    filename.className = "photo-name";
    filename.textContent = basename(photo.image);
    label.append(filename);
    if (activeSplit === "validation") {
      const session = document.createElement("span");
      session.className = "photo-session";
      session.textContent = photo.image.split("/")[1].replaceAll(/[_-]+(?=\D)/g, " ").trim();
      label.append(session);
    }
    const error = document.createElement("span");
    error.className = "photo-error";
    error.textContent = photo.prediction ? meters(photo.error) : "—";
    button.append(label, error);
    button.addEventListener("click", () => focusPhoto(activeSplit, photo));
    row.append(button);
    list.append(row);
    photoButtons.set(photo.image, button);
  }
  list.scrollTop = 0;
  byId("no-photos").hidden = photos.length > 0;
}

function showLayer(layer, visible) {
  if (visible) layer.addTo(map);
  else layer.removeFrom(map);
}

function updateSelection() {
  const group = comparisons[activeSplit];
  const name = selected?.image;
  for (const pin of new Set(group.observed.values())) pin.getElement()?.classList.remove("active");
  group.observed.get(name)?.getElement()?.classList.add("active");
  for (const [image, pin] of group.predictions) pin.getElement()?.classList.toggle("active", image === name);
  for (const [image, button] of photoButtons) button.setAttribute("aria-pressed", String(image === name));

  const observedVisible = controls[activeSplit].checked;
  const predictionsVisible = controls.predictions.checked && !controls.predictions.disabled;
  layers.selection.clearLayers();
  if (selected?.prediction && observedVisible && predictionsVisible) {
    L.polyline([selected.point, selected.prediction], {
      ...errorStyle, weight: 3, opacity: 0.95, pane: "links", interactive: false,
    }).addTo(layers.selection);
  }
  if (selected?.predicted_heading != null) {
    if (observedVisible) headingArrow(selected.point, selected.heading, "measured").addTo(layers.selection);
    if (predictionsVisible) headingArrow(selected.prediction, selected.predicted_heading, "predicted").addTo(layers.selection);
  }
  byId("pair-key").hidden = !(
    observedVisible && predictionsVisible && (activeSplit === "test" || selected?.prediction)
  );
}

function visiblePoints() {
  const group = comparisons[activeSplit];
  return [
    ...observedKeys.flatMap((key) => controls[key].checked ? dataset[key].map((item) => item.point) : []),
    ...(controls.predictions.checked ? group.photos.flatMap((photo) => photo.prediction ? [photo.prediction] : []) : []),
  ];
}

function syncLayers() {
  for (const key of observedKeys) showLayer(layers[key], controls[key].checked);
  controls.heading.disabled = !controls.train.checked || !layers.heading.getLayers().length;
  showLayer(layers.heading, controls.heading.checked && !controls.heading.disabled);
  const predictionCount = comparisons[activeSplit].predictions.size;
  controls.predictions.disabled = !predictionCount;
  byId("predictions-count").textContent = predictionCount;
  for (const key of comparisonKeys) {
    showLayer(comparisons[key].overlay, key === activeSplit && controls.predictions.checked && !!predictionCount);
  }
  showLayer(layers.testLinks, activeSplit === "test" && controls.test.checked && controls.predictions.checked && !!predictionCount);
  byId("fit").disabled = visiblePoints().length === 0;
  byId("map-status").hidden = !byId("fit").disabled;
  updateSelection();
}

function selectSplit(split) {
  map.closePopup();
  // Clear old marker highlights while their layer is still mounted.
  selected = null;
  updateSelection();
  activeSplit = split;
  for (const key of comparisonKeys) {
    byId(`split-${key}`).setAttribute("aria-pressed", String(key === split));
  }
  renderPhotoList();
  syncLayers();
}

function focusPhoto(split, photo) {
  if (split !== activeSplit) selectSplit(split);
  controls[split].checked = true;
  selected = photo;
  syncLayers();
  const showPrediction = controls.predictions.checked && photo.prediction;
  const pins = showPrediction ? [photo.point, photo.prediction] : [photo.point];
  map.fitBounds(L.latLngBounds(pins), { padding: [65, 80], maxZoom: 19, animate: false });
  const group = comparisons[split];
  (showPrediction ? group.predictions : group.observed).get(photo.image).openPopup();
}

function fitPoints() {
  const points = visiblePoints();
  if (points.length) map.fitBounds(L.latLngBounds(points), { padding: [60, 65], maxZoom: 19, animate: false });
}

for (const key of observedKeys) {
  byId(`${key}-count`).textContent = dataset[key].length;
  controls[key].disabled = dataset[key].length === 0;
  if (controls[key].disabled) controls[key].checked = false;
}
byId("validation-layer").hidden = !dataset.validation.length;
byId("excluded-layer").hidden = !dataset.excluded.length;
byId("split-switch").hidden = comparisonKeys.filter((key) => dataset[key].length).length < 2;
for (const key of comparisonKeys) {
  byId(`split-${key}`).addEventListener("click", () => selectSplit(key));
}
for (const input of Object.values(controls)) input.addEventListener("change", syncLayers);
byId("fit").addEventListener("click", fitPoints);
map.on("zoomend", () => {
  if (map.getZoom() >= 17.5) labels.addTo(map);
  else labels.removeFrom(map);
});
layers.selection.addTo(map);
selectSplit(activeSplit);
fitPoints();
if (dataset.bounds) {
  const {south, west, north, east} = dataset.bounds;
  L.rectangle([[south, west], [north, east]], {
    color: "#526b64", weight: 1.5, dashArray: "6 5", interactive: false, fill: false,
  }).addTo(map);
}
