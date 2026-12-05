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

const controls = Object.fromEntries(["train", "test", "predictions", "heading"].map((key) => [key, byId(key)]));
const layers = Object.fromEntries(
  ["train", "test", "predictions", "heading", "links"].map((key) => [key, L.layerGroup()])
);
const testMarkers = new Map();
const predictionMarkers = new Map();
const links = new Map();
const photoButtons = new Map();
let selected = null;

const basename = (path) => path.split("/").at(-1);
const coords = (point) => point.map((value) => value.toFixed(6)).join(", ");
const meters = (value) => `${value.toFixed(1)} m`;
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
      fields.push([frames.length === 1 ? "Heading" : name, `${frame.heading.toFixed(1)}° true`]);
      const arrow = document.createElement("i");
      arrow.style.transform = `rotate(${frame.heading}deg)`;
      const icon = L.divIcon({ className: "heading-icon", html: arrow, iconSize: [9, 22], iconAnchor: [4.5, 22] });
      L.marker(point, { pane: "headings", icon, interactive: false, keyboard: false }).addTo(layers.heading);
    } else if (frames.length > 1) {
      fields.push([name, "—"]);
    }
  }
  marker(point, "train", "points", title).bindPopup(details(title, fields)).addTo(layers.train);
}

function observePhoto(photos) {
  const photo = photos[0];
  const title = photos.length === 1 ? basename(photo.image) : `${photos.length} test photos`;
  const fields = [["GPS", coords(photo.point)]];
  if (photos.length > 1) fields.push(["Photos", photos.map((item) => basename(item.image)).join(", ")]);
  return marker(photo.point, "test", "photos", title)
    .bindPopup(details(title, fields))
    .addTo(layers.test);
}

for (const photos of byPosition(dataset.test)) {
  const pin = observePhoto(photos);
  for (const photo of photos) testMarkers.set(photo.image, pin);
}

for (const photo of dataset.test) {
  const name = basename(photo.image);
  if (photo.prediction) {
    const pin = marker(photo.prediction, "predictions", "predictions", `Prediction for ${name}`)
      .bindPopup(details(name, [
        ["Predicted", coords(photo.prediction)], ["GPS", coords(photo.point)], ["Error", meters(photo.error)],
      ]))
      .addTo(layers.predictions);
    pin.on("click", () => select(photo.image));
    predictionMarkers.set(photo.image, pin);
    const line = L.polyline([photo.point, photo.prediction], {
      ...errorStyle, pane: "links", interactive: false,
    }).addTo(layers.links);
    links.set(photo.image, line);
  }

  const row = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-pressed", "false");
  const filename = document.createElement("span");
  filename.className = "photo-name";
  filename.textContent = name;
  const error = document.createElement("span");
  error.className = "photo-error";
  error.textContent = photo.prediction ? meters(photo.error) : "—";
  button.append(filename, error);
  button.addEventListener("click", () => focusPhoto(photo));
  row.append(button);
  byId("photo-list").append(row);
  photoButtons.set(photo.image, button);
}

function updateSelection() {
  for (const pin of new Set(testMarkers.values())) pin.getElement()?.classList.remove("active");
  for (const [name, pin] of predictionMarkers) {
    pin.getElement()?.classList.toggle("active", name === selected);
  }
  testMarkers.get(selected)?.getElement()?.classList.add("active");
  for (const [name, button] of photoButtons) button.setAttribute("aria-pressed", String(name === selected));
  for (const [name, line] of links) {
    line.setStyle(name === selected ? { weight: 3, opacity: 0.95 } : errorStyle);
    if (name === selected) line.bringToFront();
  }
}

function select(name) {
  selected = name;
  updateSelection();
}

function visiblePoints() {
  return [
    ...(controls.train.checked ? dataset.train.map((frame) => frame.point) : []),
    ...(controls.test.checked ? dataset.test.map((photo) => photo.point) : []),
    ...(controls.predictions.checked ? dataset.test.flatMap((photo) => photo.prediction ? [photo.prediction] : []) : []),
  ];
}

function syncLayers() {
  controls.heading.disabled = !controls.train.checked || !layers.heading.getLayers().length;
  const showLinks = controls.test.checked && controls.predictions.checked && predictionMarkers.size > 0;
  for (const [key, group] of Object.entries(layers)) {
    const visible = key === "links" ? showLinks : controls[key].checked && !controls[key].disabled;
    if (visible) group.addTo(map);
    else group.removeFrom(map);
  }
  byId("pair-key").hidden = !showLinks;
  byId("fit").disabled = visiblePoints().length === 0;
  byId("map-status").hidden = !byId("fit").disabled;
  updateSelection();
}

function focusPhoto(photo) {
  controls.test.checked = true;
  if (photo.prediction) controls.predictions.checked = true;
  syncLayers();
  select(photo.image);
  const pins = photo.prediction ? [photo.point, photo.prediction] : [photo.point];
  map.fitBounds(L.latLngBounds(pins), { padding: [70, 85], maxZoom: 19, animate: false });
  if (photo.prediction) predictionMarkers.get(photo.image).openPopup();
  else testMarkers.get(photo.image).openPopup();
}

function fitPoints() {
  const points = visiblePoints();
  if (points.length) map.fitBounds(L.latLngBounds(points), { padding: [60, 65], maxZoom: 19, animate: false });
}

byId("train-count").textContent = dataset.train.length;
byId("test-count").textContent = dataset.test.length;
byId("predictions-count").textContent = predictionMarkers.size;
byId("no-photos").hidden = dataset.test.length > 0;
for (const key of ["train", "test", "predictions"]) {
  controls[key].disabled = layers[key].getLayers().length === 0;
  if (controls[key].disabled) controls[key].checked = false;
}
for (const input of Object.values(controls)) input.addEventListener("change", syncLayers);
byId("fit").addEventListener("click", fitPoints);
map.on("zoomend", () => {
  if (map.getZoom() >= 17.5) labels.addTo(map);
  else labels.removeFrom(map);
});
syncLayers();
fitPoints();
