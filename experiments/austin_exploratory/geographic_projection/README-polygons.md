# Walkable polygon annotation and projection ablation

This package is standalone and uses the exact same saved predictions and campus map as the previous 27-configuration experiment. No model weights, images, GPU or training needed.

## Annotate campus

1. Extract the ZIP into a new folder such as `runs/polygon-experiment`.
2. Open `walkable_editor.html` in Chrome or Edge. It works offline and embeds the original campus map.
3. In Draw mode, click around the perimeter of each physically accessible sidewalk, path, plaza or courtyard. Use Finish polygon to close it. Draw separate regions around buildings or obstacles; overlaps are allowed, so connect narrow corridors and intersection polygons with small overlaps.
4. Map path lines are guides, not exact walkway boundaries. Use your own knowledge of the physical area. The editor displays no prediction points or measured GPS labels. Do not use evaluation results to choose boundaries or add missing polygons.
5. Use Pan/zoom to move the map and zoom; switch back to Draw to add vertices. Undo, cancel, select/zoom to a region, delete, and reopen a region for editing as needed.
6. Export GeoJSON. Save it as `walkable.geojson` in the extracted folder. Export periodically and import the file to continue if needed. The editor checks that polygons lie inside the survey rectangle and are not self-crossing.
7. Freeze the file before evaluating. Upload it to the chat if you want the experiment run here.

## Run on Windows PowerShell from image2gps repository root

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\image2gps_walkable_polygon_experiment.zip" -DestinationPath ".\runs\polygon-experiment"
Start-Process ".\runs\polygon-experiment\walkable_editor.html"
```

After saving the annotations to that folder:

```powershell
python runs/polygon-experiment/polygon_ablation.py --walkable runs/polygon-experiment/walkable.geojson --output runs/polygon-ablation-v1
python runs/polygon-experiment/polygon_ablation.py --walkable runs/polygon-experiment/walkable.geojson --split test --selection runs/polygon-ablation-v1/selection.json --output runs/polygon-ablation-v1-test
```

Dependencies: NumPy and Matplotlib (same as prior experiment). Use a fresh output name for each run. The first command compares 39 configurations: raw, boundary (4 strengths), nearest line (4 strengths), polygon union (4 strengths), for all three models. The test command uses validation-selected configurations only and verifies exact annotation and input hashes.

The polygon method leaves a point anywhere in the union unchanged. An outside point is moved toward the nearest point in the union by alpha = 0.25, 0.50, 0.75 or 1.00. Full projection must yield a feasible point. The code rejects self-intersections and supports overlapping simple polygons (no holes); use separate regions to avoid obstacles. The map uses the earlier filtering rectangle, not a separately verified official boundary. All annotation geometry is in longitude/latitude; projection uses local meters. Label coverage is a diagnostic, not a map construction input. All existing outputs are retained, plus inside-walkable counts and geometry. The program never edits inputs.

The archive intentionally contains no invented annotations. The user must supply the real geometry. Map source: repository campus.geojson, OpenStreetMap contributors. See inputs/sources.json.
