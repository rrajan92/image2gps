def _column(fieldnames, aliases):
    for name in aliases:
        if name in fieldnames:
            return name
    raise ValueError(f"Missing CSV column: expected one of {aliases}")


def prepare_data(csv_path: str):
    """Load every evaluation image in CSV order and return raw GPS labels."""
    csv_path = Path(csv_path)
    if csv_path.is_dir():
        csv_path = csv_path / "metadata.csv"

    transform = ImageTransform(augment=False)
    images, targets = [], []
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        image_col = _column(columns, ("image_path", "filepath", "image", "path", "file_name"))
        lat_col = _column(columns, ("Latitude", "latitude", "lat"))
        lon_col = _column(columns, ("Longitude", "longitude", "lon"))
        for row in reader:
            path = csv_path.parent / Path(row[image_col])
            with Image.open(path) as photo:
                images.append(transform(ImageOps.exif_transpose(photo).convert("RGB")))
            # The evaluator's test CSV provides zeros. Targets never enter the image pipeline.
            targets.append([float(row[lat_col]), float(row[lon_col])])
    if not images:
        raise ValueError(f"No rows in {csv_path}")
    return torch.stack(images), torch.tensor(targets, dtype=torch.float64)
