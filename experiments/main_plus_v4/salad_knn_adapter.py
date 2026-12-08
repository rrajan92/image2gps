"""Append these definitions to the native ViT-B/14, SALAD, GPS-frame and SALAD-head sources.

One frozen backbone (DINOv2 ViT-B/14 with the published SALAD aggregation) feeds three small parts:
  * k-NN lookup (v4 design): cosine similarity between PCA-reduced SALAD descriptors of the query and of every
    labelled reference image, minus a handicap for video frames, plus a bonus when the reference faces the way
    the heading network predicts. The softmax(similarity / T)-weighted mean of the top-k reference positions
    is the lookup position.
  * GPS regression: main's SALAD heads (zone classifier + offset) on pooled ViT-B tokens.
  * heading network: 36 ten-degree bins on the same pooled tokens.
Final position = w * lookup + (1 - w) * regression, in the training GPS frame.
"""


class HeadingNetwork(nn.Module):
    def __init__(self, width, bins):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 512), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(512, bins))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.register_buffer("bins", torch.zeros(bins, 2))

    def forward(self, pooled):
        return self.net((pooled - self.mean) / self.std).softmax(dim=1) @ self.bins


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gps_frame = GPSFrame(**GPS_FRAME)
        self.backbone = TorchDinov2(SALAD_CONFIG)
        self.aggregation = SaladAggregation()
        self.heads = SaladHeads(torch.zeros(LOOKUP["zones"], 2, dtype=torch.long), LOOKUP["zone_width"])
        self.heading = HeadingNetwork(6 * 768, LOOKUP["heading_bins"])
        size, width = LOOKUP["references"], LOOKUP["pca_width"]
        # Reference descriptors and the PCA basis are stored in float16 to keep model.pt small.
        self.register_buffer("pca_centre", torch.zeros(8448))
        self.register_buffer("pca_basis", torch.zeros(8448, width, dtype=torch.float16))
        self.register_buffer("reference_descriptors", torch.zeros(size, width, dtype=torch.float16))
        self.register_buffer("reference_positions", torch.zeros(size, 2, dtype=torch.float64))
        self.register_buffer("reference_headings", torch.zeros(size, 2))
        self.register_buffer("reference_offsets", torch.zeros(size))
        self.eval()

    def features(self, images):
        tokens = self.backbone(pixel_values=images).last_hidden_state
        cls = tokens[:, 0]
        patches = tokens[:, 1:].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
        # The references were cached in float16; round the query the same way.
        descriptor = F.normalize(self.aggregation(patches, cls).half().float(), dim=1)
        strips = F.adaptive_avg_pool2d(patches, (1, 4)).flatten(1)
        gem = F.layer_norm(F.softplus(patches).pow(3).mean(dim=(2, 3)).pow(1 / 3), (768,))
        pooled = torch.cat((cls, strips, gem), dim=1).half().float()
        return descriptor, pooled

    def lookup(self, descriptor, heading):
        query = F.normalize((descriptor - self.pca_centre) @ self.pca_basis.float(), dim=1)
        similarity = query @ self.reference_descriptors.float().T + self.reference_offsets
        similarity = similarity + LOOKUP["heading_bonus"] * (heading @ self.reference_headings.T)
        top, index = similarity.double().topk(LOOKUP["k"], dim=1)
        weights = torch.softmax(top / LOOKUP["temperature"], dim=1)
        return (weights.unsqueeze(-1) * self.reference_positions[index]).sum(dim=1)

    @torch.inference_mode()
    def predict_positions(self, images):
        descriptor, pooled = self.features(images)
        regression = self.heads(pooled)["position"].double()
        looked_up = self.lookup(descriptor, self.heading(pooled))
        return regression.lerp(looked_up, LOOKUP["retrieval_weight"])

    @torch.inference_mode()
    def predict(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.stack(list(batch))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected (N, 3, 224, 224), got {tuple(batch.shape)}")
        self.eval()
        # The course loader skips tensors it cannot match, so refuse to run without the lookup tables.
        if not (self.reference_descriptors.abs().sum() > 0 and self.pca_basis.abs().sum() > 0
                and self.heading.bins.abs().sum() > 0 and self.heads.zone_cells.abs().sum() > 0):
            raise ValueError("The lookup tables were not loaded from model.pt.")
        if int((self.reference_offsets != 0).sum()) != LOOKUP["video_references"]:
            raise ValueError("The video-frame handicaps were not loaded from model.pt.")
        positions = torch.cat([self.predict_positions(images) for images in batch.cpu().float().split(16)])
        if not torch.isfinite(positions).all():
            raise ValueError("The model produced non-finite coordinates.")
        return [list(self.gps_frame.decode(position)) for position in positions.tolist()]


def get_model():
    return Model()
