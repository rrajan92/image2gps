"""Append these definitions to the standalone SALAD encoder and GPS helpers."""


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gps_frame = GPSFrame(**GPS_FRAME)
        self.backbone = TorchDinov2(SALAD_CONFIG)
        self.aggregation = SaladAggregation()
        self.register_buffer("prototypes", torch.zeros(PROTOTYPES, 8448))
        self.register_buffer("anchor_ids", torch.zeros(PROTOTYPES, dtype=torch.long))
        self.register_buffer("locations", torch.zeros(ANCHORS, 2, dtype=torch.float64))
        self.eval()

    def _positions(self, images):
        tokens = self.backbone(pixel_values=images).last_hidden_state
        patches = tokens[:, 1:].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
        # Match the descriptor precision used to build the reference bank.
        descriptor = F.normalize(self.aggregation(patches, tokens[:, 0]).half().float(), dim=1)
        scores = best_view_per_anchor(descriptor @ self.prototypes.T, self.anchor_ids, len(self.locations))
        shortlist = scores.topk(CANDIDATES, dim=1)
        positions, _ = weighted_position(shortlist.values, self.locations[shortlist.indices], TEMPERATURE)
        return positions

    @torch.inference_mode()
    def predict(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.stack(list(batch))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected (N, 3, 224, 224), got {tuple(batch.shape)}")
        self.eval()
        positions = torch.cat([self._positions(images) for images in batch.cpu().split(32)])
        if not torch.isfinite(positions).all():
            raise ValueError("The model produced non-finite coordinates.")
        return [list(self.gps_frame.decode(position)) for position in positions.tolist()]


def get_model():
    return Model()
