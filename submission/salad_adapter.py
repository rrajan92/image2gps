"""Inference definitions appended to the incumbent's standalone model source."""

SALAD_CONFIG = dict(
    model_type="dinov2", hidden_act="gelu", use_swiglu_ffn=False, pruned_heads={},
    image_size=224, patch_size=14, hidden_size=768, num_attention_heads=12,
    use_mask_token=True, num_channels=3, mlp_ratio=4, layerscale_value=1,
    layer_norm_eps=1e-6, qkv_bias=True, num_hidden_layers=12,
)


class SaladAggregation(nn.Module):
    """Aggregate ViT-B/14 tokens using the published SALAD weights."""

    def __init__(self):
        super().__init__()
        self.token_features = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 256))
        self.cluster_features = nn.Sequential(
            nn.Conv2d(768, 512, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(512, 128, 1),
        )
        self.score = nn.Sequential(
            nn.Conv2d(768, 512, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(512, 64, 1),
        )
        self.dust_bin = nn.Parameter(torch.ones(()))

    def forward(self, patches, cls):
        scores = self.score(patches).flatten(2)
        batch, clusters, tokens = scores.shape
        scores = torch.cat((scores, self.dust_bin.expand(batch, 1, tokens)), dim=1)
        log_mass = -math.log(tokens + clusters)
        row_mass = scores.new_full((clusters + 1,), log_mass)
        row_mass[-1] += math.log(tokens - clusters)
        column_dual = scores.new_zeros(batch, 1, tokens)
        for _ in range(3):
            row_dual = row_mass[None, :, None] - (scores + column_dual).logsumexp(dim=2, keepdim=True)
            column_dual = log_mass - (scores + row_dual).logsumexp(dim=1, keepdim=True)
        assignment = (scores + row_dual + column_dual - log_mass).exp()[:, :-1]
        local = torch.bmm(self.cluster_features(patches).flatten(2), assignment.transpose(1, 2))
        return F.normalize(torch.cat((
            F.normalize(self.token_features(cls), dim=1),
            F.normalize(local, dim=1).flatten(1),
        ), dim=1), dim=1)


class SaladHeading(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = projection(768, 256)
        self.strips = projection(4 * 768, 128)
        self.heading = nn.Linear(384, 2)

    def forward(self, cls, patches):
        strips = F.adaptive_avg_pool2d(patches, (1, 4)).flatten(1)
        return self.heading(torch.cat((
            self.shared(cls.half().float()), self.strips(strips.half().float()),
        ), dim=1))


IncumbentModel = Model


class Model(IncumbentModel):
    def __init__(self):
        super().__init__()
        self.salad_backbone = TorchDinov2(SALAD_CONFIG)
        self.salad_aggregation = SaladAggregation()
        self.salad_heading = SaladHeading()
        self.register_buffer("salad_prototypes", torch.zeros(len(self.retrieval.prototypes), 8448))
        self.register_buffer("salad_descriptors", torch.zeros(
            len(self.retrieval.image_anchor_ids), 8448, dtype=torch.float16,
        ))
        self.register_buffer("salad_patches", torch.zeros(
            len(self.retrieval.image_anchor_ids), 16, 768, dtype=torch.float16,
        ))
        self._normalized_salad_descriptors = None
        self.eval()

    def load_state_dict(self, *args, **kwargs):
        self._normalized_salad_descriptors = None
        return super().load_state_dict(*args, **kwargs)

    def _salad_features(self, images):
        tokens = self.salad_backbone(pixel_values=images).last_hidden_state
        cls = tokens[:, 0]
        patches = tokens[:, 1:].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
        global_descriptor = F.normalize(self.salad_aggregation(patches, cls).half().float(), dim=1)
        regions = F.adaptive_avg_pool2d(patches, (4, 4)).flatten(2).transpose(1, 2)
        return global_descriptor, F.normalize(regions.half().float(), dim=2), self.salad_heading(cls, patches)

    def _rerank(self, query, regions, heading, similarity, bank, ids, descriptors, patches):
        retrieval = self.retrieval
        heading = F.normalize(heading, dim=1)
        references = patch_reference_ids(
            query, heading, ids, retrieval.image_anchor_ids, descriptors,
            retrieval.image_headings, retrieval.heading_weight,
        )
        scores = heading_scores(similarity, heading, bank, ids, retrieval.heading_weight)
        # Only the selected SALAD references need to be unpacked and normalized.
        matches = []
        for region_batch, reference_batch in zip(regions.split(32), references.split(32)):
            selected = patches[reference_batch]
            if selected.dtype == torch.float16:
                selected = F.normalize(selected.float(), dim=-1)
            matches.append(patch_similarity(region_batch, selected))
        return scores + retrieval.patch_weight * torch.cat(matches)

    @torch.inference_mode()
    def predict_details(self, images):
        retrieval = self.retrieval
        embeddings = self.encode(images)
        outputs = self.predict_embeddings(embeddings)
        original_bank = (
            retrieval.anchor_ids, retrieval.locations, retrieval.prototypes, retrieval.reference_headings,
        )
        similarity, visual, original_ids, original_locations = visual_candidates(
            embeddings, self.hidden_size, original_bank, retrieval.candidates,
        )
        scores = heading_scores(
            similarity, F.normalize(outputs["heading"], dim=1), original_bank, original_ids,
            retrieval.heading_weight,
        )
        center, weights = weighted_position(scores, original_locations, retrieval.temperature)
        spread = candidate_spread_m(original_locations, center, weights, retrieval.scale_m)

        salad_query, salad_patches, salad_heading = self._salad_features(images)
        salad_bank = (retrieval.anchor_ids, retrieval.locations, self.salad_prototypes, retrieval.reference_headings)
        salad_similarity = salad_query @ self.salad_prototypes.T
        salad_scores = best_view_per_anchor(salad_similarity, retrieval.anchor_ids, len(retrieval.locations))
        ids = salad_scores.topk(retrieval.candidates, dim=1).indices
        original_patches = embeddings[:, 6 * self.hidden_size:].reshape(-1, 16, self.hidden_size)
        original = self._rerank(
            descriptor(embeddings, self.hidden_size), F.normalize(original_patches, dim=-1), outputs["heading"],
            similarity, original_bank, ids, retrieval.image_descriptors, retrieval.image_patches,
        )
        if self._normalized_salad_descriptors is None:
            self._normalized_salad_descriptors = F.normalize(self.salad_descriptors.float(), dim=1)
        salad = self._rerank(
            salad_query, salad_patches, salad_heading, salad_similarity, salad_bank, ids,
            self._normalized_salad_descriptors, self.salad_patches,
        )
        center, _ = weighted_position((original + salad) / 2, retrieval.locations[ids], retrieval.temperature)
        position, blend = blend_positions(
            outputs["position"].double(), center, visual_confidence(visual.amax(dim=1)), spread,
            retrieval.radius_m, retrieval.max_weight,
        )
        return position, blend, outputs["heading"], salad_heading

    @torch.inference_mode()
    def predict(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.stack(list(batch))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected (N, 3, 224, 224), got {tuple(batch.shape)}")
        self.eval()
        position = torch.cat([self.predict_details(images)[0] for images in batch.cpu().split(32)])
        if not torch.isfinite(position).all():
            raise ValueError("The model produced non-finite coordinates.")
        return [list(self.gps_frame.decode(row)) for row in position.tolist()]
