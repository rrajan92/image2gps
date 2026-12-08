def retrieval_descriptor(features, hidden_size, parts):
    """L2-normalize each feature part, concatenate, and L2-normalize again."""
    spans = {
        "cls": (0, hidden_size),
        "strips": (hidden_size, 5 * hidden_size),
        "gem": (5 * hidden_size, 6 * hidden_size),
    }
    pieces = [F.normalize(features[:, spans[p][0]:spans[p][1]], dim=1) for p in parts]
    return F.normalize(torch.cat(pieces, dim=1), dim=1)


class Model(SubmissionBackbone):
    """Course entry point: frozen DINOv2 features (+ the regression model's hidden layer) ->
    k-NN GPS retrieval, blended with the regression prediction.

    The retrieval database (descriptors of labeled training images and their local
    east/north positions) is stored as fixed-shape buffers in model.pt. Inference
    uses only the input images; the evaluator's GPS labels are never seen here.
    """

    def __init__(self):
        super().__init__(**MODEL_KWARGS)
        self.gps_frame = GPSFrame(**GPS_FRAME)
        size, width = RETRIEVAL["database_size"], RETRIEVAL["descriptor_width"]
        self.register_buffer("retrieval_descriptors", torch.zeros(size, width))
        self.register_buffer("retrieval_positions", torch.zeros(size, 2))
        if RETRIEVAL.get("video_penalty", 0.0):
            # -video_penalty for video-frame entries, 0 for photos: a photo match is preferred unless
            # a video frame is clearly more similar.
            self.register_buffer("retrieval_offsets", torch.zeros(size))
        if RETRIEVAL.get("heading_bonus", 0.0):
            # Recorded compass heading of each entry as (sin, cos). The similarity gains
            # heading_bonus x (predicted query heading . entry heading): matches facing the way the
            # model thinks the photo faces are preferred. The predicted vector is left unnormalized,
            # so a less confident heading prediction has less effect.
            self.register_buffer("retrieval_headings", torch.zeros(size, 2))
            if RETRIEVAL["heading_source"] == "dedicated":
                # Separate heading predictor: standardized features -> 36 ten-degree direction bins.
                # Its prediction is the probability-weighted mean (sin, cos) of the bins.
                width, bins = 6 * self.hidden_size, RETRIEVAL["heading_bins"]
                self.heading_net = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 512), nn.GELU(),
                                                 nn.Dropout(0.2), nn.Linear(512, bins))
                self.register_buffer("heading_mean", torch.zeros(width))
                self.register_buffer("heading_std", torch.ones(width))
                self.register_buffer("heading_bins", torch.zeros(bins, 2))
        self.eval()

    def predict_heading(self, embeddings):
        logits = self.heading_net((embeddings - self.heading_mean) / self.heading_std)
        return logits.softmax(dim=1) @ self.heading_bins

    def retrieve(self, embeddings, heading=None):
        query = retrieval_descriptor(embeddings, self.hidden_size, RETRIEVAL["parts"])
        geo_weight = RETRIEVAL.get("geo_weight", 0.0)
        if geo_weight:
            # Geo-aware descriptor: append the trained regression model's 256-d hidden layer.
            hidden = F.normalize(self.shared(embeddings[:, :self.hidden_size]), dim=1)
            query = F.normalize(torch.cat((query, geo_weight * hidden), dim=1), dim=1)
        similarities = query @ self.retrieval_descriptors.T
        if RETRIEVAL.get("video_penalty", 0.0):
            similarities = similarities + self.retrieval_offsets
        if RETRIEVAL.get("heading_bonus", 0.0):
            similarities = similarities + RETRIEVAL["heading_bonus"] * (heading @ self.retrieval_headings.T)
        top, index = similarities.topk(RETRIEVAL["k"], dim=1)
        weights = torch.softmax(top / RETRIEVAL["temperature"], dim=1)
        return (weights.unsqueeze(-1) * self.retrieval_positions[index]).sum(dim=1)

    @torch.inference_mode()
    def predict(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.stack(list(batch))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected (N, 3, 224, 224), got {tuple(batch.shape)}")
        self.eval()
        if not self.retrieval_descriptors.abs().sum() > 0:
            raise ValueError("The retrieval database was not loaded from model.pt.")
        if RETRIEVAL.get("video_count") and int((self.retrieval_offsets != 0).sum()) != RETRIEVAL["video_count"]:
            raise ValueError("The retrieval similarity offsets were not loaded from model.pt.")
        use_heading = bool(RETRIEVAL.get("heading_bonus", 0.0))
        dedicated = use_heading and RETRIEVAL["heading_source"] == "dedicated"
        if use_heading and not self.retrieval_headings.abs().sum() > 0:
            raise ValueError("The retrieval headings were not loaded from model.pt.")
        if dedicated and not self.heading_bins.abs().sum() > 0:
            raise ValueError("The heading predictor was not loaded from model.pt.")
        embeddings = self.encode(batch.to("cpu"))
        outputs = self.predict_embeddings(embeddings, include_heading=use_heading and not dedicated)
        heading = self.predict_heading(embeddings) if dedicated else outputs.get("heading")
        retrieved = self.retrieve(embeddings, heading)
        alpha = RETRIEVAL["retrieval_weight"]
        if alpha < 1:
            regressed = outputs["position"]
            positions = alpha * retrieved + (1 - alpha) * regressed
        else:
            positions = retrieved
        if not torch.isfinite(positions).all():
            raise ValueError("The model produced non-finite coordinates.")
        return [list(self.gps_frame.decode(position)) for position in positions.cpu().tolist()]


def get_model():
    return Model()
