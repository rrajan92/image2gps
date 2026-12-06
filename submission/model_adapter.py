class Model(SubmissionBackbone):
    """The course's parameterless model plus GPS prediction interface.

    The evaluator loads the plain state dict from model.pt before predict().
    All preprocessing occurs in preprocess.py.
    """

    def __init__(self):
        super().__init__(**MODEL_KWARGS)
        self.gps_frame = GPSFrame(**GPS_FRAME)
        self.eval()

    @torch.inference_mode()
    def predict(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.stack(list(batch))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected (N, 3, 224, 224), got {tuple(batch.shape)}")
        self.eval()
        positions = self(batch.to("cpu"), include_heading=False)["position"]
        if not torch.isfinite(positions).all():
            raise ValueError("The model produced non-finite coordinates.")
        return [list(self.gps_frame.decode(position)) for position in positions.cpu().tolist()]


def get_model():
    return Model()
