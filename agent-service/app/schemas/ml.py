"""Contracts shared by inference, the grounded graph and the PDF renderer."""
from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator

Probability = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Version = Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")]


class Probabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ACK: Probability
    BCC: Probability
    MEL: Probability
    NEV: Probability
    SCC: Probability
    SEK: Probability

    @model_validator(mode="after")
    def normalized(self):
        if abs(sum(self.model_dump().values()) - 1) > 1e-6:
            raise ValueError("Invalid probability sum")
        return self


class Scores(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Version
    raw: Probabilities
    calibrated: Probabilities | None
    artifact_sha256: Digest
    image_sha256: Digest


class Prediction(Scores):
    heatmap: str | None = Field(default=None, max_length=300000, pattern=r"^[A-Za-z0-9+/]+=*$")
    explanation: str | None = Field(default=None, max_length=400)
