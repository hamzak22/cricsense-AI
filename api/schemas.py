"""Request and response schemas (Pydantic v2).

Out-of-range input (11 wickets, negative runs, a 21st over) is rejected with a 422 and
a clear message before it reaches a model: a model given an impossible state silently
returns a confident-looking wrong answer.

Already-decided states are *not* errors (target reached, all out, overs used up):
they are answered by the rule layer in `cricket.models.predict` and flagged
`decided=True`, the fix logged as Highlight 1 in docs/report-notes.md.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DEFAULT_VENUE = "Gaddafi Stadium, Lahore"


def _this_year() -> int:
    return date.today().year


# ---------------------------------------------------------------- win probability
class ChaseState(BaseModel):
    """The second innings at some point: what the chasing team has and needs."""
    target: int = Field(..., ge=1, le=400, description="Runs needed to win", examples=[181])
    score: int = Field(..., ge=0, le=450, description="Runs scored so far", examples=[120])
    wickets: int = Field(..., ge=0, le=10, description="Wickets fallen", examples=[4])
    balls_bowled: int = Field(..., ge=0, le=120, description="Legal balls bowled", examples=[90])
    venue: str = Field(DEFAULT_VENUE, min_length=3, max_length=100, examples=[DEFAULT_VENUE])


class WinProbResponse(BaseModel):
    win_probability: float = Field(..., description="P(chasing team wins)")
    runs_needed: int
    balls_left: int
    required_run_rate: float | None = Field(None,
                                            description="Runs per over; None if no balls left")
    decided: bool = Field(...,
                          description="True when the result is already settled (rule, not model)")
    venue_known: bool = Field(..., description="False if the model never saw this ground")
    model_version: str


# ---------------------------------------------------------------- final score
class ScoreState(BaseModel):
    """A first-innings checkpoint at the end of an over."""
    overs_done: int = Field(..., ge=0, le=20, examples=[10])
    runs: int = Field(..., ge=0, le=400, examples=[85])
    wickets: int = Field(..., ge=0, le=10, examples=[2])
    runs_last3: int = Field(..., ge=0, le=150, description="Runs in the last 3 overs",
                            examples=[27])
    wkts_last3: int = Field(..., ge=0, le=10, description="Wickets in the last 3 overs",
                            examples=[1])
    venue: str = Field(DEFAULT_VENUE, min_length=3, max_length=100)
    year: int = Field(default_factory=_this_year, ge=2016, le=2100)

    @model_validator(mode="after")
    def consistent(self):
        if self.runs_last3 > self.runs:
            raise ValueError("runs_last3 cannot exceed runs")
        if self.wkts_last3 > self.wickets:
            raise ValueError("wkts_last3 cannot exceed wickets")
        return self


class ScoreResponse(BaseModel):
    projected_total: float
    low: float | None = Field(None, description="80% range, lower bound")
    high: float | None = Field(None, description="80% range, upper bound")
    heuristic_total: float = Field(..., description="Current run rate x 20, for comparison")
    decided: bool
    venue_known: bool
    model_version: str


# ---------------------------------------------------------------- next overs
class NextOversRequest(BaseModel):
    runs_per_over: list[int] = Field(..., min_length=3, max_length=19,
                                     description="Runs in each completed over, in order",
                                     examples=[[8, 6, 11, 4, 9]])
    wickets: int = Field(..., ge=0, le=9)
    innings: Literal[1, 2] = 1
    year: int = Field(default_factory=_this_year, ge=2016, le=2100)

    @model_validator(mode="after")
    def runs_in_range(self):
        if any(r < 0 or r > 40 for r in self.runs_per_over):
            raise ValueError("runs in an over must be between 0 and 40")
        return self


class NextOversResponse(BaseModel):
    actual: list[float]
    forecast: list[float]
    projected_total: float
    model_version: str


# ---------------------------------------------------------------- fantasy XI
class FantasyRequest(BaseModel):
    venue: str = Field(..., min_length=3, examples=[DEFAULT_VENUE])
    team1: str = Field(..., min_length=2, examples=["Lahore Qalandars"])
    team2: str = Field(..., min_length=2, examples=["Karachi Kings"])
    squad1: list[str] = Field(..., min_length=11, max_length=16, description="team1's players")
    squad2: list[str] = Field(..., min_length=11, max_length=16, description="team2's players")

    @model_validator(mode="after")
    def distinct(self):
        if self.team1.strip().lower() == self.team2.strip().lower():
            raise ValueError("team1 and team2 must be different")
        names = [n.strip().lower() for n in self.squad1 + self.squad2]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"player names must be unique across both squads: {dupes}")
        return self


class FantasyPick(BaseModel):
    name: str
    team: str
    predicted_points: float
    captain: bool
    vice_captain: bool
    bat_role: str | None
    bowl_role: str | None
    known_player: bool = Field(..., description="False = no history, scored with the prior")


class FantasyResponse(BaseModel):
    xi: list[FantasyPick]
    predicted_total: float = Field(..., description="With captain x2 and vice-captain x1.5")
    model_version: str
