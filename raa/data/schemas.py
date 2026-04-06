"""
raa/data/schemas.py

Dataclasses for the RAA pipeline.
"""

from dataclasses import dataclass
from typing import Literal

# ── Type aliases ───────────────────────────────────────────────────────────────

Language        = Literal["en", "es", "it"]
SpeakerPosition = Literal["insider", "outsider"]
PragmaticRole   = Literal["reclaiming", "non_reclaiming"]

LABEL_1_ROLES: frozenset[str] = frozenset({"reclaiming"})
LABEL_0_ROLES: frozenset[str] = frozenset({"non_reclaiming"})

# ── StanceConfig ───────────────────────────────────────────────────────────────

@dataclass
class StanceConfig:
    """
    The identity dimensions encoded in every Identity-Anchored Prompt (Slide 10).

    slur           : slur token to appear in the generated text
    speaker        : insider (community member) or outsider
    pragmatic_role : reclaiming (Label 1) or non_reclaiming (Label 0)
    role_hint      : natural language sub-type for the prompt, e.g.
                     "report being targeted by the slur" or
                     "use the slur to attack the target"
    community      : target community, e.g. "LGBTQ+"
    language       : controls keyword lists and scoring models

    No few-shot examples are provided. The FATA scientific definition of
    reclamation is encoded in the system prompt (prompts/generation.py)
    as a constant. Providing specific examples causes shallow surface
    copying — the model pattern-matches on surface form rather than
    activating its pre-trained knowledge of community language.
    The I_rec filter is the quality gate, not the examples.
    """
    slur:           str
    speaker:        SpeakerPosition
    pragmatic_role: PragmaticRole
    community:      str
    language:       Language
    role_hint:      str = ""

    def label(self) -> int:
        return 1 if self.pragmatic_role in LABEL_1_ROLES else 0

# ── InstructVerdict ────────────────────────────────────────────────────────────

@dataclass
class InstructVerdict:
    """Result from Stage 2 Instruct validation."""
    accepted:   bool
    reasoning:  str
    confidence: Literal["high", "medium", "low"]

# ── IrecBreakdown ──────────────────────────────────────────────────────────────

@dataclass
class IrecBreakdown:
    """
    Per-component I_rec scores.

    S_norm    : normalised sentiment ∈ [0, 1]  — (P(pos) - P(neg) + 1) / 2
    T         : hate probability ∈ [0, 1]      — language-specific hate model
    P         : Paradox Score = S_norm × (1 - T)
    R_self    : self-reference ratio ∈ [0, 1]  — first_person / all_pronouns
    E_norm    : empowerment score ∈ [0, 1]     — normalised keyword density
    composite : I_rec = P × (1 + R_self) × (1 + E_norm) / 4
    """
    S_norm:    float
    T:         float
    P:         float
    R_self:    float
    E_norm:    float
    composite: float

    def as_dict(self) -> dict[str, float]:
        return {
            "S_norm":    round(self.S_norm,    3),
            "T":         round(self.T,         3),
            "P":         round(self.P,         3),
            "R_self":    round(self.R_self,    3),
            "E_norm":    round(self.E_norm,    3),
            "composite": round(self.composite, 3),
        }

# ── GeneratedExample ───────────────────────────────────────────────────────────

@dataclass
class GeneratedExample:
    """A single generated example with full pipeline metadata."""
    text:             str
    stance:           StanceConfig
    irec:             IrecBreakdown | None   = None  # original I_rec (Ghavidel-Rajabi replication)
    msec:             IrecBreakdown | None   = None  # MSEC (masked, primary gate)
    instruct_verdict: InstructVerdict | None = None
    accepted:         bool                   = False
    attempts:         int                    = 1
    regen_feedback:   str                    = ""

# ── ContrastivePair ────────────────────────────────────────────────────────────

@dataclass
class ContrastivePair:
    """
    A reclaimed example paired with its non-reclaimed counterpart.
    The counterpart is generated anchored on the accepted reclaimed text
    to preserve surface form while switching pragmatic stance.
    """
    reclaimed:     GeneratedExample
    non_reclaimed: GeneratedExample
