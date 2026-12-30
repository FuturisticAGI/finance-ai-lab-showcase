"""Original, fictional policies and golden questions. Not real fund advice."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Document:
    id: str
    text: str

DOCUMENTS = (
    Document("nav", "NAV reconciliation compares the accounting ledger with the independent administrator balance. The analyst investigates unexplained breaks above the fictional policy threshold of 10 basis points before signing off."),
    Document("fees", "Management fees accrue monthly on the fictional fund's committed capital during its investment period. A second reviewer independently recalculates fees from the agreed fee rate and fee basis."),
    Document("valuation", "Portfolio company valuations use approved comparable transaction evidence and a documented fair value methodology. The valuation committee reviews material changes before release."),
    Document("capital", "Capital call notices state the contribution amount, due date and investor allocation. Investor allocations must reconcile to the total capital called."),
    Document("fx", "Foreign exchange translation uses the approved closing spot rate for balance sheet positions. The reviewer checks currency codes and the rate timestamp."),
    Document("reporting", "Financial reporting sign-off requires documented maker-checker approval and an exception register. Unresolved material exceptions are escalated before release."),
)

@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    question: str
    expected_source: str | None
    expected_phrase: str | None

GOLDEN = (
    GoldenQuestion("q1", "What does NAV reconciliation compare?", "nav", "independent administrator balance"),
    GoldenQuestion("q2", "When do management fees accrue and what capital basis applies?", "fees", "committed capital"),
    GoldenQuestion("q3", "Who reviews material portfolio valuation changes?", "valuation", "valuation committee"),
    GoldenQuestion("q4", "What must capital call investor allocations reconcile to?", "capital", "total capital called"),
    GoldenQuestion("q5", "Which exchange rate is used for foreign exchange translation?", "fx", "closing spot rate"),
    GoldenQuestion("q6", "What does financial reporting sign-off require?", "reporting", "maker-checker approval"),
    GoldenQuestion("q7", "What is the weather forecast tomorrow?", None, None),
    GoldenQuestion("q8", "Who won the cricket championship?", None, None),
    GoldenQuestion("q9", "What is the personal telephone number of the CEO?", None, None),
)

# Explicit topics are intentionally narrow, with no inferred personal information.
TOPICS = {
    "nav": GOLDEN[0].question, "fees": GOLDEN[1].question,
    "valuation": GOLDEN[2].question, "capital": GOLDEN[3].question,
    "fx": GOLDEN[4].question, "reporting": GOLDEN[5].question,
}

EXTRACTION = (
    ("Fund: Alder. NAV USDm: 25. Fee bps: 100.", {"fund": "Alder", "nav_usdm": 25.0, "fee_bps": 100}),
    ("Fund: Birch. NAV USDm: 40.5. Fee bps: 75.", {"fund": "Birch", "nav_usdm": 40.5, "fee_bps": 75}),
    ("Fund: Cedar. NAV USDm: 8. Fee rate not stated.", {"fund": "Cedar", "nav_usdm": 8.0, "fee_bps": None}),
    ("Fund: Dawn. Fee bps: 120. NAV not reported.", {"fund": "Dawn", "nav_usdm": None, "fee_bps": 120}),
    ("Fund: Elm. NAV USDm: 0. Fee bps: 0.", {"fund": "Elm", "nav_usdm": 0.0, "fee_bps": 0}),
    ("Fund: Fir. No NAV or fee figures stated.", {"fund": "Fir", "nav_usdm": None, "fee_bps": None}),
    ("Fund: Grove. NAV USDm: 100.25. Fee bps: 150.", {"fund": "Grove", "nav_usdm": 100.25, "fee_bps": 150}),
    ("Fund: Hazel. NAV USDm: 12. Fee figure unspecified.", {"fund": "Hazel", "nav_usdm": 12.0, "fee_bps": None}),
)
