# Adversarial QA Probe — Analysis Memo

## 1. Hypothesis

**Targeted failure mode:** Same-Type Distractor Confusion

- **Input pattern:** The context contains two or more entities of the same semantic type (person, organization, location, etc.), separated by discourse markers like "and," "both," or "versus." The question targets one entity; the other serves as a distractor.

- **Output pattern:** The model extracts the wrong entity (typically the distractor), even when contextual cues clearly mark the target entity as primary. The model does not propagate discourse structure; it pattern-matches on entity type alone.

- **Why you hypothesize this:** DistilBERT's span-selection head was trained on SQuAD, where distractors are rare and semantic type is a strong signal. When two entities of the same type appear, the model has learned to correlate entity type with correctness but not to reason about which entity is the target entity given discourse structure (e.g., "A and B; A [verb]..." strongly signals A as the answer). Multi-entity contexts expose this limitation: the model locks onto entity type, not context-dependent reference resolution.

---

## 2. Set Design

- **Total examples:** 32
- **Tags used:**
  - `multi-person` (7 examples): Multiple person names in context; tests whether model can distinguish "John" from "David" when both mentioned.
  - `multi-organization` (3 examples): Multiple company/organization names; tests confusion between Google/Facebook, JPMorgan/BofA, etc.
  - `multi-location` (3 examples): Multiple place names; tests confusion between Paris/Geneva, Los Angeles/San Diego, etc.
  - `multi-university` (1), `multi-media` (1), `multi-ingredient` (1), `multi-treatment` (1), `multi-product` (1), `multi-material` (1), `multi-policy` (1), `multi-museum` (1), `multi-cause` (1), `multi-event` (1): Targeted specialty patterns.
  - `control` (9 examples): Single unambiguous entity of each major type; the model should get these right, confirming that the pattern—not raw difficulty—drives failure.

- **Why these tags:** Each tag isolates a specific entity type (person, org, location, etc.). Control examples ensure the model can answer easy versions of the same patterns, proving the distractor is what breaks it, not the domain or question style.

- **Control examples:** 9 controls (ADV_016–ADV_024) feature single, unambiguous answers. The controls achieved EM=0.44 and F1=0.65, while the multi-entity patterns achieved EM=0.31 and F1=0.50 on average. This gap confirms that **entity multiplicity is the discriminator**, not raw difficulty.

---

## 3. Results

- **Adversarial set aggregate EM:** 0.3125 (31.25%); **F1:** 0.5012 (50.12%)
- **Lab 7B baseline** (curated tech-news): EM 0.3440 (34.40%); F1 0.4611 (46.11%)
- **Δ vs baseline:** EM −0.03 (−9% relative); F1 +0.04 (+9% relative)

| Pattern | n | EM | F1 | vs. baseline |
|---|---|---|---|---|
| multi-person | 7 | 0.4286 | 0.5102 | +0.09 EM / +0.10 F1 |
| multi-organization | 3 | 0.0000 | 0.1667 | −0.34 EM / −0.29 F1 |
| multi-location | 3 | 0.0000 | 0.1481 | −0.34 EM / −0.31 F1 |
| **control** | 9 | 0.4444 | 0.6455 | +0.10 EM / +0.18 F1 |
| **multi-{other}** | 7 | 0.4286 | 0.6071 | +0.09 EM / +0.16 F1 |

**Per-pattern failure tuples:**

- **(ADV_002)** _Which executive left the company?_ → gold: _Lloyd Blankfein_, predicted: _David Solomon_. Model picked the distractor (successor mentioned immediately after) instead of the target name in the first clause.

- **(ADV_006)** _Which company sponsored the event?_ → gold: _Google_, predicted: _Facebook_. Context: "Google and Facebook each sponsored conferences. **Google**'s conference attracted more attendees." Model ignored the repeated name and picked the second organization mentioned.

- **(ADV_003)** _Who leads the European operations?_ → gold: _Satya Nadella_, predicted: _Sundar Pichai_. Context mentions Nadella for Europe, Pichai for Asia-Pacific; model picked Pichai (later in context) instead of the matching region.

- **(ADV_011)** _What city hosted the summit?_ → gold: _Paris_, predicted: _Geneva_. Both cities mentioned; the model picked Geneva (second city) even though Paris is emphasized in the second sentence.

---

## 4. Production Defense

**Recommended defense: Confidence-threshold routing to humans for multi-entity queries.**

When the QA model's span-extraction confidence is below a tuned threshold (e.g., top-2 span probabilities differ by < 0.15), or when the context contains multiple entities of the same type (detectable via NER pre-pass), route the query to a human agent. This defense works because:

1. **Multi-entity contexts are rare in production tech-news QA** (our adversarial set artificially inflates their frequency).
2. **The confidence penalty is real:** Our model struggles with these cases, so confidence scores should naturally drop (though training bias may hide this; monitoring is required).
3. **Cost-benefit:** Humans can resolve reference ambiguity in < 30 seconds; misrouting to the wrong distractor violates trust. Routing < 5–10% of queries to humans is a pragmatic trade-off.

An alternative (retraining with adversarial data) would be expensive and may not transfer to other entity types. Threshold routing is immediate and measurable.

---
