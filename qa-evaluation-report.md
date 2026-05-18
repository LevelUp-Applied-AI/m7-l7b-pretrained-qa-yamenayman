# QA Evaluation Report: Tech/Entertainment News

## 1. Overview
This report summarizes the evaluation of a pre-trained Extractive Question Answering (QA) model on a curated dataset of technology and entertainment news.

## 2. Model & Methodology
* **Model Used:** `distilbert-base-cased-distilled-squad` (accessed via Hugging Face `pipeline`)
* **Task:** Extractive Question Answering
* **Hardware:** CPU
* **Metrics Evaluated:**
  * **Exact Match (EM):** Measures the percentage of predictions that match the gold answer exactly (after normalization).
  * **Token F1-Score:** Measures the overlap of normalized tokens between the prediction and the gold answer.

## 3. Dataset Details
* **Source:** Derived from `glnmario/news-qa-summarization` (CNN tech/entertainment slice).
* **Format:** Extractive QA tuples (where the gold answer is a literal substring of the context).
* **Total Examples Evaluated (n):** 1000

## 4. Evaluation Results
Based on the execution of the evaluation pipeline over the dataset, the model achieved the following aggregate metrics:

* **Aggregate Exact Match (EM):** 0.3440 (34.40%)
* **Aggregate F1-Score:** 0.4611 (46.11%)

## 5. Artifacts Generated
The evaluation run successfully generated the following artifacts for further analysis:
* `qa_predictions.csv`: Contains the detailed predictions for each dataset example (including `qid`, `question`, `context_excerpt`, `gold_answer`, `predicted_answer`) alongside individual EM and F1 scores.
* `qa_metrics.json`: Contains the aggregate metric values summarized above.

## 6. Failure Modes & Error Patterns
Upon analyzing the discrepancies between the predicted and gold answers, a few common **failure modes** and **error** types were observed:
1. **Boundary Errors:** The model sometimes includes extra surrounding words or cuts off the answer too early compared to the exact gold string.
2. **Domain-Specific Pattern:** The model struggles with specific technical jargon or complex entertainment names, which is a common **pattern** when applying a SQuAD-trained model to a specialized dataset.