# Model Card: Cancellation-Risk Classifier (`models/cancel_pipeline.joblib`)

## Intended Use
- **Primary Use:** Estimate order cancellation probability at checkout to trigger proactive confirmation workflows (`INR 15` call/nudge) and avoid wasted rider dispatches (`INR 120` loss).
- **Out-of-Scope Use:** Must never be used to automatically block, ban, or deny service to customers without human review.

## Training Data
- **Source:** `data/train.csv` (`9568` orders, positive cancellation rate `0.0654`), evaluated on `data/test.csv` (`2392` orders, positive rate `0.0656`).
- **Leakage Controls:** Explicitly removes post-outcome `refund_issued` and `delivery_time_min` (which artificially inflate ROC-AUC above `0.99`).

## Evaluation Metrics (Held-Out `data/test.csv`)
- **Precision-Recall AUC:** `0.3390` (vs no-skill baseline `0.0656`)
- **ROC-AUC:** `0.8058`
- **Cost-Optimal Threshold (`0.13`, chosen on training OOF only):** Expected cost = **`INR 5311.45` / 1,000 orders** (`Recall = 0.5096`, `Precision = 0.2572`)
- **Default Threshold (`0.50`) Comparison:** Expected cost = **`INR 7267.98` / 1,000 orders** (`Recall = 0.0828`, `Precision = 0.6500`)

### Segment Performance by City (at Threshold `0.13`)
| City | Test Positives | Selection Rate | True-Positive Rate | False-Positive Rate | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bengaluru | 33 | 0.1293 | 0.4242 | 0.1093 | 0.2090 |
| Mumbai | 29 | 0.1676 | 0.6207 | 0.1411 | 0.2045 |
| Delhi | 25 | 0.1089 | 0.4400 | 0.0894 | 0.2245 |
| Hyderabad | 29 | 0.1221 | 0.5862 | 0.0882 | 0.3269 |
| Pune | 41 | 0.1163 | 0.4878 | 0.0810 | 0.3636 |

## Limitations & Ethical Considerations
- Rare-event base rate (`~6.5%`) limits maximum achievable precision; false positives must remain lightweight customer-friendly confirmations rather than punitive blocks.
- City-level sample sizes in test splits are small (~30 positives/city), requiring ongoing fairness monitoring across regions and payment modes (e.g., COD orders).
