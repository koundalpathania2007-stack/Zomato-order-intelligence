# Part A: Data Quality Audit & Cleaning Report

## 1. Dataset Dimensions
- **Raw records loaded:** 12,400
- **Duplicates removed:** 400
- **Clean records retained:** 12,000

## 2. Issues Identified & Resolutions
| Feature | Dirty Artifact | Resolution Applied |
| :--- | :--- | :--- |
| `order_id` | 400 exact duplicate records | Removed via `drop_duplicates()` |
| `order_ts` | Inconsistent formats (`DD/MM/YYYY` vs `YYYY-MM-DD`) | Parsed via mixed datetime parser |
| `order_value_inr` | String prefix `INR` and comma thousand separators | Sanitized and cast to numeric float |
| `city` | Inconsistent case, whitespace, 'Bangalore' alias | Standardized to 5 canonical metro cities |
| `distance_km` | Negative sentinel values (`-1.0`) and nulls (~4%) | Replaced with median delivery distance |
| `items` | Invalid zero item counts (`0`) | Imputed with dataset median items |
| `weather` | String `'NA'` entries | Imputed with canonical mode (`clear`) |
| `prep_time_min` / `rider_load` | Missing null values (~3% each) | Imputed with feature-wise medians |

## 3. Data Integrity Verification
- Remaining null values across all columns: **0**
- Unique cities present: **['Pune', 'Mumbai', 'Bengaluru', 'Hyderabad', 'Delhi']**
- Cancellation rate: **0.0653**
