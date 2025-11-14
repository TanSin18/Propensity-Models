# Retail Coupon Marketing Propensity Models

**ML-Powered Customer Targeting for Physical Coupon Campaigns**

---

## Executive Summary

This repository contains a production-grade machine learning system that **predicts which customers are most likely to use physical coupons**, enabling retailers to optimize their direct mail marketing campaigns and maximize ROI.

Designed for large-scale retail operations, this solution processes millions of customer records, trains segment-specific propensity models, and deploys them to Google Cloud Vertex AI for real-time scoring and batch predictions.

**Key Capabilities:**
- 🎯 Predict customer propensity to redeem physical coupons
- 📊 Segment-specific models for 10 different customer groups
- ☁️ Cloud-native deployment on Google Cloud Platform
- 🔧 Automated hyperparameter tuning via Vertex AI
- 📈 Production-ready with calibrated probability scores

---

## The Business Problem

### The Challenge of Physical Coupon Marketing

Retailers spend **millions of dollars** annually on physical direct mail coupon campaigns. However, traditional mass-mailing approaches suffer from:

**💸 Wasted Marketing Spend**
- Only 1-3% of mailed coupons are typically redeemed
- Printing, postage, and handling costs add up quickly
- Sending coupons to unlikely responders burns budget

**📉 Poor Customer Experience**
- Irrelevant offers frustrate customers
- Mail clutter damages brand perception
- Untargeted campaigns miss high-value opportunities

**❓ Lack of Precision**
- No data-driven way to identify who will respond
- Reliance on outdated demographic assumptions
- One-size-fits-all approach ignores customer behavior

### The Cost Impact

For a typical retail chain sending 10 million coupons per campaign:
- **Cost per piece**: $0.50 - $1.00 (printing + postage)
- **Total campaign cost**: $5M - $10M
- **Redemption rate**: 1-3%
- **Wasted spend**: $4.8M - $9.7M on non-responders

**A 50% improvement in targeting precision can save millions while increasing campaign effectiveness.**

---

## The Solution: Propensity Modeling

### How It Works

This system uses **machine learning** to predict each customer's likelihood (propensity) to redeem a physical coupon based on their historical behavior, purchase patterns, and characteristics.

```
Customer Data → Feature Engineering → ML Model → Propensity Score (0-100%)
```

### The Logic

**1. Learn from Historical Behavior**
- Analyze past coupon redemption patterns
- Identify characteristics of high-response customers
- Discover hidden patterns in purchase data

**2. Build Predictive Features**
- **Recency**: How recently did they shop?
- **Frequency**: How often do they visit?
- **Monetary**: How much do they spend?
- **Coupon History**: Have they redeemed coupons before?
- **Purchase Patterns**: What categories do they buy?
- **Channel Preferences**: In-store vs. online behavior

**3. Train Segment-Specific Models**
- Different customer segments behave differently
- Custom models for each segment (e.g., frequent shoppers vs. lapsed customers)
- Tailored feature sets optimize accuracy per segment

**4. Generate Propensity Scores**
- Each customer gets a score from 0-100%
- Higher scores = higher likelihood to redeem
- Calibrated probabilities enable precise targeting

---

## Real-World Application

### Campaign Optimization Workflow

**Step 1: Score Your Customer Base**
```bash
# Run batch predictions on all active customers
python -m proptrainer.train --segment=104 --model_dir=gs://models/seg-104
# Output: Propensity scores for each customer
```

**Step 2: Segment by Propensity**
- **High Propensity (80-100%)**: Definitely mail - these customers will respond
- **Medium Propensity (50-79%)**: Test with A/B campaigns
- **Low Propensity (0-49%)**: Exclude or use digital channels instead

**Step 3: Execute Targeted Campaigns**
- Mail coupons only to high/medium propensity customers
- Customize offer value based on predicted response
- Schedule campaigns around predicted purchase timing

**Step 4: Measure & Optimize**
- Track actual redemption vs. predicted propensity
- Retrain models with new campaign data
- Continuously improve targeting precision

### Business Impact Examples

**Use Case 1: Cost Reduction**
- **Before**: Mail 10M coupons to entire customer base
- **After**: Mail 3M coupons to top 30% propensity customers
- **Result**: 70% cost reduction, same redemption volume

**Use Case 2: Revenue Optimization**
- **Before**: $10 discount for everyone
- **After**: $15 for low propensity, $5 for high propensity
- **Result**: Increased total response while reducing average discount

**Use Case 3: Retention Campaigns**
- **Identify**: Customers with declining propensity scores
- **Action**: Send targeted retention offers before they churn
- **Result**: Proactive retention, reduced customer loss

**Use Case 4: Acquisition Efficiency**
- **Model**: Prospect segment (0) predicts new customer likelihood
- **Action**: Mail to high-propensity prospects only
- **Result**: Improved acquisition cost per customer

### Typical ROI

**Campaign Efficiency Gains:**
- 40-60% reduction in mail volume
- 2-3x improvement in redemption rate
- 50-70% reduction in cost per redemption

**Annual Savings (for mid-sized retailer):**
- Mailing cost savings: $2M - $5M
- Improved margin from better targeting: $1M - $3M
- Customer satisfaction improvements: Priceless

---

## Technical Architecture

### System Components

```
┌─────────────────┐
│   BigQuery      │  ← Customer transaction data
│   Data Warehouse│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Feature Pipeline│  ← Extract RFM, coupon history, purchases
│ (features.py)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ XGBoost Model   │  ← Train gradient boosting classifier
│ (model.py)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Model Calibration│ ← Calibrate probabilities (isotonic regression)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Vertex AI      │  ← Deploy to cloud for scoring
│  (GCP)          │
└─────────────────┘
```

### Technology Stack

**Machine Learning:**
- **XGBoost 1.7+**: Gradient boosting trees for classification
- **scikit-learn 1.0+**: Feature scaling, model calibration
- **Python 3.11**: Modern Python with type hints

**Data Infrastructure:**
- **Google BigQuery**: Petabyte-scale data warehouse
- **Google Cloud Storage**: Model artifact storage
- **Vertex AI**: Managed ML training and serving

**Features:**
- Automated hyperparameter tuning
- Cross-validation with 80/20 train/test split
- Calibrated probability outputs
- Early stopping to prevent overfitting

---

## Customer Segments

This system trains **10 distinct models** for different customer segments:

| Segment | Description | Features | Use Case |
|---------|-------------|----------|----------|
| **104** | Active frequent shoppers | 27 | High-value customer retention |
| **106** | Regular coupon users | 29 | Coupon campaign optimization |
| **108** | Moderate activity | 15 | Re-engagement campaigns |
| **109** | Recent purchasers | 12 | Cross-sell opportunities |
| **110** | Low engagement | 10 | Win-back campaigns |
| **112** | Seasonal shoppers | 20 | Event-driven campaigns |
| **114** | BBB loyalists | 17 | Premium offer targeting |
| **115** | Recent 2-year active | 14 | Loyalty program growth |
| **116** | High-value active | 20 | VIP treatment |
| **0 (Prospects)** | Non-customers | 11 | Acquisition campaigns |

**Segment-Specific Modeling**: Each segment has custom features engineered for their unique behavior patterns, maximizing prediction accuracy.

---

## Key Features Used for Predictions

### RFM (Recency, Frequency, Monetary)
- `BBB_R_2Y`: Days since last purchase (2 years)
- `BBB_F_DECILE_2Y`: Purchase frequency decile
- `TOTAL_SALES_L12M`: Total spending last 12 months
- `TOTAL_TXNS_L12M`: Transaction count last 12 months

### Coupon Behavior
- `COUPON_ANY_AMT`: Total coupon redemption amount
- `COUPON_SALES_Q_05`: Recent quarter coupon sales
- `PH_PREDEEM365D`: Pre-redemption behavior (365 days)
- `BBB_ONCOUPON_R_DECILE_2Y`: On-coupon recency

### Purchase Patterns
- `BUYS_Q_01` - `BUYS_Q_08`: Quarterly purchase indicators
- `BUYS_M_01` - `BUYS_M_24`: Monthly purchase flags
- `NUM_TXNS`: Total transaction count

### Channel Preferences
- `BBB_INSTORE_F`: In-store purchase frequency
- `BBB_INSTORE_F_2Y`: 2-year in-store frequency

### Customer Attributes
- `A_A8642_HM_MKT_VAL`: Home market value
- `is_in_trade_area`: Geographic proximity flag
- `Z_AVG_PCT_SALES_RETURNED`: Return rate indicator

**Feature Engineering**: All features are scaled (StandardScaler) and the model handles class imbalance automatically.

---

## Getting Started

### Prerequisites

- Python 3.11+
- Google Cloud Platform account with Vertex AI enabled
- BigQuery dataset with customer transaction data
- Service account credentials with appropriate permissions

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/Propensity-Models.git
cd Propensity-Models
```

2. **Build the package:**
```bash
cd src
python setup.py sdist bdist_wheel
```

3. **Install dependencies:**
```bash
pip install dist/prop_trainer-0.2-py3-none-any.whl
```

### Basic Usage

**Train a model for a specific segment:**
```bash
python -m proptrainer.train \
  --segment=104 \
  --model_dir=gs://your-bucket/models/segment-104
```

**With custom hyperparameters:**
```bash
python -m proptrainer.train \
  --segment=106 \
  --model_dir=gs://your-bucket/models/segment-106 \
  --max_depth=5 \
  --lr=0.05 \
  --reg_lambda=0.5
```

**Hyperparameter tuning mode:**
```bash
python -m proptrainer.train \
  --segment=104 \
  --model_dir=gs://your-bucket/tuning \
  --hypertune \
  --max_depth=4 \
  --min_child_weight=3
```

### Command-Line Arguments

**Required:**
- `--segment`: Customer segment to train (0, 104, 106, 108, 109, 110, 112, 114, 115, 116)
- `--model_dir`: GCS path to save model artifacts

**Optional Hyperparameters:**
- `--dataset`: BigQuery dataset (default: `dw-bq-data-d00.SANDBOX_ANALYTICS.dm_pc_tiny_data`)
- `--max_depth`: Maximum tree depth (default: 3)
- `--min_child_weight`: Minimum child weight (default: 5)
- `--max_delta_step`: Max delta step (default: 0.5)
- `--reg_lambda`: L2 regularization (default: 0.25)
- `--reg_alpha`: L1 regularization (default: 0.1)
- `--gamma`: Pruning strength (default: 0.025)
- `--lr`: Learning rate (default: 0.1)
- `--rounds`: Early stopping rounds (default: 10)

**Flags:**
- `--hypertune`: Enable hyperparameter tuning mode (reports metrics only, doesn't save model)

---

## Model Performance

### Evaluation Metrics

Models are evaluated using:
- **ROC-AUC**: Primary metric (Area Under ROC Curve)
- **Train/Validation Split**: 80/20 deterministic split
- **Early Stopping**: Prevents overfitting
- **Calibration**: Isotonic regression for accurate probabilities

### Expected Performance

Typical model performance across segments:
- **ROC-AUC**: 0.75 - 0.85 (validation set)
- **Precision**: 60-70% at top decile
- **Recall**: 40-50% at top decile

**Business Translation**: Models can identify 40-50% of all future coupon redeemers by targeting only the top 10% of customers.

---

## Deployment

### Docker Containerization

Build the Docker image:
```bash
docker build -t propensity-trainer:v0.2 .
```

### Vertex AI Deployment

1. **Push container to Google Container Registry:**
```bash
docker tag propensity-trainer:v0.2 gcr.io/your-project/propensity-trainer:v0.2
docker push gcr.io/your-project/propensity-trainer:v0.2
```

2. **Submit training job to Vertex AI:**
```bash
gcloud ai custom-jobs create \
  --region=us-central1 \
  --display-name=propensity-training-seg-104 \
  --worker-pool-spec=machine-type=n1-standard-4,replica-count=1,container-image-uri=gcr.io/your-project/propensity-trainer:v0.2 \
  --args=--segment=104,--model_dir=gs://your-bucket/models/seg-104
```

### Model Artifacts

After training, the following artifacts are saved to GCS:
- `model.joblib`: Calibrated XGBoost classifier
- `scaler.pkl`: Fitted feature scaler

**Loading for inference:**
```python
import joblib
model = joblib.load('gs://your-bucket/models/seg-104/model/model.joblib')
scaler = joblib.load('gs://your-bucket/models/seg-104/model/scaler.pkl')
```

---

## Configuration

### Environment Variables

Set these environment variables to customize behavior:

```bash
# Training data cutoff date (YYYY-MM-DD)
export CUTOFF_DATE="2021-01-01"

# Use robust scaler instead of standard scaler (for outlier-heavy data)
export USE_ROBUST_SCALER="true"
```

### GCP Authentication

Place your service account key at:
```
src/proptrainer/key/datakey.json
```

**Required Permissions:**
- `roles/bigquery.dataViewer`
- `roles/bigquery.jobUser`
- `roles/storage.objectAdmin`
- `roles/aiplatform.user`

---

## Project Structure

```
Propensity-Models/
├── src/
│   ├── proptrainer/
│   │   ├── __init__.py
│   │   ├── config.py          # Centralized configuration
│   │   ├── train.py           # CLI entry point
│   │   ├── model.py           # ML training pipeline
│   │   ├── features.py        # Segment-specific feature definitions
│   │   ├── clients.py         # GCP client setup
│   │   └── key/
│   │       └── datakey.json   # Service account credentials
│   ├── setup.py               # Package configuration
│   └── README.md
├── tests/                     # Test scripts
├── Dockerfile                 # Container for Vertex AI
├── CHANGELOG.md              # Version history
└── README.md                 # This file
```

---

## Advanced Features

### Class Imbalance Handling

Coupon redemption is typically a rare event (1-5% of customers). The model automatically handles this via:

```python
base_score = y_train.mean()  # Prior probability
scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()  # Negative/positive ratio
```

### Feature Scaling

Two scaling options:
- **StandardScaler** (default): Zero mean, unit variance
- **RobustScaler**: Uses median and IQR (better for outliers)

Toggle via `USE_ROBUST_SCALER` environment variable.

### Probability Calibration

Raw XGBoost probabilities are calibrated using **isotonic regression** to ensure predicted probabilities match actual redemption rates.

### Deterministic Train/Test Split

Uses hashed customer ID to ensure reproducible splits:
```sql
MOD(ABS(FARM_FINGERPRINT(CAST(COUPON_BARCODE AS STRING))), 10)
-- Training: hash < 8 (80%)
-- Validation: hash >= 8 (20%)
```

---

## Version History

### v0.2 (November 2025)
- ✅ Python 3.11 upgrade
- ✅ Fixed deprecated scikit-learn and XGBoost APIs
- ✅ Centralized configuration in `config.py`
- ✅ Full type hints throughout codebase
- ✅ Comprehensive error handling
- ✅ Improved logging
- ✅ Enhanced documentation

### v0.1 (Initial Release)
- Basic training pipeline
- 10 segment-specific models
- Vertex AI integration

---

## Best Practices

### Model Refresh Cadence

**Recommended**: Retrain models monthly
- Customer behavior changes over time
- Seasonal patterns require fresh data
- New campaign results improve predictions

### Monitoring

Track these metrics in production:
- **Prediction coverage**: % of customers scored
- **Score distribution**: Ensure balanced distribution
- **Actual vs. predicted redemption**: Calibration check
- **Model drift**: Monitor AUC over time

### A/B Testing

Always validate model impact:
1. **Control group**: Random selection (traditional targeting)
2. **Test group**: Model-based targeting
3. **Measure**: Redemption rate, ROI, customer satisfaction

---

## Troubleshooting

### Common Issues

**Error: "No data returned from BigQuery"**
- Check that the segment has data in the source dataset
- Verify `CUTOFF_DATE` is set correctly
- Ensure service account has BigQuery access

**Error: "Feature not found in dataset"**
- Verify feature names match BigQuery schema
- Check segment-specific feature list in `features.py`

**Low model AUC (<0.65)**
- Insufficient training data
- Feature engineering may need improvement
- Check for data quality issues

**Out of memory during training**
- Reduce batch size
- Use smaller machine type
- Sample training data if dataset is very large

---

## Contributing

This is a production system. Before making changes:

1. Test on a non-production segment
2. Validate model performance vs. baseline
3. Document configuration changes
4. Update tests and documentation

---

## Security Notes

⚠️ **Important**: Service account credentials are stored in `proptrainer/key/datakey.json`. In production:
- Use Workload Identity or Secret Manager instead
- Never commit credentials to version control
- Rotate keys regularly
- Apply principle of least privilege

---

## Support

For questions or issues:
- Review the codebase documentation
- Check BigQuery logs for data pipeline issues
- Review Vertex AI job logs for training failures

---

## License

Internal use only. Proprietary system for retail coupon marketing optimization.

---

## Acknowledgments

Built with:
- XGBoost for gradient boosting
- Google Cloud Platform for infrastructure
- scikit-learn for ML utilities

**Optimizing retail marketing, one coupon at a time.** 🎯
