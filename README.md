# ASCOE — Autonomous Supply Chain Optimization Engine

ASCOE is a production-grade, serverless supply chain optimization engine designed to minimize total cost (storage + stockout + logistics) while satisfying multi-period demand forecasts.

It uses a **Strategy Pattern** to support multiple solver engines (Gurobi and OR-Tools) and can be executed either locally or deployed to **AWS Lambda** (packaged as a Docker container) for event-driven execution via S3.

## Features

- **Multi-Solver Architecture:** Easily switch between Gurobi (for exact, production-scale LP/MIP solving) and Google OR-Tools (for license-free or CI environments).
- **Multi-Echelon Optimization:** Optimize the flow of goods across multiple layers (e.g., Warehouse → Store) spanning a defined planning horizon.
- **Fail-Fast Validation:** An integrated validation layer catches schema errors, negative costs/demands, impossible lead times, and orphan items *before* optimization begins.
- **Advanced Academic Analysis:**
    - **Sensitivity Analysis:** Parametric sweeps on cost coefficients to find the breakpoint where the optimal order quantity changes.
    - **Shadow Pricing:** Extracts dual values (marginal value of relaxed constraints) to value storage and capacity.
    - **Constraint Relaxation:** Computes the trade-off curve (improvement per unit) for loosening stockout tolerances and lead times.
- **Dynamic Programming Fallback:** Includes pure Python DP solvers (`SingleEchelonDP` and `MultiEchelonDP`) that use stochastic demand sampling for academic benchmarking.
- **Serverless AWS Deployment:** Full CloudFormation stack for S3-triggered Lambda execution, complete with Provisioned Concurrency to eliminate solver cold-starts.

---

## 🏗️ System Architecture

```mermaid
graph TB
    subgraph "AWS Cloud"
        S3["S3 Bucket<br/>ascoe-data"]
        S3 -->|"PutObject trigger<br/>(forecasts.csv)"| Lambda
        Lambda["Lambda Function<br/>(Docker Container)"]
        Lambda -->|"Read"| S3
        Lambda -->|"Write optimized_orders.json"| S3
        Lambda -->|"Write logs"| S3_History["S3 /history/ prefix"]
        Lambda -->|"Logs"| CW["CloudWatch"]
    end

    subgraph "Docker Container"
        Handler["lambda_handler.py"]
        Handler --> DataLoader["data_loader.py"]
        Handler --> Optimizer["Solvers<br/>(Gurobi / OR-Tools)"]
        Handler --> Analyzer["analysis.py<br/>(Sensitivity + Shadow Pricing)"]
    end

    subgraph "Data Schema (S3)"
        Inv["inventory.csv"]
        Fcst["forecasts.csv"]
        Log["logistics.csv"]
    end
```

---

## 🚀 Quickstart (Local Testing)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The default `requirements.txt` installs `gurobipy`. Ensure you have an active Gurobi WLS or Academic license to solve problems larger than the free tier limits, or switch to `ortools`.)*

2. **Run the full test suite:**
   ```bash
   python -m pytest tests/ -v
   ```

3. **Explore the data schema:**
   Open the `data/` directory to see sample schemas.
   - `inventory.csv`: `Item_ID`, `Current_Stock`, `Storage_Cost_Per_Unit`, `Stockout_Penalty`
   - `forecasts.csv`: `Item_ID`, `Period_T`, `Expected_Demand`, `Confidence_Interval`
   - `logistics.csv`: `Source_ID`, `Dest_ID`, `Lead_Time`, `Shipping_Cost`

---

## 🌩️ AWS Deployment

The stack is deployed as a Docker image to an AWS Lambda function. A single S3 bucket acts as the data lake and trigger mechanism.

### Prerequisites

- Docker daemon running locally
- AWS CLI configured with administrator or equivalent permissions (`aws configure`)

### 1-Click Deploy

Use the provided bash script to build the image, push to ECR, and deploy the CloudFormation stack:

```bash
cd deploy/
./deploy.sh
```

### Triggering an Execution

Once deployed, the Optimization engine runs entirely in the background:
1. Upload your updated `inventory.csv` and `logistics.csv` to `s3://<ascoe-data-bucket>/data/`.
2. Upload `forecasts.csv` to the same prefix. **This will trigger the Lambda function.**
3. The result will be saved a few seconds later to `s3://<ascoe-data-bucket>/results/optimized_orders.json`.
4. A historical copy of the result is archived to `s3://<ascoe-data-bucket>/history/<run_id>/optimized_orders.json`.

---

## 📊 Output Format (`optimized_orders.json`)

The system returns a structured response containing the optimal plan and advanced analysis metrics:

```json
{
  "metadata": {
    "solver_backend": "gurobi",
    "status": "OPTIMAL",
    "objective_value": 4510.50,
    "solve_time_seconds": 0.124
  },
  "orders": [
    {"item_id": "ITEM_A", "period": 1, "quantity": 10},
    {"item_id": "ITEM_A", "period": 2, "quantity": 40}
  ],
  "inventory_levels": [
    {"item_id": "ITEM_A", "period": 1, "level": 5},
    {"item_id": "ITEM_A", "period": 2, "level": 15}
  ],
  "stockouts": [],
  "shadow_prices": {
    "binding_constraints": ["inv_balance_ITEM_A_t1"],
    "sample_prices": {
      "inv_balance_ITEM_A_t1": -2.0
    }
  }
}
```
