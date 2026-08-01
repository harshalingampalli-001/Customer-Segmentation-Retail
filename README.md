# Customer Segmentation using K-Means Clustering

## Project Overview

This project performs customer segmentation on retail transaction data using the K-Means clustering algorithm. The objective is to identify groups of customers based on their purchasing behavior, enabling businesses to create personalized marketing strategies and improve customer retention.

---

## Dataset

- **Dataset:** Online Retail Dataset
- **Records:** 541,909 transactions
- **Customers:** 4,338
- **Features Used:**
  - Total Spending
  - Total Quantity Purchased
  - Total Orders

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn

---

## Machine Learning Techniques

- Data Cleaning
- Feature Engineering
- StandardScaler
- K-Means Clustering
- Elbow Method
- Principal Component Analysis (PCA)

---

## Project Workflow

1. Load Online Retail Dataset
2. Remove missing values
3. Remove returned products
4. Remove invalid prices
5. Create TotalPrice feature
6. Aggregate customer-level data
7. Standardize numerical features
8. Find optimal K using Elbow Method
9. Train K-Means clustering model
10. Visualize customer segments using PCA
11. Export customer segments to CSV

---

## Results

- Processed **541,909** retail transactions
- Segmented **4,338** customers
- Identified **4 customer clusters**
- Generated PCA visualization
- Exported customer segmentation results

---

## Cluster Summary

| Cluster | Description |
|----------|-------------|
| 0 | Regular Customers |
| 1 | VIP Customers |
| 2 | Loyal Customers |
| 3 | Premium Customers |

---

## Project Structure

```
Customer-Segmentation-Retail
│
├── data/
│   └── online_retail.xlsx
│
├── images/
│   └── customer_clusters.png
│
├── reports/
│   └── customer_segments.csv
│
├── notebooks/
│
├── src/
│
├── main.py
├── requirements.txt
└── README.md
```

---

## Sample Visualization

### Customer Segmentation

![Customer Segmentation](images/customer_clusters.png)

---

## How to Run

Clone the repository

```bash
git clone https://github.com/YourUsername/Customer-Segmentation-Retail.git
```

Move into the project folder

```bash
cd Customer-Segmentation-Retail
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

---

## Future Improvements

- RFM (Recency, Frequency, Monetary) Analysis
- Interactive Power BI Dashboard
- Customer Lifetime Value Prediction
- DBSCAN and Hierarchical Clustering Comparison

---

## Author

**Harsha Lingampalli**

B.Tech Computer Science Engineering

VIT Chennai
