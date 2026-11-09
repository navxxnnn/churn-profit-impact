-- Churn by contract
SELECT Contract, COUNT(*) customers, AVG(CASE WHEN Churn='Yes' THEN 1.0 ELSE 0 END) churn_rate FROM customers GROUP BY Contract ORDER BY churn_rate DESC;
-- Revenue at risk
SELECT SUM(MonthlyCharges) monthly_revenue_at_risk FROM customers WHERE Churn='Yes';
-- Class balance
SELECT Churn, COUNT(*) customers, 100.0*COUNT(*)/SUM(COUNT(*)) OVER() pct FROM customers GROUP BY Churn;
-- Highest charges by contract, window function
SELECT customerID, Contract, MonthlyCharges, ROW_NUMBER() OVER(PARTITION BY Contract ORDER BY MonthlyCharges DESC) rank FROM customers QUALIFY rank<=10;
