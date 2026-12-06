
-- Q1: Successful recharge revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;


-- Q3: Ranking subscribers within each city
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_subscribers AS (
    SELECT
        subscriber_id,
        city,
        total,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS rank_value,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS dense_rank_value,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total DESC, subscriber_id
        ) AS row_number_value
    FROM subscriber_totals
)
SELECT *
FROM ranked_subscribers
ORDER BY city, row_number_value;


-- Q4: Running total for subscriber TP00010
SELECT
    subscriber_id,
    recharge_date,
    recharge_id,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
