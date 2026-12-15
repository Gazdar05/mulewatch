-- How far does each cross-currency row sit from its currency pair's median rate?
-- Split by the smaller of the two amounts, because tiny amounts are distorted by rounding.
WITH r AS (
    SELECT payment_currency, receiving_currency, least(amount_paid, amount_received) AS smaller,
           amount_received / amount_paid AS rate
    FROM transactions WHERE payment_currency <> receiving_currency
), d AS (
    SELECT smaller, abs(rate / median(rate) OVER (PARTITION BY payment_currency, receiving_currency) - 1) AS dev
    FROM r
)
SELECT smaller >= 1 AS smaller_amount_at_least_1, count(*) AS n,
       count(*) FILTER (WHERE dev > 0.01) AS n_off_by_over_1pct, max(dev) AS worst_deviation
FROM d GROUP BY 1 ORDER BY 1;
