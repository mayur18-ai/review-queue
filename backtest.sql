-- Rank within each month before attaching the known outcomes.
WITH ranked AS (
    SELECT month, case_id, score,
           ROW_NUMBER() OVER (PARTITION BY month ORDER BY score DESC, case_id) AS position,
           COUNT(*) OVER (PARTITION BY month) AS n
    FROM scores
), evaluated AS (
    SELECT month, n, position, label, n * :bps / 10000 AS k
    FROM ranked JOIN outcomes USING (case_id)
)
SELECT month, n, k, SUM(label) AS positives,
       SUM(CASE WHEN position <= k THEN label ELSE 0 END) AS tp,
       SUM(CASE WHEN position <= k THEN 1 - label ELSE 0 END) AS fp,
       SUM(CASE WHEN position > k THEN label ELSE 0 END) AS fn,
       SUM(CASE WHEN position > k THEN 1 - label ELSE 0 END) AS tn
FROM evaluated
GROUP BY month, n, k
ORDER BY month;
