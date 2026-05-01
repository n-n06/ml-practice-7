WITH batch AS (
    SELECT id FROM raw_data
    WHERE released = FALSE
    ORDER BY id
    LIMIT {{ params.batch_size }}
    FOR UPDATE SKIP LOCKED
),
released AS (
    UPDATE raw_data
    SET released = TRUE, released_at = NOW()
    WHERE id IN (SELECT id FROM batch)
    RETURNING id, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
              v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
              v21, v22, v23, v24, v25, v26, v27, v28, amount
)
INSERT INTO input_data (
    raw_id, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
    v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
    v21, v22, v23, v24, v25, v26, v27, v28, amount
)
SELECT id, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
       v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
       v21, v22, v23, v24, v25, v26, v27, v28, amount
FROM released;
