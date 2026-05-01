CREATE TABLE IF NOT EXISTS predictions (
    id                   SERIAL PRIMARY KEY,
    input_id             INTEGER REFERENCES input_data(id) ON DELETE CASCADE,
    prediction           INTEGER NOT NULL,
    probability          DOUBLE PRECISION,
    prediction_timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_input_id ON predictions(input_id);
CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions(prediction_timestamp);
