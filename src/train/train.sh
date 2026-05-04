#!/bin/bash

set -e
source .env

echo "[$(date)] INFO: Start training"

export PGPASSWORD=${DB_PASSWORD}

# Step 1: Export CSV
if ! psql -h ${DB_HOST} -U ${DB_USER} -d ${DB_NAME} -c "\COPY (SELECT device_id, soil_moisture, temperature, humidity FROM telemetry) TO 'data/telemetry.csv' CSV HEADER"; then
  echo "[$(date)] ERROR: Failed to export telemetry data!"
  exit 1
fi

# Step 2: Run train.py
if ! python train/train.py --csv data/telemetry.csv; then
  echo "[$(date)] ERROR: Failed to run train.py!"
  exit 1
fi

# Step 3: Restart chlora-ml container
if ! docker restart chlora-ml; then
  echo "[$(date)] ERROR: Failed to restart container!"
  exit 1
fi

# Step 4: Cleanup
if ! rm data/telemetry.csv; then
  echo "[$(date)] ERROR: Failed to restart delete telemetry.csv!"
  exit 1
fi

echo "[$(date)] INFO: Training completed."