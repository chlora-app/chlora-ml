#!/bin/bash

set -e

echo "[$(date)] INFO: Start training"

export PGPASSWORD=${DB_PASSWORD}

# Step 1: Export CSV
if ! psql -h ${DB_HOST} -p ${DB_PORT} -U ${DB_USER} -d ${DB_NAME} -c "\COPY (SELECT device_id, soil_moisture, temperature, humidity FROM telemetry) TO '/home/rikimc/chlora-prod/data/telemetry.csv' CSV HEADER"; then
  echo "[$(date)] ERROR: Failed to export telemetry data!"
  exit 1
fi

# Step 2: Run train.py
if ! docker exec chlora-ml python src/train/train.py --csv /app/data/telemetry.csv; then
  echo "[$(date)] ERROR: Failed to run train.py!"
  exit 1
fi

# Step 3: Restart chlora-ml container
if ! docker restart chlora-ml; then
  echo "[$(date)] ERROR: Failed to restart container!"
  exit 1
fi

# Step 4: Cleanup
if ! rm /home/rikimc/chlora-prod/data/telemetry.csv; then
  echo "[$(date)] ERROR: Failed to restart delete telemetry.csv!"
  exit 1
fi

echo "[$(date)] INFO: Training completed."
