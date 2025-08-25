#!/bin/bash

echo "Starting Milvus services..."
cd docker
docker-compose up -d

echo "Waiting for Milvus to be ready..."
sleep 30

echo "Milvus services started."
