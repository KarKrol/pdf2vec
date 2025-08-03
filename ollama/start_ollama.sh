#!/bin/bash

MODEL=${1:-mistral}

echo "Starting ollama"

cd ollama
sudo docker-compose up -d
cd ..

sleep 5

echo "Downloading model"

curl -s- X http://localhost:11434/api/pull -d "{\"name\": \"$MODEL\"}"

echo "All ready"