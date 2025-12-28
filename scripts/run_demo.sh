#!/bin/bash
# MAMA Framework Demo Script

echo "========================================"
echo "MAMA: Multi-Asset Multi-Agent RL"
echo "Portfolio Management Framework"
echo "========================================"

# Check for Docker
if ! command -v docker &> /dev/null; then
    echo "Docker not found. Running locally..."
    
    # Check for Python
    if ! command -v python3 &> /dev/null; then
        echo "Python3 not found. Please install Python 3.8+."
        exit 1
    fi
    
    # Create virtual environment if not exists
    if [ ! -d "venv" ]; then
        echo "Creating virtual environment..."
        python3 -m venv venv
    fi
    
    # Activate and install dependencies
    source venv/bin/activate
    pip install -r requirements.txt
    
    # Run
    python main.py --mode train --epochs 10
else
    echo "Docker found. Building container..."
    
    # Build and run
    docker-compose build mama-cpu
    docker-compose run --rm mama-cpu python main.py --mode train --epochs 10
fi

echo ""
echo "Demo complete!"
echo "========================================"

