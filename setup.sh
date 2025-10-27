#!/bin/bash
# Quick setup script for the Epileptic Seizure Detection project

echo "============================================================"
echo "  Epileptic Seizure Detection - Quick Setup"
echo "============================================================"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo ""
echo "Step 1: Activating virtual environment..."
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo -e "${GREEN}✓ Virtual environment activated${NC}"
else
    echo -e "${RED}✗ Virtual environment not found${NC}"
    echo "  Creating virtual environment..."
    python3 -m venv .venv
    source .venv/bin/activate
    echo -e "${GREEN}✓ Virtual environment created and activated${NC}"
fi

echo ""
echo "Step 2: Installing dependencies..."
pip install -r requirements.txt --quiet
echo -e "${GREEN}✓ Dependencies installed${NC}"

echo ""
echo "Step 3: Verifying setup..."
python verify_setup.py

echo ""
echo "============================================================"
echo "  Setup Complete!"
echo "============================================================"
echo ""
echo "Quick Start Commands:"
echo "  • Run complete pipeline:  python main.py"
echo "  • Train model only:       python train.py"
echo "  • Evaluate model:         python evaluate.py"
echo "  • View configuration:     python config.py"
echo "  • View project summary:   python PROJECT_SUMMARY.py"
echo ""
echo "For detailed instructions, see:"
echo "  • README.md for full documentation"
echo "  • QUICKSTART.md for quick start guide"
echo ""
echo "============================================================"
