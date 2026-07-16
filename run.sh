#!/bin/bash
# Run script for AI Traffic Negotiation System

echo ""
echo "════════════════════════════════════════════════"
echo "  AI Autonomous Traffic Negotiation System"
echo "════════════════════════════════════════════════"
echo ""
echo "  Installing dependencies..."
pip install -r requirements.txt -q

echo ""
echo "  Starting backend server..."
echo "  Open http://localhost:8000 in your browser"
echo ""
cd backend
python main.py
