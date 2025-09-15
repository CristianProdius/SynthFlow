#!/bin/bash

# SynthFlow Day 1 Task Runner
# This script helps run Day 1 tasks with different configurations

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_color() {
    color=$1
    message=$2
    echo -e "${color}${message}${NC}"
}

# Function to check prerequisites
check_prerequisites() {
    print_color "$BLUE" "Checking prerequisites..."

    # Check Python
    if ! command -v python3 &> /dev/null; then
        print_color "$RED" "❌ Python 3 is not installed"
        exit 1
    fi
    print_color "$GREEN" "✅ Python 3 found"

    # Check .env file
    if [ ! -f ".env" ]; then
        print_color "$YELLOW" "⚠️  .env file not found"

        if [ -f ".env.example" ]; then
            print_color "$YELLOW" "Creating .env from .env.example..."
            cp .env.example .env
            print_color "$RED" "❗ Please edit .env and add your TOGETHER_API_KEY"
            exit 1
        else
            print_color "$RED" "❌ No .env or .env.example found"
            exit 1
        fi
    fi

    # Check if TOGETHER_API_KEY is set in .env
    if ! grep -q "TOGETHER_API_KEY=.*[^[:space:]]" .env; then
        print_color "$RED" "❌ TOGETHER_API_KEY is not set in .env file"
        print_color "$YELLOW" "Please edit .env and add your Together.ai API key"
        exit 1
    fi
    print_color "$GREEN" "✅ API key configured"

    # Check virtual environment
    if [ ! -d "venv" ]; then
        print_color "$YELLOW" "Virtual environment not found. Creating..."
        python3 -m venv venv
    fi
    print_color "$GREEN" "✅ Virtual environment ready"

    # Activate virtual environment
    source venv/bin/activate

    # Check dependencies
    print_color "$BLUE" "Checking Python dependencies..."
    pip install -q -r requirements.txt 2>/dev/null || {
        print_color "$YELLOW" "Installing dependencies..."
        pip install -r requirements.txt
    }
    print_color "$GREEN" "✅ Dependencies installed"
}

# Function to display menu
show_menu() {
    echo ""
    print_color "$BLUE" "╔══════════════════════════════════════════════════════╗"
    print_color "$BLUE" "║          SynthFlow - Day 1 Task Runner              ║"
    print_color "$BLUE" "╚══════════════════════════════════════════════════════╝"
    echo ""
    echo "Select an option:"
    echo ""
    echo "  1) Quick Test (5 examples, all tasks)"
    echo "  2) Full Comparison (100 examples, all tasks)"
    echo "  3) Baseline Only (50 examples)"
    echo "  4) DSPy Only (50 examples)"
    echo "  5) Single Task Test (sentiment, 10 examples)"
    echo "  6) Performance Test (qa_simple + reasoning, 25 examples)"
    echo "  7) Custom Configuration"
    echo "  8) Exit"
    echo ""
}

# Function to run command with nice output
run_command() {
    description=$1
    command=$2

    print_color "$YELLOW" "▶ $description"
    echo "  Command: $command"
    echo ""

    eval $command

    print_color "$GREEN" "✅ Completed: $description"
    echo ""
}

# Main execution
main() {
    clear
    check_prerequisites

    while true; do
        show_menu
        read -p "Enter your choice (1-8): " choice

        case $choice in
            1)
                run_command "Quick Test - 5 examples for all tasks" \
                    "python backend/main.py --mode compare --examples 5"
                ;;
            2)
                run_command "Full Comparison - 100 examples for all tasks" \
                    "python backend/main.py --mode compare --examples 100"
                ;;
            3)
                run_command "Baseline Only - 50 examples" \
                    "python backend/main.py --mode baseline --examples 50"
                ;;
            4)
                run_command "DSPy Only - 50 examples" \
                    "python backend/main.py --mode dspy --examples 50"
                ;;
            5)
                run_command "Single Task Test - Sentiment Analysis" \
                    "python backend/main.py --mode compare --tasks sentiment --examples 10"
                ;;
            6)
                run_command "Performance Test - QA and Reasoning" \
                    "python backend/main.py --mode compare --tasks qa_simple reasoning --examples 25"
                ;;
            7)
                echo ""
                read -p "Enter mode (all/baseline/dspy/compare): " mode
                read -p "Enter tasks (space-separated, or 'all'): " tasks_input
                read -p "Enter number of examples: " examples
                read -p "Enter output directory (default: ./outputs): " output

                # Build command
                cmd="python backend/main.py --mode $mode --examples $examples"

                if [ "$tasks_input" != "all" ] && [ ! -z "$tasks_input" ]; then
                    cmd="$cmd --tasks $tasks_input"
                fi

                if [ ! -z "$output" ]; then
                    cmd="$cmd --output $output"
                fi

                run_command "Custom Configuration" "$cmd"
                ;;
            8)
                print_color "$GREEN" "👋 Goodbye!"
                exit 0
                ;;
            *)
                print_color "$RED" "Invalid option. Please try again."
                ;;
        esac

        echo ""
        read -p "Press Enter to continue..."
        clear
    done
}

# Run main function
main