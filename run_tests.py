#!/usr/bin/env python
"""
Script to run all tests for the customer support chatbot.
"""

import os
import sys
import unittest
import argparse

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils.logger import setup_logger

# Set up logger
logger = setup_logger(__name__)

def main():
    """
    Main function to run all tests.
    """
    parser = argparse.ArgumentParser(description="Run tests for the customer support chatbot")
    parser.add_argument("--verbose", "-v", action="store_true", help="Run tests in verbose mode")
    args = parser.parse_args()
    
    logger.info("Running tests for the customer support chatbot...")
    
    # Discover and run tests
    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover("tests", pattern="test_*.py")
    
    # Run tests
    test_runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = test_runner.run(test_suite)
    
    # Print summary
    logger.info(f"Tests run: {result.testsRun}")
    logger.info(f"Errors: {len(result.errors)}")
    logger.info(f"Failures: {len(result.failures)}")
    
    # Exit with non-zero code if there were errors or failures
    if result.errors or result.failures:
        sys.exit(1)

if __name__ == "__main__":
    main()
