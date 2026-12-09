#!/usr/bin/env python3
"""Separate secondary family for the fixed 400-block v0.7 timing experiment.

Shared validation/plots do not pool timing with precision or previous data.
Original AI-assisted implementation, OpenAI tools.
"""
import argparse
from pathlib import Path
from analyze_precision_v07 import analyze, ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'results/timing-v07')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=analyze(args.runs,args.out,study='timing')
    for name,item in result['estimates'].items():
        print(name,item['estimate_percentage_points'],item['interval_percentage_points'])


if __name__=='__main__':main()
