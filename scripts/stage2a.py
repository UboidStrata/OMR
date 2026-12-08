#!/usr/bin/env python3
"""Stage 2A evidence tools; implementation lives in omr.stage2a."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omr.stage2a import main
if __name__=='__main__':raise SystemExit(main())
