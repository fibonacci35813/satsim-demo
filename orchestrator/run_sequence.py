# Thin shim — the full orchestrator lives in orchestrator/run_all.py
import runpy, os, sys
sys.argv[0] = os.path.join(os.path.dirname(__file__), "run_all.py")
runpy.run_path(sys.argv[0], run_name="__main__")
