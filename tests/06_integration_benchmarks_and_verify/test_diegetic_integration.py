
import sys
import os
import torch

# Ensure project root is in path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

def test_integration():
    print("Testing HybridAI -> DiegeticPhysicsEngine Integration...")
    
    try:
        from hybrid_backend import HybridAI
    except ImportError:
        # It's possible hybrid_backend is in root, so we need to add root to path which we did
        # But let's check if the file exists
        if os.path.exists(os.path.join(project_root, "hybrid_backend.py")):
             from hybrid_backend import HybridAI
        else:
            print("FAIL: hybrid_backend.py not found.")
            return

    # Initialize HybridAI in lightweight mode for unit/integration safety
    ai = HybridAI(use_spectral_correction=False, lightweight=True)

    # Check if engine is attached
    assert hasattr(ai, "engine") and ai.engine is not None, "DiegeticPhysicsEngine NOT attached."
    print("PASS: DiegeticPhysicsEngine attached successfully.")

    # Test processing
    test_msg = "Hello system context."
    result = ai.process_text(test_msg)
    print("PASS: process_text execution successful.")

    # Verify backend flag
    assert result.get("backend") == "hybrid_diegetic_integrated", f"Unexpected backend flag: {result.get('backend')}"
    print("PASS: Backend flag confirms integration.")

    # Verify diagnostics presence (indicating advanced engine)
    diags = result.get("diagnostics", {})
    assert "calm_diagnostics" in diags, "CALM diagnostics missing."
    print("PASS: CALM diagnostics present.")

    assert "phase4_diagnostics" in diags, "Phase 4 diagnostics missing."
    print("PASS: Phase 4 diagnostics present.")

    print(f"Response: {str(result.get('response', ''))[:50]}...")
    print("Integration Test Complete.")
    return True

if __name__ == "__main__":
    success = test_integration()
    import sys
    sys.exit(0 if success else 1)
