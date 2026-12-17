*** Begin Patch
*** Update File: tests/test_pcb_multiport.py
@@
-    from n2s.backend import pcb_frontend
+    from n2s.backend import spice
@@
-    original = pcb_frontend.run_ngspice
+    original = spice.run_ngspice
@@
-    monkeypatch.setattr(pcb_frontend, "run_ngspice", run_with_missing_probe)
+    monkeypatch.setattr(spice, "run_ngspice", run_with_missing_probe)
*** End Patch