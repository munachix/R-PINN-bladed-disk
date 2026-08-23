import sys, os
sys.path.insert(0, '.')
import fe_validation as fv
from ansys.mapdl.core import launch_mapdl

mapdl = launch_mapdl(nproc=2, override=True, additional_switches='-smp', start_timeout=120)
try:
    for cand in ["ds.dat", "file.dat", "file.inp"]:
        p = os.path.join(fv.MECH_DIR, cand)
        if os.path.exists(p):
            out = mapdl.input(p); break
    print("=== looking for /UNITS in load output ===")
    idx = out.find("U N I T S")
    print(out[max(0,idx-100):idx+400] if idx!=-1 else "not found in load output")
    print("=== explicit /UNITS,STATUS ===")
    print(mapdl.run("/UNITS,STATUS"))
    print("=== material props (density) to sanity check units ===")
    print(mapdl.run("MPLIST,1,,,DENS"))
finally:
    mapdl.exit()
