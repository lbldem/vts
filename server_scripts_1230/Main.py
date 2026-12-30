# Arguments: $1(.txt of files to process) $2(starting point of the filelist.txt) $3(ending point) $4(Resulting .pkl file)
# Selection, data saving, and merging are all done here.

import os
import sys
import pickle
import subprocess
import re
from Common import process_file, merge
from MET_xy import load_met_xy
import traceback


HDFS_URI = "hdfs://namenode:8020"
SCRATCH = os.environ.get("_CONDOR_SCRATCH_DIR", "/tmp")
def fetch(path):
    src = HDFS_URI + path[len("/hdfs"):]
    local = os.path.join(SCRATCH, os.path.basename(path))
    subprocess.run(["hdfs", "dfs", "-get", "-f", src, local], check=True)
    return local

listname, start, n, outname = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
with open(listname) as fh:
    paths = [line.split()[0] for line in fh][start:start + n]


DATA_CHANNEL = {"EGamma": 22, "MuonEG": 24, "Muon": 26}
kind = "mc"
for name in DATA_CHANNEL:
    if name in listname:
        kind = name
        break
is_data = kind != "mc"

if is_data:
    flname = os.path.basename(listname)
    key = re.search(r"Run2024[A-Z]", flname).group(0)
    if "v2" in flname:
        key = key + "_v2"
else:
    key = "MC"

use_met_xy = os.environ.get("NO_MET_XY") != "1"
met_xy = load_met_xy(key) if use_met_xy else None
do_alt = os.environ.get('DO_ALT') == '1'

outs = []
for path in paths:
    local = None
    try:
        local = fetch(path)
        outs.append(process_file(local, is_data, kind, met_xy=met_xy, do_alt=do_alt))
    except Exception as err:
        print("FAILED", path, err, flush=True)
        traceback.print_exc()
    finally:
        if local and os.path.exists(local):
            os.remove(local)

if not outs:
    sys.exit("No files processed...")

out = merge(outs)
with open(outname, "wb") as f:
    pickle.dump(out, f)

print(f"Done: {len(outs)} / {len(paths)} files")