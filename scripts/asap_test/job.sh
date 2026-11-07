#!/usr/bin/env bash
# ASAP-written mask and heatmap compatibility check under x86 emulation.
set -euo pipefail
umask 022
R=${OWL_ROOT:-$(pwd)}; T=$R/scratch/asap_test; C=case_radboud_0002
mkdir -p $T/out && chmod 777 $T/out
if [ "$(uname -m)" != "x86_64" ]; then
  docker run --privileged --rm tonistiigi/binfmt:qemu-v10.2.3-68 --uninstall qemu-x86_64 >/dev/null 2>&1 || true
  docker run --privileged --rm tonistiigi/binfmt:qemu-v10.2.3-68 --install amd64 >/dev/null
fi
docker build --platform=linux/amd64 -t owl_asap_test $R/scripts/asap_test
docker run --rm --platform=linux/amd64 --network none \
  -v $R/scripts/asap_test/asap_check.py:/check.py:ro -v $R/algorithm/owl_pipeline.py:/code/owl_pipeline.py:ro \
  -v $R/data/raw/tissue_masks/${C}_tissue.tif:/m.tif:ro -v $R/scratch/validate/$C/output/images/prostatectomy-overall-survival-attribution-heatmap/output.tif:/h.tif:ro \
  -v $T/out:/out owl_asap_test python3 /check.py $C /m.tif /h.tif /out/edited.tif
