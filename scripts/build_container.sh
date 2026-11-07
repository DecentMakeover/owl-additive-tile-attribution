#!/usr/bin/env bash
# Registers QEMU 10 on non-x86 hosts, stages the final model, run the organizer test script, save upload tarballs.
set -euo pipefail
umask 022  # job runners with a restrictive umask break this: staged inputs must stay readable by the container user (uid 999)
R=${OWL_ROOT:-$(pwd)}; A=$R/algorithm; LOG=$R/logs/container_final.log
mkdir -p $R/logs
exec > >(tee -a $LOG) 2>&1
echo "== $(date -u +%FT%TZ) start"
if [ "$(uname -m)" != "x86_64" ] && ! grep -q "interpreter /usr/bin/qemu-x86_64" /proc/sys/fs/binfmt_misc/qemu-x86_64 2>/dev/null; then
  docker run --privileged --rm tonistiigi/binfmt:qemu-v10.2.3-68 --uninstall qemu-x86_64 >/dev/null
  docker run --privileged --rm tonistiigi/binfmt:qemu-v10.2.3-68 --install amd64 >/dev/null
fi
[ "$(uname -m)" = "x86_64" ] || head -2 /proc/sys/fs/binfmt_misc/qemu-x86_64
cd $A
rm -f model/abmil.pt
cp $R/models/linear_cox_uni2h_v2_bg095/linear_cox.npz $R/models/linear_cox_uni2h_v2_bg095/owl_config.json $R/models/linear_cox_uni2h_v2_bg095/prototypes.npz model/
ls -la model model/uni2-h
OWL_MAX_TILES=1 HEALTH_CHECK_MAX_ATTEMPTS=120 INVOKE_TIMEOUT_SECONDS=3600 ./do_test_run.sh
O=$A/test/output/interf0
grep -a -m1 "hybrid map" $R/logs/container_last_docker.log || { echo "hybrid map line missing from the docker log"; exit 1; }
for f in overall-survival-years.json prostate-cancer-risk-classification.json pathology-report.pdf \
         images/prostatectomy-overall-survival-attribution-heatmap/output.tif; do test -s $O/$f || { echo "missing $f"; exit 1; }; done
echo "outputs: years=$(cat $O/overall-survival-years.json) risk=$(cat $O/prostate-cancer-risk-classification.json)"
if grep -a -q "Traceback" $R/logs/container_last_docker.log; then echo "traceback in docker log"; exit 1; fi
python3 - "$O/pathology-report.pdf" <<'PY'
import re,sys
n=len(re.findall(rb"/Type\s*/Page\b",open(sys.argv[1],"rb").read())); print("report pages",n); sys.exit(0 if n==4 else 1)
PY
./do_save.sh
mkdir -p $R/upload && mv -f owl_algorithm_*.tar.gz model.tar.gz $R/upload/
cd $R/upload && sha256sum *.tar.gz > SHA256SUMS && ls -la
python3 -c "import json,os; f=sorted(os.listdir('$R/upload')); print(json.dumps({'result':'container_final','files':{x: round(os.path.getsize('$R/upload/'+x)/1e9,2) for x in f}}))"
