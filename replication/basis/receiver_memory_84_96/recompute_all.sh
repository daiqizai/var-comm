#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
new=(chest84 pam85 work86 rows87 assign88 exact89 cut90 quota91 shift92 blend93 free94 proxy95 hier96)
dest="$(mktemp -d "$PWD/validation.XXXXXX")"
echo "Working in $dest"
cp compute.sh "$dest"
for d in late58 extra61 follow68 relay69 reserve70 mix71 strong72 select76 review78 align79 "${new[@]}";do
  mkdir -p "$dest/$d"
  for ext in py sh cpp;do
    if compgen -G "$d/*.$ext" >/dev/null;then cp "$d"/*."$ext" "$dest/$d";fi
  done
  if [[ -d "$d/evidence" ]];then cp -r "$d/evidence" "$dest/$d/";fi
done
bash "$dest/compute.sh"
for d in "${new[@]}"; do diff -qr "$d/tables" "$dest/$d/tables";echo "Matches $d";done
echo "All tables reproduced."
