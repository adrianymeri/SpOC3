#!/bin/bash
# run_var.sh <seconds> <outroot> <seed> <instance>:<tag> ...   (tags below)
s=$1; o=$2; sd=$3; shift 3
cd /home/claude/spoc3_clone
for x in "$@"; do
  i=${x%%:*}; t=${x##*:}; d=$o/$i/$t; [ -f $d/done ] && continue; mkdir -p $d
  P=(); m=gbs
  case $t in
    base) ;;
    rest) P=(--param restart=true);;
    fine) P=(--param np_sigma=0.02 --param np_sigma_min=0.002);;
    restfine) P=(--param restart=true --param np_sigma=0.02 --param np_sigma_min=0.002);;
    local) P=(--param 'mask=["static","twin share alive","clique quota deficit"]');;
    localrest) P=(--param 'mask=["static","twin share alive","clique quota deficit"]' --param restart=true --param np_sigma=0.02 --param np_sigma_min=0.002);;
    rgx) m=rgx;;
  esac
  python3 campaign/run_method.py --method $m --instance data/$i.gr --run-dir $d --until-budget $s --seed $sd --quiet "${P[@]}" | sed "s/$/  [$t]/" && touch $d/done
done
