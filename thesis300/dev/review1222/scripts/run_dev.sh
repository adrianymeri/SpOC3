#!/bin/bash
# run_dev.sh <method> <seconds> <outroot> <params or -> <instance...>
m=$1; s=$2; o=$3; p=$4; shift 4
cd /home/claude/spoc3_clone
for i in "$@"; do
  d=$o/$i/$m; [ -f $d/done ] && continue
  mkdir -p $d
  if [ "$p" = "-" ]; then python3 campaign/run_method.py --method $m --instance data/$i.gr --run-dir $d --until-budget $s --quiet; else python3 campaign/run_method.py --method $m --instance data/$i.gr --run-dir $d --until-budget $s --quiet --param "$p"; fi && touch $d/done
done
